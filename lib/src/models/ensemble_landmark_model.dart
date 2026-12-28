import 'dart:async';
import 'dart:typed_data';
import 'package:flutter/services.dart';
import 'package:opencv_dart/opencv_dart.dart' as cv;
import 'package:flutter_litert/native.dart';
import '../util/compiled_fallback.dart';
import '../util/image_utils.dart';
import '../util/input_shape.dart';
import '../types.dart';

/// Callback type for downloading ensemble model weights.
typedef EnsembleModelGetter =
    Future<(Uint8List, Uint8List)> Function({
      void Function(String model, int received, int total)? onProgress,
    });

/// 3-model ensemble landmark runner with multi-scale + flip TTA.
///
/// Runs 3 models (256px + 320px + 384px) x 3 scales (0.9, 1.0, 1.1) x
/// 2 orientations (original + horizontal flip) = 18 inference passes,
/// averaged in normalized `[0,1]` space for robust landmark prediction.
///
/// Species-specific parameters (landmark count, flip index, model paths,
/// download function) are passed at construction time.
class EnsembleLandmarkModelBase {
  static const int _size256 = 256;
  static const int _size320 = 320;
  static const int _size384 = 384;

  static const List<double> _scales = [0.9, 1.0, 1.1];

  /// Number of landmarks the model predicts.
  final int numLandmarks;

  /// Landmark index permutation for horizontal flip.
  final List<int> flipIndex;

  /// Flutter asset path for the bundled 384px model.
  final String bundledModelPath;

  /// Function to download/cache the 256px and 320px ensemble models.
  final EnsembleModelGetter getEnsembleModels;

  final int _poolSize;

  /// Reusable input tensors, one per pool slot, keyed by the slot's
  /// interpreter. Each slot is checked out exclusively, so slots never share.
  final Map<Interpreter, Float32List> _inputBuffers = {};

  /// Reusable flat output tensors, one per pool slot.
  final Map<Interpreter, Float32List> _outputBuffers = {};

  /// CompiledModel pools, used instead of the interpreter pools when
  /// initialized via [initializeCompiledFromBuffers]. Opt-in; the interpreter
  /// path stays the default.
  CompiledModelPool? _cm256;
  CompiledModelPool? _cm320;
  CompiledModelPool? _cm384;
  bool _useCompiled = false;

  Set<Accelerator>? _activeAccelerators;

  /// What the CompiledModel instances were compiled for, or null in
  /// interpreter mode.
  Set<Accelerator>? get activeAccelerators => _activeAccelerators;

  InterpreterPool? _pool256;
  InterpreterPool? _pool320;
  InterpreterPool? _pool384;

  /// Creates an ensemble model runner.
  EnsembleLandmarkModelBase({
    required this.numLandmarks,
    required this.flipIndex,
    required this.bundledModelPath,
    required this.getEnsembleModels,
    int poolSize = 1,
  }) : _poolSize = poolSize;

  /// Initializes all 3 models.
  ///
  /// The 384px model is loaded from bundled assets.
  /// The 256px and 320px models are obtained via [getEnsembleModels].
  Future<void> initialize(
    PerformanceConfig performanceConfig, {
    void Function(String model, int received, int total)? onDownloadProgress,
    bool useIsolateInterpreter = true,
  }) async {
    final (bytes256, bytes320) = await getEnsembleModels(
      onProgress: onDownloadProgress,
    );

    final byteData384 = await rootBundle.load(bundledModelPath);
    final bytes384 = byteData384.buffer.asUint8List(
      byteData384.offsetInBytes,
      byteData384.lengthInBytes,
    );

    await _initializeFromBytes(
      bytes256: bytes256,
      bytes320: bytes320,
      bytes384: bytes384,
      performanceConfig: performanceConfig,
      useIsolateInterpreter: useIsolateInterpreter,
    );
  }

  /// Initializes from pre-loaded model bytes (for isolate use).
  Future<void> initializeFromBuffers({
    required Uint8List bytes256,
    required Uint8List bytes320,
    required Uint8List bytes384,
    required PerformanceConfig performanceConfig,
    bool useIsolateInterpreter = true,
  }) async {
    await _initializeFromBytes(
      bytes256: bytes256,
      bytes320: bytes320,
      bytes384: bytes384,
      performanceConfig: performanceConfig,
      useIsolateInterpreter: useIsolateInterpreter,
    );
  }

  Future<void> _initializeFromBytes({
    required Uint8List bytes256,
    required Uint8List bytes320,
    required Uint8List bytes384,
    required PerformanceConfig performanceConfig,
    bool useIsolateInterpreter = true,
  }) async {
    await _release();
    final pools = [
      for (int i = 0; i < 3; i++) InterpreterPool(poolSize: _poolSize),
    ];
    try {
      await Future.wait([
        for (final (i, (bytes, size)) in [
          (bytes256, _size256),
          (bytes320, _size320),
          (bytes384, _size384),
        ].indexed)
          _initPool(
            pools[i],
            bytes,
            size,
            performanceConfig,
            useIsolateInterpreter: useIsolateInterpreter,
          ),
      ]);
    } catch (_) {
      // One size failed: the other two are open and nothing else closes them.
      await Future.wait([for (final pool in pools) pool.dispose()]);
      rethrow;
    }
    _pool256 = pools[0];
    _pool320 = pools[1];
    _pool384 = pools[2];
  }

  Future<void> _initPool(
    InterpreterPool pool,
    Uint8List bytes,
    int inputSize,
    PerformanceConfig config, {
    bool useIsolateInterpreter = true,
  }) async {
    await pool.initialize(
      (options, _) async {
        final interpreter = Interpreter.fromBuffer(bytes, options: options);
        return prepareSquareInput(
          interpreter,
          inputSize,
          'EnsembleLandmarkModelBase(${inputSize}px)',
        );
      },
      performanceConfig: config,
      useIsolateInterpreter: useIsolateInterpreter,
    );
  }

  /// Initializes all three scales onto the LiteRT Next [CompiledModel]
  /// backend instead of interpreter pools.
  ///
  /// Defaults match [SingleInterpreterModel.initCompiledFromBuffer]: the
  /// accelerator set goes through the GPU-then-CPU retry that
  /// flutter_litert's benchmarks call the production config, and precision
  /// defaults to fp32 because this model emits coordinates.
  ///
  /// Every instance is compared once with a plain CPU [Interpreter]. A GPU
  /// model that disagrees is rebuilt on the CPU; a CPU model that disagrees
  /// throws a [StateError].
  Future<void> initializeCompiledFromBuffers({
    required Uint8List bytes256,
    required Uint8List bytes320,
    required Uint8List bytes384,
    bool forceCpu = false,
    Set<Accelerator> accelerators = const {Accelerator.cpu},
    Precision precision = Precision.fp32,
    void Function(Object error)? onGpuFallback,
  }) async {
    await _release();
    final pools = <CompiledModelPool>[];
    final active = <Accelerator>{};
    // Once one instance had to leave the GPU, the others go to the CPU too.
    var onCpu = forceCpu;
    void build(Uint8List bytes, int size) {
      final pool = CompiledModelPool();
      pool.initialize(
        poolSize: _poolSize,
        inputFloats: size * size * 3,
        create: () {
          final created = createVerifiedCompiledModel(
            bytes,
            label: '$runtimeType ${size}px',
            accelerators: accelerators,
            precision: precision,
            forceCpu: onCpu,
            onGpuFallback: onGpuFallback,
          );
          onCpu = created.onCpu;
          active.addAll(created.model.accelerators);
          return created.model;
        },
      );
      pools.add(pool);
    }

    try {
      build(bytes256, _size256);
      build(bytes320, _size320);
      build(bytes384, _size384);
    } catch (_) {
      for (final pool in pools) {
        pool.dispose();
      }
      rethrow;
    }
    _cm256 = pools[0];
    _cm320 = pools[1];
    _cm384 = pools[2];
    _activeAccelerators = active;
    _useCompiled = true;
  }

  /// The input size used for cropping (largest model size = 384).
  int get inputSize => _size384;

  /// Runs the 18-pass ensemble and returns denormalized (x, y) coordinate pairs.
  Future<List<(double, double)>> predictRaw(
    cv.Mat crop384,
    CropMetadata meta,
  ) async {
    final tempMats = <cv.Mat>[];
    cv.Mat temp(cv.Mat mat) {
      tempMats.add(mat);
      return mat;
    }

    final outputLen = numLandmarks * 2;

    try {
      // Every input is made before the first run starts, so nothing can throw
      // while runs that still read these Mats are on their way.
      final crop256 = temp(cv.resize(crop384, (_size256, _size256)));
      final crop320 = temp(cv.resize(crop384, (_size320, _size320)));
      final inputs =
          <({InterpreterPool? pool, int size, double scale, cv.Mat mat})>[];
      for (final (pool, crop, size) in [
        (_pool256, crop256, _size256),
        (_pool320, crop320, _size320),
        (_pool384, crop384, _size384),
      ]) {
        for (final scale in _scales) {
          final scaled = _scaleCrop(crop, scale, size);
          if (!identical(scaled, crop)) temp(scaled);
          inputs.add((pool: pool, size: size, scale: scale, mat: scaled));
        }
      }
      final flips = [for (final input in inputs) temp(cv.flip(input.mat, 1))];

      // Future.wait completes only when every run has ended, also when one of
      // them fails, so the Mats below are free to go after it.
      final allPreds = await Future.wait([
        for (final (i, (:pool, :size, :scale, :mat)) in inputs.indexed) ...[
          _runModelRaw(
            pool,
            mat,
            size,
            outputLen,
          ).then((raw) => _unscaleCoords(raw, scale)),
          _runModelRaw(pool, flips[i], size, outputLen).then((raw) {
            final remapped = List<double>.filled(outputLen, 0.0);
            for (int i = 0; i < numLandmarks; i++) {
              final srcIdx = flipIndex[i];
              remapped[i * 2] = 1.0 - raw[srcIdx * 2];
              remapped[i * 2 + 1] = raw[srcIdx * 2 + 1];
            }
            return _unscaleCoords(remapped, scale);
          }),
        ],
      ]);

      final coords = <(double, double)>[];
      for (int i = 0; i < numLandmarks; i++) {
        double xSum = 0.0;
        double ySum = 0.0;
        for (final pred in allPreds) {
          xSum += pred[i * 2];
          ySum += pred[i * 2 + 1];
        }
        final xNorm = (xSum / allPreds.length).clamp(0.0, 1.0);
        final yNorm = (ySum / allPreds.length).clamp(0.0, 1.0);
        coords.add((
          xNorm * meta.cropW + meta.cx1,
          yNorm * meta.cropH + meta.cy1,
        ));
      }

      return coords;
    } finally {
      for (final mat in tempMats) {
        mat.dispose();
      }
    }
  }

  cv.Mat _scaleCrop(cv.Mat crop, double scale, int inputSize) {
    if ((scale - 1.0).abs() < 1e-6) return crop;

    if (scale < 1.0) {
      final newH = (inputSize * scale).round();
      final newW = (inputSize * scale).round();
      final offsetY = (inputSize - newH) ~/ 2;
      final offsetX = (inputSize - newW) ~/ 2;
      final cropped = crop.region(cv.Rect(offsetX, offsetY, newW, newH));
      try {
        return cv.resize(cropped, (inputSize, inputSize));
      } finally {
        cropped.dispose();
      }
    } else {
      final padH = (inputSize * (scale - 1.0) / 2.0).round();
      final padW = (inputSize * (scale - 1.0) / 2.0).round();
      final padded = cv.copyMakeBorder(
        crop,
        padH,
        padH,
        padW,
        padW,
        cv.BORDER_REFLECT_101,
      );
      try {
        return cv.resize(padded, (inputSize, inputSize));
      } finally {
        padded.dispose();
      }
    }
  }

  List<double> _unscaleCoords(List<double> coords, double scale) {
    if ((scale - 1.0).abs() < 1e-6) return coords;
    return List<double>.generate(
      coords.length,
      (i) => (coords[i] - 0.5) * scale + 0.5,
    );
  }

  Future<List<double>> _runModelRaw(
    InterpreterPool? pool,
    cv.Mat crop,
    int inputSize,
    int outputLen,
  ) async {
    if (_useCompiled) {
      final CompiledModelPool cm = inputSize == _size256
          ? _cm256!
          : inputSize == _size320
          ? _cm320!
          : _cm384!;
      return cm.withModel((model, input) async {
        ImageUtils.matToFloat32Simd(crop, buffer: input);
        final Float32List raw = (await model.runAsync([input]))[0];
        return List<double>.generate(outputLen, (i) => raw[i].clamp(0.0, 1.0));
      });
    }
    if (pool == null) {
      throw StateError('EnsembleLandmarkModelBase is not initialized.');
    }
    return pool.withInterpreter((interpreter, isolateInterpreter) async {
      // Converted straight into a flat buffer and handed to TFLite as a
      // ByteBuffer. This runner allocated its nested tensor per call, the same
      // pattern that cost roughly 290 ms/frame in LandmarkModelRunnerBase.
      final rgb = _inputBuffers[interpreter] = ImageUtils.matToFloat32Simd(
        crop,
        buffer: _inputBuffers[interpreter],
      );

      final out = _outputBuffers[interpreter] ??= Float32List(outputLen);
      final outputs = {0: out.buffer};
      if (isolateInterpreter != null) {
        await isolateInterpreter.runForMultipleInputs([rgb.buffer], outputs);
      } else {
        interpreter.runForMultipleInputs([rgb.buffer], outputs);
      }

      return List<double>.generate(outputLen, (i) => out[i].clamp(0.0, 1.0));
    });
  }

  /// Releases native resources held by all three interpreter pools.
  ///
  /// A prediction that is still running keeps its interpreters until it ends;
  /// use [disposeAsync] to wait for that.
  void dispose() => unawaited(disposeAsync());

  /// Releases native resources, and ends when all of them are released.
  Future<void> disposeAsync() => _release();

  Future<void> _release() async {
    final compiled = [_cm256, _cm320, _cm384];
    final pools = [_pool256, _pool320, _pool384];
    _cm256 = _cm320 = _cm384 = null;
    _pool256 = _pool320 = _pool384 = null;
    _useCompiled = false;
    _activeAccelerators = null;
    _inputBuffers.clear();
    _outputBuffers.clear();
    for (final pool in compiled) {
      pool?.dispose();
    }
    await Future.wait([for (final pool in pools) ?pool?.dispose()]);
  }
}
