import 'dart:io';
import 'dart:isolate';

import 'package:flutter/services.dart';
import 'package:flutter_litert/native.dart';
import 'package:opencv_dart/opencv_dart.dart' as cv;

import 'animal_detector_core.dart';
import 'animal_model_files.dart';
import 'model_loading/animal_detection_models.dart';
import 'model_notice.dart';
import 'types.dart';
import 'util/image_check.dart';
import 'util/image_utils.dart';

class _AnimalIsolateStartupData {
  const _AnimalIsolateStartupData({
    required this.sendPort,
    required this.bodyDetectorBytes,
    required this.classifierBytes,
    required this.speciesMappingJson,
    required this.poseModelBytes,
    required this.poseModelName,
    required this.enablePose,
    required this.cropMargin,
    required this.detThreshold,
    required this.performanceModeName,
    required this.numThreads,
    required this.posePerformanceModeName,
    required this.poseNumThreads,
    required this.useCompiledModel,
    required this.compiledForceCpu,
    required this.acceleratorIndices,
    required this.precisionIndex,
  });

  final SendPort sendPort;
  final TransferableTypedData bodyDetectorBytes;
  final TransferableTypedData classifierBytes;
  final String speciesMappingJson;
  final TransferableTypedData? poseModelBytes;
  final String poseModelName;
  final bool enablePose;
  final double cropMargin;
  final double detThreshold;
  final String performanceModeName;
  final int? numThreads;
  final String? posePerformanceModeName;
  final int? poseNumThreads;
  final bool useCompiledModel;
  final bool compiledForceCpu;
  final List<int> acceleratorIndices;
  final int precisionIndex;
}

/// On-device animal detection using a multi-stage LiteRT pipeline.
///
/// The detector owns one background isolate. Model loading and all inference
/// run there, matching the execution model used by the object, face, pose, and
/// hand detection packages.
class AnimalDetector {
  // The version in pubspec.yaml. A unit test compares the two.
  static const String _packageVersion = '5.1.0';
  static const String _pipelineVersion = 'pipeline_v1';

  /// Version key for the default animal detection pipeline.
  ///
  /// Downstream caches can use this to invalidate stored detections when model
  /// weights, preprocessing, post-processing, thresholds, or coordinate
  /// conventions change.
  static const String modelVersion =
      'animal_detection:$_packageVersion:poseModel=rtmpose:pose=true:'
      '$_pipelineVersion';

  /// Builds a version key for a specific animal detector configuration.
  static String modelVersionFor({
    AnimalPoseModel poseModel = AnimalPoseModel.rtmpose,
    bool enablePose = true,
  }) =>
      'animal_detection:$_packageVersion:poseModel=${poseModel.name}:'
      'pose=$enablePose:$_pipelineVersion';

  /// Creates an uninitialized detector with the requested pipeline settings.
  AnimalDetector({
    this.poseModel = AnimalPoseModel.rtmpose,
    this.enablePose = true,
    this.cropMargin = 0.20,
    this.detThreshold = 0.5,
    this.performanceConfig = const PerformanceConfig(),
    this.posePerformanceConfig,
  });

  /// Creates and initializes an animal detector in one step.
  ///
  /// [models] says where the model files come from; the default,
  /// [AnimalModels.bundled], reads the files the app bundled with
  /// `dart run animal_detection:download_models`. Use
  /// [AnimalModels.download] to download them at run time instead, or
  /// [AnimalModels.bundledThenDownload] or [AnimalModels.custom]. Only the
  /// files of this configuration ([modelFilesFor]) are loaded. A file that
  /// cannot be loaded throws an [AnimalModelException].
  static Future<AnimalDetector> create({
    AnimalPoseModel poseModel = AnimalPoseModel.rtmpose,
    bool enablePose = true,
    double cropMargin = 0.20,
    double detThreshold = 0.5,
    PerformanceConfig performanceConfig = const PerformanceConfig(),
    PerformanceConfig? posePerformanceConfig,
    AnimalModels? models,
    bool useCompiledModel = false,
    Set<Accelerator> accelerators = const {Accelerator.gpu, Accelerator.cpu},
    Precision precision = Precision.fp32,
  }) async {
    final detector = AnimalDetector(
      poseModel: poseModel,
      enablePose: enablePose,
      cropMargin: cropMargin,
      detThreshold: detThreshold,
      performanceConfig: performanceConfig,
      posePerformanceConfig: posePerformanceConfig,
    );
    await detector.initialize(
      models: models,
      useCompiledModel: useCompiledModel,
      accelerators: accelerators,
      precision: precision,
    );
    return detector;
  }

  /// Body-pose model variant used when [enablePose] is true.
  final AnimalPoseModel poseModel;

  /// Whether body-pose estimation runs after detection and classification.
  final bool enablePose;

  /// Fractional margin added around each detected body before pose inference.
  final double cropMargin;

  /// Minimum SSD score accepted as an animal detection.
  final double detThreshold;

  /// Delegate configuration for the classic Interpreter backend.
  final PerformanceConfig performanceConfig;

  /// Optional Interpreter configuration for the pose stage alone.
  ///
  /// Null means [performanceConfig], except that [AnimalPoseModel.rtmpose] runs
  /// on XNNPACK on iOS and macOS in place of Metal or Core ML, which both give
  /// wrong keypoints for that model.
  final PerformanceConfig? posePerformanceConfig;

  _AnimalDetectorWorker? _worker;

  /// Whether the background worker has initialized all requested models.
  bool get isReady => _worker?.isReady ?? false;

  /// Alias retained for consistency with the previous API.
  bool get isInitialized => isReady;

  /// Where the LiteRT Next [CompiledModel] engine runs the models: `'gpu'` when
  /// at least one of them runs on the GPU, else `'npu'` or `'cpu'`.
  ///
  /// Null when the Interpreter runs all of them, because `useCompiledModel` was
  /// false or because every CompiledModel was rejected at load, and null when
  /// the detector is not ready.
  String? get activeAccelerator => isReady ? _worker?.activeAccelerator : null;

  /// Model files a detector with these settings loads: the body detector, the
  /// species classifier and, when [enablePose] is true, the pose model of
  /// [poseModel]. Use it to choose what to bundle
  /// (`dart run animal_detection:download_models --models ...`), or with
  /// [AnimalModels.missing] and [AnimalModels.download] to download them
  /// ahead of time with progress.
  static List<String> modelFilesFor({
    AnimalPoseModel poseModel = AnimalPoseModel.rtmpose,
    bool enablePose = true,
  }) => animalModelFilesFor(poseModel: poseModel, enablePose: enablePose);

  /// Loads the models and starts the background detection isolate.
  ///
  /// [models] says where the model files come from; the default,
  /// [AnimalModels.bundled], reads the files the app bundled with
  /// `dart run animal_detection:download_models`. Use
  /// [AnimalModels.download] to download them at run time instead, or
  /// [AnimalModels.bundledThenDownload] or [AnimalModels.custom]. Only the
  /// files of this configuration ([modelFilesFor]) are loaded. A file that
  /// cannot be loaded throws an [AnimalModelException].
  ///
  /// The bytes are resolved on the calling isolate and sent to the worker.
  ///
  /// Calling it on a detector that is ready disposes its models and loads
  /// again with the new options. Overlapping calls to [initialize] and
  /// [dispose] run one after another, in the order they were made.
  ///
  /// [useCompiledModel] opts every stage into LiteRT Next CompiledModel. It is
  /// off by default. [accelerators] and [precision] configure that backend;
  /// [performanceConfig] remains specific to the classic Interpreter backend.
  Future<void> initialize({
    AnimalModels? models,
    bool useCompiledModel = false,
    Set<Accelerator> accelerators = const {Accelerator.gpu, Accelerator.cpu},
    Precision precision = Precision.fp32,
  }) => _inOrder(() async {
    registerAnimalModelNotice();
    final source = models ?? AnimalModels.bundled();
    final files = modelFilesFor(poseModel: poseModel, enablePose: enablePose);
    final results = await Future.wait<Object>([
      for (final file in files) source.load(file),
      rootBundle.loadString(animalSpeciesMappingAsset),
    ]);
    final modelBytes = results.sublist(0, files.length).cast<Uint8List>();
    final mapping = results.last as String;
    final Uint8List? poseBytes = enablePose ? modelBytes[2] : null;

    await _startWorker(
      bodyDetectorBytes: modelBytes[0],
      classifierBytes: modelBytes[1],
      speciesMappingJson: mapping,
      poseModelBytes: poseBytes,
      useCompiledModel: useCompiledModel,
      compiledForceCpu: false,
      accelerators: accelerators,
      precision: precision,
    );
  });

  /// Starts the detector from model bytes already loaded by the caller.
  ///
  /// [useIsolateInterpreter] is retained for source compatibility. The public
  /// detector now owns an outer worker isolate, so nested IsolateInterpreters
  /// are always disabled inside that worker.
  Future<void> initializeFromBuffers({
    required Uint8List bodyDetectorBytes,
    required Uint8List classifierBytes,
    required String speciesMappingJson,
    Uint8List? poseModelBytes,
    bool useIsolateInterpreter = true,
    bool useCompiledModel = false,
    bool compiledForceCpu = false,
    Set<Accelerator> accelerators = const {Accelerator.gpu, Accelerator.cpu},
    Precision precision = Precision.fp32,
  }) => _inOrder(
    () => _startWorker(
      bodyDetectorBytes: bodyDetectorBytes,
      classifierBytes: classifierBytes,
      speciesMappingJson: speciesMappingJson,
      poseModelBytes: poseModelBytes,
      useCompiledModel: useCompiledModel,
      compiledForceCpu: compiledForceCpu,
      accelerators: accelerators,
      precision: precision,
    ),
  );

  Future<void> _startWorker({
    required Uint8List bodyDetectorBytes,
    required Uint8List classifierBytes,
    required String speciesMappingJson,
    required Uint8List? poseModelBytes,
    required bool useCompiledModel,
    required bool compiledForceCpu,
    required Set<Accelerator> accelerators,
    required Precision precision,
  }) async {
    await _stopWorker();

    final worker = _AnimalDetectorWorker();
    try {
      await worker.initialize(
        startupData: (sendPort) => _AnimalIsolateStartupData(
          sendPort: sendPort,
          bodyDetectorBytes: TransferableTypedData.fromList([
            bodyDetectorBytes,
          ]),
          classifierBytes: TransferableTypedData.fromList([classifierBytes]),
          speciesMappingJson: speciesMappingJson,
          poseModelBytes: poseModelBytes == null
              ? null
              : TransferableTypedData.fromList([poseModelBytes]),
          poseModelName: poseModel.name,
          enablePose: enablePose,
          cropMargin: cropMargin,
          detThreshold: detThreshold,
          performanceModeName: performanceConfig.mode.name,
          numThreads: performanceConfig.numThreads,
          posePerformanceModeName: posePerformanceConfig?.mode.name,
          poseNumThreads: posePerformanceConfig?.numThreads,
          useCompiledModel: useCompiledModel,
          compiledForceCpu: compiledForceCpu,
          acceleratorIndices: accelerators.map((a) => a.index).toList(),
          precisionIndex: precision.index,
        ),
      );
    } catch (_) {
      await worker.dispose();
      rethrow;
    }
    _worker = worker;
  }

  /// Ends when the last start or stop so far has ended.
  Future<void> _lastStep = Future<void>.value();

  /// Runs [step] after every earlier start and stop has ended, whether it
  /// failed or not. Two starts can then never run at the same time and lose
  /// one of their workers.
  Future<void> _inOrder(Future<void> Function() step) {
    final Future<void> done = _lastStep.then((_) => step());
    _lastStep = done.then((_) {}, onError: (Object _) {});
    return done;
  }

  /// Disposes the current worker, if there is one. [_worker] is cleared before
  /// anything is awaited.
  Future<void> _stopWorker() async {
    final worker = _worker;
    _worker = null;
    await worker?.disposeGracefully(timeout: _workerDisposeTimeout);
  }

  /// Detects animals from encoded JPEG, PNG, or other OpenCV image bytes.
  ///
  /// Returns an empty list when no animals are found. Throws a [StateError] when the
  /// bytes cannot be decoded as an image, or when the image is too small or too
  /// thin (a side under 2 pixels, or one side over 400 times the other). An
  /// error from the models is thrown, not hidden.
  Future<List<Animal>> detect(Uint8List imageBytes) async {
    final result = await _requireWorker().sendRequest<List<dynamic>>('detect', {
      'bytes': TransferableTypedData.fromList([imageBytes]),
    });
    return _deserializeAnimals(result);
  }

  /// Detects animals in an image file at [path].
  ///
  /// Convenience wrapper that reads the file and calls [detect].
  ///
  /// Throws a [StateError] if [initialize] has not been called successfully,
  /// and a [FileSystemException] if the file cannot be read.
  Future<List<Animal>> detectFromFilepath(String path) async {
    _requireWorker();
    return detect(await File(path).readAsBytes());
  }

  /// Detects animals from a pre-decoded OpenCV matrix.
  ///
  /// The supplied matrix remains owned by the caller. It is read as BGR; a
  /// grayscale or BGRA matrix is converted in the worker.
  /// Accepts a non-continuous Mat, such as the view `mat.region(...)` returns.
  /// `Mat.data` ignores row stride, so such a Mat is packed into a continuous
  /// copy before its bytes are read; passing a cropped view is safe and needs
  /// no `.clone()` at the call site. The supplied Mat is left untouched.
  ///
  /// [imageWidth] and [imageHeight] default to the size of [image]. There is no
  /// need to pass them.
  Future<List<Animal>> detectFromMat(
    cv.Mat image, {
    int? imageWidth,
    int? imageHeight,
  }) async {
    final worker = _requireWorker();
    checkImageSize(image.cols, image.rows);
    final int width = imageWidth ?? image.cols;
    final int height = imageHeight ?? image.rows;
    checkImageSize(width, height);
    // Mat.data ignores row stride, so a non-continuous Mat (e.g. an ROI view
    // from region()) would ship scrambled pixels. Pack it into a continuous
    // copy first; TransferableTypedData.fromList copies the bytes
    // synchronously, so the clone can be disposed immediately after.
    final cv.Mat src = image.isContinuous ? image : image.clone();
    final Map<String, Object> fields;
    try {
      fields = {
        'bytes': TransferableTypedData.fromList([src.data]),
        'width': width,
        'height': height,
        'matType': src.type.value,
      };
    } finally {
      if (!identical(src, image)) src.dispose();
    }
    final result = await worker.sendRequest<List<dynamic>>('detectMat', fields);
    return _deserializeAnimals(result);
  }

  /// Detects animals from raw pixel bytes, without an OpenCV matrix.
  ///
  /// The bytes are sent to the worker, which builds the matrix there.
  ///
  /// - [bytes]: the pixels, row after row without padding.
  /// - [width] and [height]: the image size in pixels.
  /// - [matType]: the OpenCV type of the pixels. The default, 16 (CV_8UC3), is
  ///   BGR. 0 (CV_8UC1, grayscale) and 24 (CV_8UC4, BGRA) are accepted too.
  ///
  /// Throws a [StateError] when the detector is not initialized, when the length
  /// of [bytes] does not match the size and type, or when the image is too small
  /// or too thin.
  Future<List<Animal>> detectFromMatBytes(
    Uint8List bytes, {
    required int width,
    required int height,
    int matType = 16,
  }) async {
    final worker = _requireWorker();
    checkImageSize(width, height);
    final result = await worker.sendRequest<List<dynamic>>('detectMat', {
      'bytes': TransferableTypedData.fromList([bytes]),
      'width': width,
      'height': height,
      'matType': matType,
    });
    return _deserializeAnimals(result);
  }

  /// Detects animals directly from a camera frame prepared by flutter_litert.
  ///
  /// Colour conversion, optional rotation/downscaling, and inference all run
  /// in this detector's worker isolate.
  ///
  /// Throws a [StateError] when the frame is too small or too thin, or when
  /// scaling it down to [maxDim] would make it so.
  Future<List<Animal>> detectFromCameraFrame(
    CameraFrame frame, {
    int? maxDim,
  }) async {
    final worker = _requireWorker();
    checkFrameSize(frame, maxDim);
    final result = await worker.sendRequest<List<dynamic>>(
      'detectCameraFrame',
      cameraFrameRpcFields(frame, {'maxDim': maxDim}),
    );
    return _deserializeAnimals(result);
  }

  /// Convenience wrapper accepting a package:camera `CameraImage`-shaped
  /// object without taking a hard dependency on package:camera.
  ///
  /// [isBgra] selects BGRA vs. RGBA for the desktop single-plane path; ignored
  /// for YUV input (Android/iOS). When omitted, the byte order is read from the
  /// frame's `format.raw`: `'BGRA'` (camera_desktop 2.x on every desktop
  /// platform) or 1111970369 (camera_avfoundation on iOS) selects BGRA, and
  /// `'RGBA'` (camera_desktop 1.x on Linux and Windows) or `'rgba8888'`
  /// (camera_web) selects RGBA. Any other value falls back to BGRA on macOS
  /// and RGBA elsewhere. Only pass this explicitly if you are using a
  /// non-standard camera plugin that delivers a different format.
  Future<List<Animal>> detectFromCameraImage(
    Object cameraImage, {
    CameraFrameRotation? rotation,
    bool? isBgra,
    int? maxDim,
  }) async {
    _requireWorker();
    final frame = prepareCameraFrameFromImage(
      cameraImage,
      rotation: rotation,
      isBgra: isBgra,
    );
    if (frame == null) return const <Animal>[];
    return detectFromCameraFrame(frame, maxDim: maxDim);
  }

  /// Releases the worker isolate and all native model resources.
  ///
  /// The detector is not ready any more as soon as this is called. Detections
  /// that were asked for before it still end normally.
  Future<void> dispose() {
    final Future<void> stopped = _stopWorker();
    return _inOrder(() async {
      await stopped;
      // An initialize() that was still running when this was called has ended
      // by now, and left a worker behind.
      await _stopWorker();
    });
  }

  _AnimalDetectorWorker _requireWorker() {
    final worker = _worker;
    if (worker == null || !worker.isReady) {
      throw StateError(
        'AnimalDetector not initialized. Call initialize() first.',
      );
    }
    return worker;
  }

  static List<Animal> _deserializeAnimals(List<dynamic> result) => result
      .map((item) => Animal.fromMap(Map<String, dynamic>.from(item as Map)))
      .toList();

  static cv.Mat _matFromBytes(
    int rows,
    int cols,
    cv.MatType type,
    Uint8List bytes,
  ) {
    final mat = cv.Mat.create(rows: rows, cols: cols, type: type);
    final Uint8List pixels = mat.data;
    if (pixels.length != bytes.length) {
      final int expected = pixels.length;
      mat.dispose();
      throw ArgumentError(
        'bytes.length ${bytes.length} does not match a '
        '$rows x $cols Mat of type $type ($expected bytes)',
      );
    }
    pixels.setAll(0, bytes);
    return mat;
  }

  @pragma('vm:entry-point')
  static void _isolateEntry(_AnimalIsolateStartupData data) async {
    final mainSendPort = data.sendPort;
    final workerReceivePort = ReceivePort();
    AnimalDetectorCore? detector;

    try {
      final performanceMode = PerformanceMode.values.byName(
        data.performanceModeName,
      );
      final poseMode = data.posePerformanceModeName == null
          ? null
          : PerformanceMode.values.byName(data.posePerformanceModeName!);
      detector = AnimalDetectorCore(
        poseModel: AnimalPoseModel.values.byName(data.poseModelName),
        enablePose: data.enablePose,
        cropMargin: data.cropMargin,
        detThreshold: data.detThreshold,
        performanceConfig: PerformanceConfig(
          mode: performanceMode,
          numThreads: data.numThreads,
        ),
        posePerformanceConfig: poseMode == null
            ? null
            : PerformanceConfig(
                mode: poseMode,
                numThreads: data.poseNumThreads,
              ),
      );
      await detector.initializeFromBuffers(
        bodyDetectorBytes: data.bodyDetectorBytes.materialize().asUint8List(),
        classifierBytes: data.classifierBytes.materialize().asUint8List(),
        speciesMappingJson: data.speciesMappingJson,
        poseModelBytes: data.poseModelBytes?.materialize().asUint8List(),
        useIsolateInterpreter: false,
        useCompiledModel: data.useCompiledModel,
        compiledForceCpu: data.compiledForceCpu,
        accelerators: data.acceleratorIndices
            .map((index) => Accelerator.values[index])
            .toSet(),
        precision: Precision.values[data.precisionIndex],
      );
      mainSendPort.send(workerReceivePort.sendPort);
    } catch (error, stackTrace) {
      mainSendPort.send({
        'error':
            'Animal detection isolate initialization failed: '
            '$error\n$stackTrace',
      });
      return;
    }

    Future<List<Map<String, dynamic>>> detectMat(cv.Mat mat) async {
      try {
        final animals = await detector!.detectFromMat(
          mat,
          imageWidth: mat.cols,
          imageHeight: mat.rows,
        );
        return animals.map((animal) => animal.toMap()).toList();
      } finally {
        mat.dispose();
      }
    }

    // One request at a time: the models reuse their input buffers, so a request
    // that starts while another is running would change that one's image.
    serveIsolateRpc(
      mainSendPort: mainSendPort,
      receivePort: workerReceivePort,
      handlers: {
        'activeAccelerator': (_) async => detector?.activeAccelerator,
        'detect': (message) async {
          final animals = await detector!.detect(_bytesOf(message));
          return animals.map((animal) => animal.toMap()).toList();
        },
        'detectMat': (message) => detectMat(
          _matFromBytes(
            message['height'] as int,
            message['width'] as int,
            cv.MatType(message['matType'] as int),
            _bytesOf(message),
          ),
        ),
        'detectCameraFrame': (message) => detectMat(
          ImageUtils.cameraFrameToBgrMat(
            cameraFrameFromRpcMessage(message, _bytesOf(message)),
            maxDim: message['maxDim'] as int?,
          ),
        ),
      },
      onDispose: () async {
        await detector?.dispose();
        detector = null;
      },
    );
  }

  static Uint8List _bytesOf(Map<dynamic, dynamic> message) =>
      (message['bytes'] as TransferableTypedData).materialize().asUint8List();
}

/// How long a worker isolate may take to load its models. Generous, because a
/// slow phone or a first GPU compilation can need more than half a minute.
const Duration _workerStartTimeout = Duration(seconds: 120);

/// How long [AnimalDetector.dispose] waits for the calls that are still queued
/// in the worker, before it stops the isolate.
const Duration _workerDisposeTimeout = Duration(seconds: 30);

class _AnimalDetectorWorker extends IsolateWorkerBase {
  @override
  String get workerDisposeOp => 'dispose';

  /// See [AnimalDetector.activeAccelerator]. Set once the models are loaded.
  String? activeAccelerator;

  Future<void> initialize({
    required _AnimalIsolateStartupData Function(SendPort) startupData,
  }) async {
    await initWorker(
      (sendPort) => Isolate.spawn(
        AnimalDetector._isolateEntry,
        startupData(sendPort),
        debugName: 'AnimalDetector',
      ),
      timeout: _workerStartTimeout,
      timeoutMessage: 'Animal detection isolate initialization timed out',
    );
    activeAccelerator = await sendRequest<String?>(
      'activeAccelerator',
      const {},
    );
  }
}
