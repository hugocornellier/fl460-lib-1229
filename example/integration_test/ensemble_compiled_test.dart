// EnsembleLandmarkModelBase must run on the compiled engine as it does on the
// Interpreter. predictRaw() used to need the Interpreter pools on both, so on
// the compiled engine every call failed with a null check error.
//
// The package has no ensemble model files. This test uses three tiny ones made
// by make_ensemble_models.py, which CI runs first (see that file to run it).

import 'package:animal_detection/animal_detection.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:opencv_dart/opencv_dart.dart' as cv;

const _points = 4;

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();
  const meta = CropMetadata(cx1: 0, cy1: 0, cropW: 1, cropH: 1);
  final models = <int, Uint8List>{};
  late cv.Mat crop;

  setUpAll(() async {
    for (final size in [256, 320, 384]) {
      final file = await rootBundle.load(
        'integration_test/test_images/ensemble_$size.tflite',
      );
      models[size] = file.buffer.asUint8List();
    }
    crop = cv.Mat.zeros(384, 384, cv.MatType.CV_8UC3);
    cv.randu(crop, cv.Scalar.all(0), cv.Scalar.all(255));
  });
  tearDownAll(() => crop.dispose());

  EnsembleLandmarkModelBase ensemble() => EnsembleLandmarkModelBase(
    numLandmarks: _points,
    flipIndex: const [0, 1, 2, 3],
    bundledModelPath: 'unused',
    getEnsembleModels: ({onProgress}) async => (models[256]!, models[320]!),
  );

  Future<List<(double, double)>> interpreterResult() async {
    final model = ensemble();
    addTearDown(model.dispose);
    await model.initializeFromBuffers(
      bytes256: models[256]!,
      bytes320: models[320]!,
      bytes384: models[384]!,
      performanceConfig: const PerformanceConfig(),
      useIsolateInterpreter: false,
    );
    return model.predictRaw(crop, meta);
  }

  testWidgets('control: the Interpreter runs the ensemble', (_) async {
    expect(await interpreterResult(), hasLength(_points));
  });

  for (final size in [256, 320, 384]) {
    testWidgets('control: the compiled engine runs the $size px model alone', (
      _,
    ) async {
      final model = LandmarkModelRunnerBase(
        inputSize: size,
        numLandmarks: _points,
        modelPath: 'unused',
      );
      addTearDown(model.dispose);
      await model.initializeCompiledFromBuffer(models[size]!);
      final scaled = cv.resize(crop, (size, size));
      addTearDown(scaled.dispose);
      expect(await model.predictRaw(scaled, meta), hasLength(_points));
    });
  }

  testWidgets('the compiled engine runs the ensemble, with the same result', (
    _,
  ) async {
    final model = ensemble();
    addTearDown(model.dispose);
    await model.initializeCompiledFromBuffers(
      bytes256: models[256]!,
      bytes320: models[320]!,
      bytes384: models[384]!,
    );
    final compiled = await model.predictRaw(crop, meta);
    final interpreter = await interpreterResult();
    expect(compiled, hasLength(_points));
    for (var i = 0; i < _points; i++) {
      expect(compiled[i].$1, closeTo(interpreter[i].$1, 0.01));
      expect(compiled[i].$2, closeTo(interpreter[i].$2, 0.01));
    }
  });
}
