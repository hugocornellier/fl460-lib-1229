// The CompiledModel engine must never be the reason a detector does not work:
// whatever accelerators are asked for, every model loads and the detector finds
// what the Interpreter finds, on the Interpreter itself when it has to.

import 'package:animal_detection/animal_detection.dart';
// ignore: implementation_imports
import 'package:animal_detection/src/animal_detector_core.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';

const _stages = ['body detector', 'species classifier', 'pose'];
const _mapping = 'packages/animal_detection/assets/models/species_mapping.json';

/// The tolerance of cm_parity_test.dart: scores within 0.02, places within 10
/// pixels.
void _expectSame(List<Animal> actual, List<Animal> expected) {
  expect(actual, hasLength(expected.length));
  for (var i = 0; i < expected.length; i++) {
    final got = actual[i];
    final want = expected[i];
    expect(got.species, want.species);
    expect(got.breed, want.breed);
    expect(got.score, closeTo(want.score, 0.02));
    expect(got.speciesConfidence, closeTo(want.speciesConfidence!, 0.02));
    expect(got.boundingBox.left, closeTo(want.boundingBox.left, 10));
    expect(got.boundingBox.top, closeTo(want.boundingBox.top, 10));
    expect(got.boundingBox.right, closeTo(want.boundingBox.right, 10));
    expect(got.boundingBox.bottom, closeTo(want.boundingBox.bottom, 10));
    final points = got.pose!.landmarks;
    final wantPoints = want.pose!.landmarks;
    expect(points, hasLength(wantPoints.length));
    for (var j = 0; j < wantPoints.length; j++) {
      expect(points[j].type, wantPoints[j].type);
      expect(points[j].confidence, closeTo(wantPoints[j].confidence, 0.02));
      expect(points[j].x, closeTo(wantPoints[j].x, 10));
      expect(points[j].y, closeTo(wantPoints[j].y, 10));
    }
  }
}

/// The Interpreter on the CPU. On iOS its default is the Metal delegate, which
/// puts some body points elsewhere, so it cannot say what the answer must be.
const _onCpu = PerformanceConfig.disabled;

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();
  const timeout = Timeout(Duration(minutes: 6));

  late Uint8List photo;
  late List<Animal> expected;

  setUpAll(() async {
    final file = await rootBundle.load('integration_test/test_images/cat.jpg');
    photo = file.buffer.asUint8List();
    final detector = await AnimalDetector.create(performanceConfig: _onCpu);
    expected = await detector.detect(photo);
    await detector.dispose();
    expect(expected, isNotEmpty);
    expect(expected.first.pose!.landmarks, isNotEmpty);
  });

  final requests = <String, (Set<Accelerator>, Matcher)>{
    'cpu only': (const {Accelerator.cpu}, equals('cpu')),
    'gpu or cpu': (const {Accelerator.gpu, Accelerator.cpu}, anything),
    'gpu only': (const {Accelerator.gpu}, anything),
  };
  for (final MapEntry(key: name, value: (accelerators, active))
      in requests.entries) {
    testWidgets('$name finds what the Interpreter finds', (_) async {
      final detector = await AnimalDetector.create(
        useCompiledModel: true,
        accelerators: accelerators,
        performanceConfig: _onCpu,
      );
      addTearDown(detector.dispose);
      debugPrint('$name runs on ${detector.activeAccelerator}');
      expect(detector.activeAccelerator, active);
      _expectSame(await detector.detect(photo), expected);
    }, timeout: timeout);
  }

  // The switch that rejects a model is not visible in the worker isolate, so
  // these run the pipeline that the worker runs, here.
  for (final rejected in [
    for (final stage in _stages) {stage},
    _stages.toSet(),
  ]) {
    testWidgets('rejected: ${rejected.join(', ')}', (_) async {
      final models = AnimalModels.bundled();
      final files = AnimalDetector.modelFilesFor();
      final logs = <String>[];
      final print = debugPrint;
      debugPrint = (message, {wrapWidth}) => logs.add('$message');
      AnimalDetectorCore.debugRejectCompiledModels = rejected;
      final core = AnimalDetectorCore(performanceConfig: _onCpu);
      try {
        await core.initializeFromBuffers(
          bodyDetectorBytes: await models.load(files[0]),
          classifierBytes: await models.load(files[1]),
          speciesMappingJson: await rootBundle.loadString(_mapping),
          poseModelBytes: await models.load(files[2]),
          useIsolateInterpreter: false,
          useCompiledModel: true,
          accelerators: const {Accelerator.cpu},
        );
      } finally {
        AnimalDetectorCore.debugRejectCompiledModels = const {};
        debugPrint = print;
      }
      addTearDown(core.dispose);
      expect(core.isInitialized, isTrue);
      expect(
        core.activeAccelerator,
        rejected.length == _stages.length ? isNull : 'cpu',
      );
      // One line for each stage that fell back.
      final fellBack = logs.where((line) => line.contains('using Interpreter'));
      expect(fellBack, hasLength(rejected.length));
      _expectSame(await core.detect(photo), expected);
    }, timeout: timeout);
  }
}
