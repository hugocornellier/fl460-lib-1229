// Starting, restarting and stopping a detector, in every order an app can do
// it, what a detector that is not ready answers, and every kind of input.

import 'dart:io';

import 'package:animal_detection/animal_detection.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:opencv_dart/opencv_dart.dart' as cv;

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  late Uint8List photo;

  setUpAll(() async {
    final file = await rootBundle.load('integration_test/test_images/cat.jpg');
    final full = cv.imdecode(file.buffer.asUint8List(), cv.IMREAD_COLOR);
    final small = cv.resize(full, (480, 480 * full.rows ~/ full.cols));
    photo = cv.imencode('.png', small).$2;
    full.dispose();
    small.dispose();
  });

  final notReady = throwsA(
    isA<StateError>().having(
      (e) => e.message,
      'message',
      'AnimalDetector not initialized. Call initialize() first.',
    ),
  );

  CameraFrame frame({int extraBytes = 0}) => CameraFrame(
    bytes: Uint8List(64 * 48 * 4 + extraBytes),
    width: 64,
    height: 48,
    strideCols: 64,
    conversion: CameraFrameConversion.bgra2bgr,
  );

  testWidgets('a detector that is not ready answers through the Future', (
    _,
  ) async {
    final detector = AnimalDetector();
    final mat = cv.Mat.zeros(8, 8, cv.MatType.CV_8UC3);
    final empty = cv.Mat.empty();
    addTearDown(mat.dispose);
    addTearDown(empty.dispose);
    // Built first: a call that threw at once would end the test here.
    final calls = <String, Future<Object?>>{
      'detect': detector.detect(photo),
      // The file does not exist, but the detector is checked first.
      'detectFromFilepath': detector.detectFromFilepath('no-such-file.jpg'),
      'detectFromMat': detector.detectFromMat(mat),
      'detectFromMat, empty': detector.detectFromMat(empty),
      'detectFromMatBytes': detector.detectFromMatBytes(
        Uint8List(0),
        width: 1,
        height: 1,
      ),
      'detectFromCameraFrame': detector.detectFromCameraFrame(frame()),
      'detectFromCameraImage': detector.detectFromCameraImage(Object()),
    };
    await Future.wait([
      for (final MapEntry(key: name, value: call) in calls.entries)
        expectLater(call, notReady, reason: name),
    ]);
    expect(detector.isReady, isFalse);
    expect(detector.isInitialized, isFalse);
    expect(detector.activeAccelerator, isNull);
  });

  testWidgets('initialize on a ready detector starts it again', (_) async {
    final detector = await AnimalDetector.create();
    addTearDown(detector.dispose);
    expect(detector.activeAccelerator, isNull);
    await detector.initialize(
      useCompiledModel: true,
      accelerators: const {Accelerator.cpu},
    );
    expect(detector.isReady, isTrue);
    expect(detector.activeAccelerator, 'cpu');
    expect(await detector.detect(photo), isNotEmpty);
  });

  testWidgets('two calls to initialize at once leave one ready detector', (
    _,
  ) async {
    final detector = AnimalDetector();
    addTearDown(detector.dispose);
    await Future.wait([detector.initialize(), detector.initialize()]);
    expect(detector.isReady, isTrue);
    expect(await detector.detect(photo), isNotEmpty);
    await detector.dispose();
    expect(detector.isReady, isFalse);
  });

  testWidgets('dispose while initialize is running wins', (_) async {
    final detector = AnimalDetector();
    final started = detector.initialize();
    final stopped = detector.dispose();
    await started;
    await stopped;
    expect(detector.isReady, isFalse);
    await expectLater(detector.detect(photo), notReady);
  });

  testWidgets('dispose lets the calls before it finish', (_) async {
    final detector = await AnimalDetector.create();
    final results = [for (int i = 0; i < 3; i++) detector.detect(photo)];
    final stopped = detector.dispose();
    expect(detector.isReady, isFalse);
    for (final result in results) {
      expect(await result, isNotEmpty);
    }
    await stopped;
  });

  testWidgets('a failed load can be followed by a good one', (_) async {
    final detector = AnimalDetector();
    addTearDown(detector.dispose);
    for (final useCompiledModel in [false, true]) {
      // Each model in turn, so that the ones before it are already open.
      for (final broken in AnimalDetector.modelFilesFor()) {
        await expectLater(
          detector.initialize(
            useCompiledModel: useCompiledModel,
            accelerators: const {Accelerator.cpu},
            models: AnimalModels.custom((name) async {
              final bytes = await AnimalModels.bundled().load(name);
              // Not a model: the start is right, the rest is missing.
              return name == broken
                  ? Uint8List.sublistView(bytes, 0, 1000)
                  : bytes;
            }),
          ),
          throwsA(anything),
          reason: '$broken, useCompiledModel: $useCompiledModel',
        );
        expect(detector.isReady, isFalse);
      }
    }
    await detector.initialize();
    expect(await detector.detect(photo), isNotEmpty);
  });

  group('inputs', () {
    final detector = AnimalDetector();
    late cv.Mat bgr;
    late List<Animal> expected;

    setUpAll(() async {
      await detector.initialize();
      bgr = cv.imdecode(photo, cv.IMREAD_COLOR);
      expected = await detector.detect(photo);
      expect(expected, isNotEmpty);
    });
    tearDownAll(() async {
      bgr.dispose();
      await detector.dispose();
    });

    void expectSame(List<Animal> actual) {
      expect(actual, hasLength(expected.length));
      for (var i = 0; i < expected.length; i++) {
        expect(actual[i].species, expected[i].species);
        expect(actual[i].score, closeTo(expected[i].score, 0.02));
        expect(
          actual[i].boundingBox.left,
          closeTo(expected[i].boundingBox.left, 10),
        );
        expect(
          actual[i].boundingBox.bottom,
          closeTo(expected[i].boundingBox.bottom, 10),
        );
      }
    }

    testWidgets('a file path', (_) async {
      final folder = Directory.systemTemp.createTempSync('animal_detection');
      addTearDown(() => folder.deleteSync(recursive: true));
      final file = File('${folder.path}/photo.png')..writeAsBytesSync(photo);
      expectSame(await detector.detectFromFilepath(file.path));
      await expectLater(
        detector.detectFromFilepath('${folder.path}/missing.png'),
        throwsA(isA<FileSystemException>()),
      );
    });

    testWidgets('a Mat, with and without its size', (_) async {
      expectSame(await detector.detectFromMat(bgr));
      expectSame(
        await detector.detectFromMat(
          bgr,
          imageWidth: bgr.cols,
          imageHeight: bgr.rows,
        ),
      );
    });

    testWidgets('raw BGR bytes', (_) async {
      expectSame(
        await detector.detectFromMatBytes(
          bgr.data,
          width: bgr.cols,
          height: bgr.rows,
        ),
      );
    });

    testWidgets('a BGRA image', (_) async {
      final bgra = cv.cvtColor(bgr, cv.COLOR_BGR2BGRA);
      addTearDown(bgra.dispose);
      expectSame(await detector.detectFromMat(bgra));
      expectSame(
        await detector.detectFromMatBytes(
          bgra.data,
          width: bgra.cols,
          height: bgra.rows,
          matType: 24,
        ),
      );
    });

    testWidgets('a grayscale image', (_) async {
      final gray = cv.cvtColor(bgr, cv.COLOR_BGR2GRAY);
      final grayAsBgr = cv.cvtColor(gray, cv.COLOR_GRAY2BGR);
      addTearDown(gray.dispose);
      addTearDown(grayAsBgr.dispose);
      final animals = await detector.detectFromMat(gray);
      final same = await detector.detectFromMat(grayAsBgr);
      expect(same, isNotEmpty);
      expect(animals, hasLength(same.length));
      expect(animals.first.score, closeTo(same.first.score, 0.02));
    });

    testWidgets('pixels of the wrong length are refused with both numbers', (
      _,
    ) async {
      final wrongLength = throwsA(
        isA<StateError>().having(
          (e) => e.message,
          'message',
          allOf(contains('12289'), contains('12288')),
        ),
      );
      await expectLater(
        detector.detectFromCameraFrame(frame(extraBytes: 1)),
        wrongLength,
      );
      await expectLater(
        detector.detectFromMatBytes(Uint8List(12289), width: 64, height: 64),
        wrongLength,
      );
      expectSame(await detector.detect(photo));
    });
  });
}
