// Detect calls that are started together, without awaiting each one, must each
// return the result of their own image. On the compiled engine they used to
// share the models' input buffers, so a call could return the result of an image
// from another call. It takes several different, small images to show that.

import 'dart:convert';

import 'package:animal_detection/animal_detection.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:opencv_dart/opencv_dart.dart' as cv;

const _photos = [
  'integration_test/test_images/cat.jpg',
  'integration_test/test_images/fox.jpg',
];
const _rounds = 20;

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();
  const timeout = Timeout(Duration(minutes: 10));
  final images = <cv.Mat>[];

  setUpAll(() async {
    for (final photo in _photos) {
      final file = await rootBundle.load(photo);
      final full = cv.imdecode(file.buffer.asUint8List(), cv.IMREAD_COLOR);
      final small = cv.resize(full, (480, 480 * full.rows ~/ full.cols));
      full.dispose();
      images.addAll([small, cv.flip(small, 1)]);
    }
  });
  tearDownAll(() {
    for (final image in images) {
      image.dispose();
    }
  });

  for (final (name, compiled) in [
    ('compiled engine', true),
    ('Interpreter', false),
  ]) {
    group(name, () {
      late AnimalDetector detector;
      late List<String> alone; // the result of each image, detected alone

      Future<String> detect(cv.Mat image) async {
        final animals = await detector.detectFromMat(
          image,
          imageWidth: image.cols,
          imageHeight: image.rows,
        );
        return jsonEncode([for (final animal in animals) animal.toMap()]);
      }

      setUpAll(() async {
        // XNNPACK, because the results are compared exactly: the Interpreter's
        // default on iOS is Metal, whose results differ in the last digits.
        detector = await AnimalDetector.create(
          useCompiledModel: compiled,
          performanceConfig: const PerformanceConfig.xnnpack(),
        );
        alone = [for (final image in images) await detect(image)];
        expect(alone, everyElement(isNot('[]')));
        expect(alone.toSet(), hasLength(images.length));
      });
      tearDownAll(() => detector.dispose());

      testWidgets('control: calls awaited one by one', (_) async {
        var wrong = 0;
        for (var round = 0; round < _rounds; round++) {
          for (var i = 0; i < images.length; i++) {
            if (await detect(images[i]) != alone[i]) wrong++;
          }
        }
        expect(wrong, 0, reason: 'of ${_rounds * images.length} calls');
      }, timeout: timeout);

      testWidgets('calls started together', (_) async {
        var wrong = 0;
        for (var round = 0; round < _rounds; round++) {
          final results = await Future.wait(images.map(detect));
          for (var i = 0; i < images.length; i++) {
            if (results[i] != alone[i]) wrong++;
          }
        }
        expect(wrong, 0, reason: 'of ${_rounds * images.length} calls');
      }, timeout: timeout);

      testWidgets('a call that fails does not disturb the others', (_) async {
        final noImage = Uint8List.fromList([0, 1, 2, 3, 4, 5]);
        final first = detect(images[0]);
        final failing = expectLater(detector.detect(noImage), throwsStateError);
        final last = detect(images[1]);
        expect(await first, alone[0]);
        await failing;
        expect(await last, alone[1]);
      }, timeout: timeout);

      testWidgets('dispose() lets the calls before it finish', (_) async {
        final calls = Future.wait([detect(images[0]), detect(images[1])]);
        final disposed = detector.dispose();
        expect(await calls, [alone[0], alone[1]]);
        await disposed;
      }, timeout: timeout);
    });
  }
}
