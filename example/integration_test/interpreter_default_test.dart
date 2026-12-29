// The default Interpreter settings must give the results of the plain CPU path.
//
// Auto mode uses Metal on iOS, and the RTMPose body pose model gives wrong
// output there: before 5.1.0 every keypoint was tens of pixels off, while the
// boxes and the species were right. So this compares the keypoints as well.
import 'package:animal_detection/animal_detection.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';

const _images = [
  'integration_test/test_images/cat.jpg',
  'integration_test/test_images/horse.jpg',
];

Future<List<List<Animal>>> _detect(PerformanceConfig config) async {
  final detector = await AnimalDetector.create(performanceConfig: config);
  try {
    return [
      for (final image in _images)
        await detector.detect(
          (await rootBundle.load(image)).buffer.asUint8List(),
        ),
    ];
  } finally {
    await detector.dispose();
  }
}

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  testWidgets('auto and GPU settings agree with the plain CPU path', (
    tester,
  ) async {
    final plain = await _detect(PerformanceConfig.disabled);
    for (final config in const [PerformanceConfig(), PerformanceConfig.gpu()]) {
      final actual = await _detect(config);
      for (var i = 0; i < _images.length; i++) {
        final label = '${config.mode.name} ${_images[i].split('/').last}';
        expect(plain[i], isNotEmpty, reason: label);
        expect(actual[i].length, plain[i].length, reason: label);
        var worst = 0.0;
        for (var j = 0; j < plain[i].length; j++) {
          final a = plain[i][j];
          final b = actual[i][j];
          expect(b.species, a.species, reason: label);
          expect(b.boundingBox.left, closeTo(a.boundingBox.left, 1));
          expect(b.boundingBox.top, closeTo(a.boundingBox.top, 1));
          expect(b.boundingBox.right, closeTo(a.boundingBox.right, 1));
          expect(b.boundingBox.bottom, closeTo(a.boundingBox.bottom, 1));
          final points = a.pose!.landmarks;
          expect(b.pose!.landmarks.length, points.length, reason: label);
          for (var k = 0; k < points.length; k++) {
            final dx = (b.pose!.landmarks[k].x - points[k].x).abs();
            final dy = (b.pose!.landmarks[k].y - points[k].y).abs();
            if (dx > worst) worst = dx.toDouble();
            if (dy > worst) worst = dy.toDouble();
          }
        }
        debugPrint('$label: keypoints at most $worst px from plain CPU');
        expect(worst, lessThan(1), reason: '$label keypoints');
      }
    }
  });
}
