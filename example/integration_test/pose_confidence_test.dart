// The body pose confidence must be a usable score from 0 to 1.
//
// Before 5.1.0 every RTMPose point had a confidence of about 0.00001, so a
// filter such as `confidence >= 0.3` removed all of them.
import 'package:animal_detection/animal_detection.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';

const _images = [
  'integration_test/test_images/cat.jpg',
  'integration_test/test_images/horse.jpg',
];

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  for (final useCompiledModel in const [false, true]) {
    testWidgets('pose confidence is a score, compiled=$useCompiledModel', (
      tester,
    ) async {
      final detector = await AnimalDetector.create(
        useCompiledModel: useCompiledModel,
      );
      try {
        for (final image in _images) {
          final bytes = (await rootBundle.load(image)).buffer.asUint8List();
          final found = await detector.detect(bytes);
          expect(found, isNotEmpty, reason: image);
          final scores = [
            for (final p in found.first.pose!.landmarks) p.confidence,
          ]..sort();
          debugPrint(
            'POSE CONF compiled=$useCompiledModel $image '
            '${scores.map((s) => s.toStringAsFixed(3)).join(' ')}',
          );
          expect(scores.first, greaterThanOrEqualTo(0), reason: image);
          expect(scores.last, lessThanOrEqualTo(1), reason: image);
          // The animal is in full view: most points are clear.
          expect(scores[scores.length ~/ 2], greaterThan(0.3), reason: image);
          expect(scores.last, greaterThan(0.6), reason: image);
        }
      } finally {
        await detector.dispose();
      }
    });
  }
}
