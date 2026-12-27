import 'dart:async';

import 'package:animal_detection/src/util/serial_queue.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('tasks run in the order they were added', () async {
    final queue = SerialQueue();
    final order = <int>[];
    final results = await Future.wait([
      for (var i = 0; i < 5; i++)
        queue.add(() async {
          // The first tasks take the longest.
          await Future<void>.delayed(Duration(milliseconds: 5 * (5 - i)));
          order.add(i);
          return i * 10;
        }),
    ]);
    expect(order, [0, 1, 2, 3, 4]);
    expect(results, [0, 10, 20, 30, 40]);
  });

  test('a task waits until the one before it has finished', () async {
    final queue = SerialQueue();
    final gate = Completer<void>();
    var firstDone = false;
    var secondStarted = false;
    final first = queue.add(() async {
      await gate.future;
      firstDone = true;
    });
    final second = queue.add(() {
      secondStarted = true;
      return firstDone;
    });

    await pumpEventQueue();
    expect(secondStarted, isFalse);

    gate.complete();
    await first;
    expect(await second, isTrue);
  });

  test('an error reaches its caller and does not block the queue', () async {
    final queue = SerialQueue();
    final thrownLater = queue.add<int>(() async {
      await Future<void>.delayed(Duration.zero);
      throw StateError('later');
    });
    final thrownAtOnce = queue.add<int>(() => throw StateError('at once'));
    final after = queue.add(() => 3);

    await Future.wait([
      expectLater(thrownLater, throwsStateError),
      expectLater(thrownAtOnce, throwsStateError),
      expectLater(after, completion(3)),
    ]);
  });
}
