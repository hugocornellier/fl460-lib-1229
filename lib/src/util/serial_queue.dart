import 'dart:async';

/// Runs asynchronous tasks one at a time, in the order they were added.
///
/// A task that throws completes its own future with the error and does not
/// stop the tasks behind it.
class SerialQueue {
  Future<void> _tail = Future<void>.value();

  /// Adds [task] to the queue and completes with its result.
  Future<T> add<T>(FutureOr<T> Function() task) {
    final Completer<T> done = Completer<T>();
    _tail = _tail.then((_) async {
      try {
        done.complete(await task());
      } catch (error, stack) {
        done.completeError(error, stack);
      }
    });
    return done.future;
  }
}
