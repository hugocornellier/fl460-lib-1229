import 'dart:async';

import 'package:camera/camera.dart';
import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';

import 'package:animal_detection_example/camera_session.dart';

const _front = CameraDescription(
  name: 'front',
  lensDirection: CameraLensDirection.front,
  sensorOrientation: 270,
);
const _back = CameraDescription(
  name: 'back',
  lensDirection: CameraLensDirection.back,
  sensorOrientation: 90,
);

void main() {
  late List<String> log;
  late List<Object> errors;
  Future<void> Function()? beforeOpen;

  setUp(() {
    log = [];
    errors = [];
    beforeOpen = null;
  });

  CameraSession newSession() {
    final session = CameraSession(
      open: (camera) async {
        log.add('open ${camera.name}');
        await beforeOpen?.call();
      },
      close: () async => log.add('close'),
      onError: errors.add,
    );
    addTearDown(session.dispose);
    return session;
  }

  Future<void> go(WidgetTester tester, List<AppLifecycleState> states) async {
    for (final state in states) {
      tester.binding.handleAppLifecycleStateChanged(state);
    }
    await tester.pump();
  }

  Future<void> pause(WidgetTester tester) => go(tester, const [
    AppLifecycleState.inactive,
    AppLifecycleState.hidden,
    AppLifecycleState.paused,
  ]);

  Future<void> resume(WidgetTester tester) => go(tester, const [
    AppLifecycleState.hidden,
    AppLifecycleState.inactive,
    AppLifecycleState.resumed,
  ]);

  testWidgets('releases the camera on pause and reopens it on resume', (
    tester,
  ) async {
    await go(tester, const [AppLifecycleState.resumed]);
    await newSession().use(_front);
    expect(log, ['open front']);

    await pause(tester);
    expect(log, ['open front', 'close']);

    await resume(tester);
    expect(log, ['open front', 'close', 'open front']);
    expect(errors, isEmpty);
  });

  testWidgets('keeps the camera while the app is only inactive', (
    tester,
  ) async {
    await go(tester, const [AppLifecycleState.resumed]);
    await newSession().use(_front);

    await go(tester, const [
      AppLifecycleState.inactive,
      AppLifecycleState.resumed,
    ]);
    expect(log, ['open front']);
  });

  testWidgets('closes the old camera before opening the next', (tester) async {
    await go(tester, const [AppLifecycleState.resumed]);
    final session = newSession();
    await session.use(_front);
    await session.use(_back);
    expect(log, ['open front', 'close', 'open back']);
  });

  testWidgets('a pause while opening releases the camera afterwards', (
    tester,
  ) async {
    await go(tester, const [AppLifecycleState.resumed]);
    final opening = Completer<void>();
    beforeOpen = () => opening.future;
    final started = newSession().use(_front);
    await tester.pump();
    expect(log, ['open front']);

    await pause(tester);
    expect(log, ['open front']);

    opening.complete();
    await started;
    await tester.pump();
    expect(log, ['open front', 'close']);
  });

  testWidgets('a camera chosen in the background opens on resume', (
    tester,
  ) async {
    await go(tester, const [AppLifecycleState.resumed]);
    final session = newSession();
    await session.use(_front);
    await pause(tester);
    await session.use(_back);
    expect(log, ['open front', 'close']);

    await resume(tester);
    expect(log, ['open front', 'close', 'open back']);
  });

  testWidgets('tries again on resume after a failed start', (tester) async {
    await go(tester, const [AppLifecycleState.resumed]);
    beforeOpen = () async => throw StateError('no permission');
    await expectLater(newSession().use(_front), throwsStateError);

    beforeOpen = null;
    await pause(tester);
    await resume(tester);
    expect(log, ['open front', 'close', 'open front']);
    expect(errors, isEmpty);
  });

  testWidgets('reports a failed reopen', (tester) async {
    await go(tester, const [AppLifecycleState.resumed]);
    await newSession().use(_front);
    await pause(tester);
    beforeOpen = () async => throw StateError('camera in use');
    await resume(tester);
    expect(errors, [isStateError]);
  });

  testWidgets('opens nothing after dispose', (tester) async {
    await go(tester, const [AppLifecycleState.resumed]);
    final session = newSession();
    await session.use(_front);
    await pause(tester);
    session.dispose();
    await resume(tester);
    await session.use(_back);
    expect(log, ['open front', 'close']);
  });
}
