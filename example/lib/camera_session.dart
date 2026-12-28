import 'dart:async';

import 'package:camera/camera.dart';
import 'package:flutter/widgets.dart';

/// Decides when the live camera screen holds the camera.
///
/// The camera is released when the app goes to the background and reopened when
/// the app comes back. Only a real pause counts: a permission dialog, the
/// notification shade or a desktop window that loses focus keeps the camera.
///
/// Opening and closing run strictly one after the other, so a pause during
/// start-up or during a camera switch cannot leave two cameras open.
///
/// This file is the same in the examples of all the detection packages.
class CameraSession {
  /// [open] starts the given camera and [close] releases the one in use.
  /// [close] must also cope with a camera whose [open] failed halfway.
  /// [onError] gets the errors of a release or reopen on pause and resume;
  /// the errors of [use] go to its caller.
  CameraSession({
    required this.open,
    required this.close,
    required this.onError,
  }) {
    _lifecycle = AppLifecycleListener(
      onPause: () => _setPaused(true),
      onResume: () => _setPaused(false),
    );
  }

  final Future<void> Function(CameraDescription camera) open;
  final Future<void> Function() close;
  final void Function(Object error) onError;

  late final AppLifecycleListener _lifecycle;
  CameraDescription? _wanted;
  CameraDescription? _current;
  bool _paused = false;
  bool _disposed = false;
  Future<void> _last = Future<void>.value();

  /// Opens [camera], closing the one in use first. While the app is in the
  /// background this only remembers [camera] for the next resume.
  Future<void> use(CameraDescription camera) {
    _wanted = camera;
    return _sync();
  }

  /// Stops following the app. The screen releases its own controller.
  void dispose() {
    if (_disposed) return;
    _disposed = true;
    _lifecycle.dispose();
  }

  void _setPaused(bool paused) {
    // Resume also follows a permission dialog, which never paused the app.
    if (_paused == paused) return;
    _paused = paused;
    _sync().catchError(onError);
  }

  Future<void> _sync() {
    final Future<void> step = _last.then((_) => _apply());
    _last = step.catchError((_) {});
    return step;
  }

  CameraDescription? get _target => _paused ? null : _wanted;

  Future<void> _apply() async {
    if (_disposed) return;
    if (_current != null && _current != _target) {
      _current = null;
      await close();
    }
    final CameraDescription? target = _target;
    if (_disposed || target == null || _current != null) return;
    // Set before opening: after a failure, the next pause cleans up and the
    // next resume tries again.
    _current = target;
    await open(target);
  }
}
