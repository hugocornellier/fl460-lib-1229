import 'dart:typed_data';

import 'package:flutter/foundation.dart' show debugPrint;
import 'package:flutter_litert/native.dart';

/// Builds a [CompiledModel] and checks its output before it is trusted.
///
/// A GPU can report success and still return wrong numbers, so the model's
/// output is compared with a plain CPU [Interpreter] once at load. A GPU model
/// that disagrees is closed and rebuilt on the CPU. If the CPU model disagrees
/// too, this throws and the caller uses the [Interpreter] instead.
///
/// A model that cannot be checked (several inputs, or an operator the plain
/// interpreter does not know) is kept as it is and reported through [debugPrint].
///
/// [label] names the model in log lines.
({CompiledModel model, bool onCpu}) createVerifiedCompiledModel(
  Uint8List bytes, {
  required String label,
  Set<Accelerator> accelerators = const {Accelerator.gpu, Accelerator.cpu},
  Precision precision = Precision.fp32,
  TensorBufferMode tensorBufferMode = TensorBufferMode.managed,
  bool forceCpu = false,
  void Function(Object error)? onGpuFallback,
}) {
  var onCpu = forceCpu || accelerators.every((a) => a == Accelerator.cpu);

  void fellBack(Object error) {
    onCpu = true;
    debugPrint('[$label] GPU not used, running on CPU: $error');
    onGpuFallback?.call(error);
  }

  CompiledModel buildOnCpu() => compiledModelFromBufferAuto(
    bytes,
    precision: precision,
    tensorBufferMode: tensorBufferMode,
    forceCpu: true,
  );

  CompiledModel? model = onCpu
      ? buildOnCpu()
      : compiledModelFromBufferAuto(
          bytes,
          accelerators: accelerators,
          precision: precision,
          tensorBufferMode: tensorBufferMode,
          onGpuFallback: fellBack,
        );

  // True when the model may be used: it agrees, or it could not be checked.
  // A length mismatch also sets skippedReason, but with an infinite deviation.
  bool usable(BackendVerification check) {
    if (check.agrees) return true;
    if (check.skipped && check.relativeDeviation.isNaN) {
      debugPrint('[$label] output not checked: ${check.skippedReason}');
      return true;
    }
    return false;
  }

  try {
    var check = verifyCompiledModel(bytes, model);
    if (!usable(check) && !onCpu) {
      model.close();
      model = null;
      fellBack(StateError('wrong GPU output: $check'));
      model = buildOnCpu();
      check = verifyCompiledModel(bytes, model);
    }
    if (!usable(check)) {
      throw StateError('[$label] CompiledModel output is wrong: $check');
    }
    return (model: model, onCpu: onCpu);
  } catch (_) {
    model?.close();
    rethrow;
  }
}
