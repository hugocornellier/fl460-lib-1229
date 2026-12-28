// Reads pubspec.yaml, so it runs on the VM only.
@TestOn('vm')
library;

import 'dart:io';

import 'package:animal_detection/animal_detection.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('modelVersion holds the version in pubspec.yaml', () {
    final version = RegExp(
      r'^version:\s*(\S+)',
      multiLine: true,
    ).firstMatch(File('pubspec.yaml').readAsStringSync())!.group(1);
    expect(
      AnimalDetector.modelVersion,
      startsWith('animal_detection:$version:'),
    );
    expect(AnimalDetector.modelVersion, AnimalDetector.modelVersionFor());
  });

  test('modelVersionFor changes with the configuration', () {
    final keys = {
      for (final poseModel in AnimalPoseModel.values)
        for (final enablePose in [true, false])
          AnimalDetector.modelVersionFor(
            poseModel: poseModel,
            enablePose: enablePose,
          ),
    };
    expect(keys, hasLength(AnimalPoseModel.values.length * 2));
  });
}
