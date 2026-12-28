# animal_detection example

This small app finds every animal in one picture and lists the results.

```bash
flutter pub add animal_detection
# Put a picture in assets/photo.jpg, list it under `flutter: assets:` in
# pubspec.yaml, copy the code below to lib/main.dart, then:
dart run animal_detection:download_models
```

```dart
import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:animal_detection/animal_detection.dart';

Future<String> describePhoto() async {
  final detector = await AnimalDetector.create();
  try {
    final photo = await rootBundle.load('assets/photo.jpg');
    final animals = await detector.detect(Uint8List.sublistView(photo));
    if (animals.isEmpty) return 'No animal found';
    return [
      for (final animal in animals)
        '${animal.species}, ${animal.pose?.landmarks.length ?? 0} body keypoints',
    ].join('\n');
  } finally {
    await detector.dispose();
  }
}

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  final result = describePhoto();
  runApp(
    MaterialApp(
      home: Scaffold(
        body: Center(
          child: FutureBuilder<String>(
            future: result,
            builder: (context, snapshot) =>
                Text('${snapshot.data ?? snapshot.error ?? 'Working...'}'),
          ),
        ),
      ),
    ),
  );
}
```

The models are for non-commercial use only, see the
[licence section](https://github.com/hugocornellier/animal_detection#model-sources-and-licences) of the README.

The [complete example app](https://github.com/hugocornellier/animal_detection/tree/main/example) has live camera, still image
and video file. The [README](https://github.com/hugocornellier/animal_detection#live-camera-detection) explains live camera.
