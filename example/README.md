# animal_detection example app

The complete app for Android, iOS, macOS, Windows and Linux. Live camera, still image and video file. All three draw body boxes, species labels and the 24 pose keypoints. The video demo smooths the pose over time and plays the result in the app.

```bash
git clone https://github.com/hugocornellier/animal_detection.git
cd animal_detection/example
flutter pub get
dart run animal_detection:download_models
flutter run
```

`download_models` puts the model files in the app. Without it, the app downloads them on first use.

Building for iOS or macOS needs Xcode 26 or later.

Live camera starts on the CompiledModel engine. A button on the screen switches to the Interpreter while the camera runs.

The models are for non-commercial use only, see the
[licence section](https://github.com/hugocornellier/animal_detection#model-sources-and-licences) of the README.

For the smallest working code see [`example.md`](example.md). The package is explained in the [README](../README.md).
