<h1 align="center">animal_detection</h1>

<p align="center">
<a href="https://flutter.dev"><img src="https://img.shields.io/badge/Platform-Flutter-02569B?logo=flutter" alt="Platform"></a>
<a href="https://dart.dev"><img src="https://img.shields.io/badge/language-Dart-blue" alt="Language: Dart"></a>
<br>
<a href="https://pub.dev/packages/animal_detection"><img src="https://img.shields.io/pub/v/animal_detection?label=pub.dev&labelColor=333940&logo=dart" alt="Pub Version"></a>
<a href="https://pub.dev/packages/animal_detection/score"><img src="https://img.shields.io/pub/points/animal_detection?color=2E8B57&label=pub%20points" alt="pub points"></a>
<a href="https://github.com/hugocornellier/animal_detection/actions/workflows/build.yml"><img src="https://github.com/hugocornellier/animal_detection/actions/workflows/build.yml/badge.svg" alt="CI"></a>
<a href="https://github.com/hugocornellier/animal_detection/actions/workflows/integration.yml"><img src="https://github.com/hugocornellier/animal_detection/actions/workflows/integration.yml/badge.svg" alt="Tests"></a>
<a href="https://github.com/hugocornellier/animal_detection/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-007A88.svg?logo=apache" alt="License"></a>
</p>

<p align="center">
  <img src="assets/screenshots/demo_cow.png" alt="Cow demo" width="49%">
  <img src="assets/screenshots/demo_sheep.png" alt="Sheep demo" width="49%">
</p>

On-device animal detection, species classification, and body pose estimation using LiteRT (formerly TensorFlow Lite).
Detects animals, classifies species/breed, and extracts 24 SuperAnimal body keypoints using a multi-stage pipeline (SSD detection, MobileNetV3 classification, RTMPose/HRNet pose estimation).
Completely local: no remote API, just pure on-device detection. The model
files are bundled with your app or downloaded once and cached; see
[Getting the models](#getting-the-models).

> **Non-commercial use only.** The body detection and pose models of this package are the SuperAnimal models, licensed for academic, non-commercial use only. The Dart code is Apache 2.0, but every configuration runs at least the body detector, so this package cannot be used in a commercial product with these models. See [Model sources and licences](#model-sources-and-licences).

## Features

- Animal body detection with bounding box
- Species and breed classification (dog, cat, fox, bear, etc.)
- 24-point SuperAnimal body pose estimation (spine, neck, tail, limbs)
- Two pose model variants: RTMPose-S (fast) and HRNet-w32 (accurate)
- You choose how the models get to the device: bundled at build time, downloaded at runtime, or both (see [Getting the models](#getting-the-models))
- Truly cross-platform: compatible with Android, iOS, macOS, Windows, and Linux
- Runs on the CPU or the GPU, with two LiteRT engines to choose from (see [Performance](#performance))

## Platforms

| Platform | Needs | Engines | Live camera |
|----------|-------|---------|-------------|
| Android | API 24 | Interpreter, CompiledModel | `camera` |
| iOS | iOS 15.0 | Interpreter, CompiledModel | `camera` |
| macOS | macOS 14 | Interpreter, CompiledModel | `camera` + `camera_desktop` |
| Windows | Windows 10, x64 | Interpreter, CompiledModel | `camera` + `camera_desktop` |
| Linux | x64 | Interpreter, CompiledModel | `camera` + `camera_desktop` |
| Web | Not supported: the detector needs OpenCV through FFI | | |

[Performance](#performance) explains the two engines.

### Requirements

- Dart 3.10+ and Flutter 3.47.5+ (`dartcv4 2.3.3` needs `meta 1.19.0`, which
  older `flutter_test` pins rule out).
- Android `minSdk` 24 and iOS 15.0 or newer, which `flutter_litert` 4.x needs.
  Both are Flutter's defaults for new apps.
- iOS builds on Xcode 27 need an iOS 15 deployment target. Set the Runner
  target (and `platform :ios` in `ios/Podfile`) to 15.0, add the block below to
  your app's `pubspec.yaml`, then run `flutter clean`:

  ```yaml
  hooks:
    user_defines:
      dartcv4:
        ios:
          deployment_target: '15.0'
  ```

  This has to live in the app: Dart only reads hook user-defines from the root
  package, so `animal_detection` cannot set it for you.

## Quick Start

```bash
flutter pub add animal_detection

# Once your code uses the detector:
dart run animal_detection:download_models
```

```dart
import 'dart:io';

import 'package:animal_detection/animal_detection.dart';

Future<void> detectAnimals(String imagePath) async {
  final detector = await AnimalDetector.create();

  final imageBytes = await File(imagePath).readAsBytes();
  final animals = await detector.detect(imageBytes);

  for (final animal in animals) {
    print('${animal.species} (${animal.breed}) at ${animal.boundingBox}');
    print('Body keypoints: ${animal.pose?.landmarks.length ?? 0}');
  }

  await detector.dispose();
}
```

The package ships no model files. The `download_models` command reads your code
and adds the models it uses to your app, so run it from your app's root folder,
after the code above is in place, and again when you change the mode or the model.
[Getting the models](#getting-the-models) has the other ways, such as a download
while the app runs.

Keep one detector and use it for many images; creating one loads the models.

## Getting the models

The package ships no model files. By default your app bundles the models it
uses at build time, and `initialize()` reads them from the app's assets with no
network at runtime. Runtime downloads are opt-in.

| File | Size | Needed for | Weights licence |
|------|------|------------|-----------------|
| `superanimal_ssdlite_float16.tflite` | 4.5 MB | body detector, every call | academic non-commercial (SuperAnimal) |
| `species_classifier_float16.tflite` | 6.3 MB | species classifier, every call | BSD-3-Clause via torchvision (ImageNet caveat) |
| `superanimal_rtmpose_s_float16.tflite` | 12.2 MB | `AnimalPoseModel.rtmpose` (the default) | academic non-commercial (SuperAnimal) |
| `superanimal_hrnet_w32_float16.tflite` | 57.3 MB | `AnimalPoseModel.hrnet` | academic non-commercial (SuperAnimal) |

`initialize()` loads only what the detector's configuration needs: the body
detector and the classifier, plus the pose model you pick when `enablePose` is
true. `AnimalDetector.modelFilesFor(poseModel: ..., enablePose: ...)` returns
that list, and `dart run animal_detection:download_models --list` prints the
table with SHA-256 sums. See [Model sources and licences](#model-sources-and-licences) before shipping the
SuperAnimal weights. The species mapping (`species_mapping.json`) is small data
and stays inside the package.

The files come from the
[`models-v1` release](https://github.com/hugocornellier/animal_detection/releases/tag/models-v1),
with the classifier also on
[Hugging Face](https://huggingface.co/hugocornellier/animal_detection-models)
as a backup host. Every file is checked against its SHA-256, whichever host
served it.

**A. Bundled, chosen for you (the default)**

From your app's root folder:

```bash
dart run animal_detection:download_models
```

The command scans your `lib/` for the animal_detection API you use
(`AnimalDetector`, `AnimalPoseModel.hrnet`, `enablePose: false`, ...), prints
what it found and why, downloads only those files into
`assets/animal_detection/models/` and adds that folder to your `pubspec.yaml`
assets (`--no-pubspec` to skip). When a choice is not a constant (for example
`poseModel: userChoice`), it bundles every model that choice could need. Then:

```dart
final detector = AnimalDetector();
await detector.initialize(); // = models: AnimalModels.bundled()
```

Run the command again whenever you change which models your code uses.

**B. Bundled, chosen by you**

```bash
dart run animal_detection:download_models --models superanimal_ssdlite_float16.tflite,species_classifier_float16.tflite,superanimal_rtmpose_s_float16.tflite
# or every file:
dart run animal_detection:download_models --all
```

The runtime code is the same as A. Asking for a model that was not bundled
throws an `AnimalModelException` with reason `notBundled`, whose message gives
the exact command and `pubspec.yaml` line that add it.

**C. Downloaded at runtime**

No build step. The files are downloaded on first use (or when you call
`download`), checked and cached in the app's data folder
(see [Where downloads are stored](doc/models.md#where-downloads-are-stored)):

```dart
final models = AnimalModels.download();
final files = AnimalDetector.modelFilesFor(poseModel: AnimalPoseModel.hrnet);
if ((await models.missing(files)).isNotEmpty) {
  await models.download(files, onProgress: (p) {
    print('${p.file}: ${(p.fraction * 100).round()}%'); // reaches 1.0
  });
}
final detector = AnimalDetector(poseModel: AnimalPoseModel.hrnet);
await detector.initialize(models: models);
// models.isAvailable(file), models.remove(file), models.clearCache()
```

Every option of `AnimalModels.download()` (your own hosts, retries, timeout, cache
folder, your own HTTP client) is in
[Runtime download options](doc/models.md#runtime-download-options).

**D. Some bundled, some downloaded, the rest excluded**

Bundle the detector, classifier and RTMPose (the `--models` line of B, or A
with only RTMPose in your code), download HRNet only if the user asks for it,
and never fetch anything else:

```dart
final models = AnimalModels.bundledThenDownload(
  allowedModels: {'superanimal_hrnet_w32_float16.tflite'},
);
final detector = AnimalDetector(poseModel: AnimalPoseModel.hrnet);
await detector.initialize(models: models);
```

Bundled files are read from the assets; files in `allowedModels` are
downloaded as in C. Anything else fails at once with reason `notAllowed`,
without touching the network.

**Your own source**

```dart
final models = AnimalModels.custom((file) => myStorage.read(file));
final detector = AnimalDetector();
await detector.initialize(models: models);
```

The function gets a file name from the table above and returns its bytes
(your own server with authentication, an expansion file, ...). The bytes
are used as returned: there is no SHA-256 check and no cache, `missing()`
is always empty and `download()` downloads nothing.

### More on model loading

[doc/models.md](doc/models.md) has the details:

- <a id="the-download_models-command"></a>[The `download_models` command](doc/models.md#the-download_models-command): flags, how `--auto` reads your code, exit codes
- <a id="runtime-download-options"></a>[Runtime download options](doc/models.md#runtime-download-options): your own <a id="hosts"></a>[hosts](doc/models.md#hosts), <a id="retries"></a>[retries](doc/models.md#retries), timeout, cache folder and <a id="fetcher"></a>[HTTP client](doc/models.md#fetcher)
- <a id="checking-downloading-and-removing-files"></a><a id="model-cache-management"></a>[Checking, downloading and removing files](doc/models.md#checking-downloading-and-removing-files): what is missing, progress, clearing the cache
- <a id="where-downloads-are-stored"></a>[Where downloads are stored](doc/models.md#where-downloads-are-stored): the folder on each platform
- [Errors](doc/models.md#errors): every reason a model can fail to load, and what to do
- <a id="platform-notes-for-runtime-downloads"></a>[Platform notes for runtime downloads](doc/models.md#platform-notes-for-runtime-downloads): the network permission on Android and macOS
- <a id="no-extra-dependencies"></a>[No extra dependencies](doc/models.md#no-extra-dependencies): what model loading adds to your app
- <a id="using-several-detection-packages-together"></a>[Using several detection packages together](doc/models.md#using-several-detection-packages-together): shared files are stored once

## Live Camera Detection

Pass each frame of the [`camera`](https://pub.dev/packages/camera) package to
`detectFromCameraImage`. Color conversion, rotation, downscaling and inference run
off the UI thread.

### Camera packages

```yaml
dependencies:
  camera: 0.12.1          # 0.12.2 shows the iOS front camera upside down in landscape
  camera_desktop: ^3.1.0  # camera streaming on macOS, Windows and Linux
```

Without [`camera_desktop`](https://pub.dev/packages/camera_desktop), `startImageStream` throws an `UnimplementedError` on desktop.

### Camera permissions

- **iOS**, in `ios/Runner/Info.plist`, and **macOS**, in `macos/Runner/Info.plist`:

  ```xml
  <key>NSCameraUsageDescription</key>
  <string>Say here why your app uses the camera.</string>
  ```

- **macOS**, in both `macos/Runner/DebugProfile.entitlements` and `macos/Runner/Release.entitlements`:

  ```xml
  <key>com.apple.security.device.camera</key>
  <true/>
  ```

- **Android**: the `camera` plugin adds this permission to your app by itself. Add it to `android/app/src/main/AndroidManifest.xml` if you want it to be visible there:

  ```xml
  <uses-permission android:name="android.permission.CAMERA" />
  ```

`CameraController.initialize()` asks the user for the permission.

### Production pipeline

A complete screen. It drops the frames it cannot keep up with, turns each frame
upright, and draws the results on the preview:

```dart
import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:animal_detection/animal_detection.dart';

class LiveCameraScreen extends StatefulWidget {
  const LiveCameraScreen({super.key});

  @override
  State<LiveCameraScreen> createState() => _LiveCameraScreenState();
}

class _LiveCameraScreenState extends State<LiveCameraScreen> {
  final _throttle = FrameThrottle(); // runs one frame at a time, drops the rest
  AnimalDetector? _detector;
  CameraController? _controller;
  List<Animal> _animals = const [];
  Size _imageSize = Size.zero;

  @override
  void initState() {
    super.initState();
    _start();
  }

  Future<void> _start() async {
    final detector = await AnimalDetector.create();
    final cameras = await availableCameras();
    final controller = CameraController(
      cameras.first,
      ResolutionPreset.medium,
      enableAudio: false,
      // Prevents JPEG frames on Android. Ignored on desktop.
      imageFormatGroup: ImageFormatGroup.yuv420,
    );
    await controller.initialize();
    if (!mounted) {
      await controller.dispose();
      await detector.dispose();
      return;
    }
    setState(() {
      _detector = detector;
      _controller = controller;
    });
    await controller.startImageStream(_onFrame);
  }

  void _onFrame(CameraImage image) {
    final detector = _detector;
    final controller = _controller;
    if (detector == null || controller == null) return;
    _throttle.run(() async {
      try {
        final camera = controller.description;
        // Null on desktop, where frames are already upright.
        final rotation = rotationForFrame(
          width: image.width,
          height: image.height,
          sensorOrientation: camera.sensorOrientation,
          isFrontCamera: camera.lensDirection == CameraLensDirection.front,
          deviceOrientation: controller.value.deviceOrientation,
        );
        final animals = await detector.detectFromCameraImage(
          image,
          rotation: rotation,
          maxDim: 640,
        );
        // The results are in the coordinates of this size, not of the raw image.
        final imageSize = detectionSize(
          width: image.width,
          height: image.height,
          rotation: rotation,
          maxDim: 640,
        );
        if (!mounted) return;
        setState(() {
          _animals = animals;
          _imageSize = imageSize;
        });
      } catch (error) {
        debugPrint('Frame failed: $error');
      }
    });
  }

  @override
  void dispose() {
    _controller?.dispose();
    _detector?.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final controller = _controller;
    if (controller == null) {
      return const Center(child: CircularProgressIndicator());
    }
    // Only the front camera of Android needs a mirrored overlay.
    final mirror =
        Theme.of(context).platform == TargetPlatform.android &&
        controller.description.lensDirection == CameraLensDirection.front;
    return Center(
      child: CameraPreview(
        controller,
        child: CustomPaint(painter: BoxPainter(_animals, _imageSize, mirror)),
      ),
    );
  }
}

class BoxPainter extends CustomPainter {
  BoxPainter(this.animals, this.imageSize, this.mirror);

  final List<Animal> animals;
  final Size imageSize;
  final bool mirror;

  @override
  void paint(Canvas canvas, Size size) {
    if (imageSize.isEmpty) return;
    final transform = CoverFitTransform.cover(
      sourceWidth: imageSize.width,
      sourceHeight: imageSize.height,
      viewWidth: size.width,
      viewHeight: size.height,
      mirror: mirror,
    );
    final paint = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2
      ..color = Colors.greenAccent;
    for (final animal in animals) {
      final box = animal.boundingBox;
      canvas.drawRect(
        Rect.fromPoints(
          transform.map(box.left, box.top),
          transform.map(box.right, box.bottom),
        ),
        paint,
      );
    }
  }

  @override
  bool shouldRepaint(BoxPainter old) =>
      old.animals != animals ||
      old.imageSize != imageSize ||
      old.mirror != mirror;
}
```

- `maxDim: 640` shrinks the frame before inference. The model input is smaller than a full camera frame, so little is lost.
- Without `FrameThrottle`, frames queue up and the overlay falls further and further behind the picture.
- `FpsCounter` measures the frame rate, if you want to show it.
- The byte order of desktop frames (BGRA or RGBA) is read from `CameraImage.format.raw`. Pass `isBgra` only to override it.
- `prepareCameraFrame(...)` followed by `detectFromCameraFrame(...)` does the same work in two steps, for when you need the packed frame yourself.

### The example app is the reference implementation

The [example app](https://github.com/hugocornellier/animal_detection/tree/main/example) ships a complete, working live-camera screen
and is the best place to see these pieces used together in real code:

- frame throttling and FPS reporting
- orientation handling across all four device orientations
- front/back camera switching with correct mirroring
- cover-fit overlay mapping via `CoverFitTransform`
- running inference off the UI thread in a detection isolate

`face_detection_tflite`, `pose_detection`, `hand_detection`, `object_detection`,
`animal_detection`, `cat_detection` and `dog_detection` all follow the same
structure, so the pattern transfers directly between them. See the
[Live camera](https://pub.dev/packages/flutter_litert#live-camera) section of
`flutter_litert` for the underlying helpers.

## API

### Detection methods

Pick the method that matches the image you have. Each returns `Future<List<Animal>>`:

| Image you have | Method |
|----------------|--------|
| Encoded bytes (JPEG, PNG, ...) | `detect(bytes)` |
| A file | `detectFromFilepath(path)` |
| An OpenCV `Mat` | `detectFromMat(mat)` |
| Raw pixels | `detectFromMatBytes(bytes, width: w, height: h)` |
| A `CameraImage` from the camera plugin | `detectFromCameraImage(image)`, see [Live Camera Detection](#live-camera-detection) |
| A `CameraFrame` that you prepared yourself | `detectFromCameraFrame(frame)` |

Raw pixels are 3-channel BGR, 8 bits per channel, without padding between rows. Pass `matType: 0` for 1-channel gray pixels or `matType: 24` for 4-channel BGRA.

You can call these methods without waiting for the one before: the detector handles one image at a time, in order. `dispose()` lets the calls that are already running finish first.

`isInitialized` (the same as `isReady`) tells whether the detector can be used. Calling `initialize()` on a detector that is ready starts it again with the new options. `AnimalDetector.modelVersion` holds the version of this package, and `AnimalDetector.modelVersionFor(...)` also names the models of a configuration. Save one of them next to stored results to see later that they come from an older version.

### Configuration Options

The `AnimalDetector` constructor accepts several configuration options:

```dart
final detector = AnimalDetector(
  poseModel: AnimalPoseModel.rtmpose,       // Pose model variant
  enablePose: true,                          // Enable body pose estimation
  cropMargin: 0.20,                          // Margin around detected body for pose crop
  detThreshold: 0.5,                         // SSD detection score threshold
  performanceConfig: const PerformanceConfig(), // Auto acceleration (default)
);
```

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `poseModel` | `AnimalPoseModel` | `rtmpose` | Pose model variant |
| `enablePose` | `bool` | `true` | Whether to run pose estimation |
| `cropMargin` | `double` | `0.20` | Margin around detected body crop (0.0-1.0) |
| `detThreshold` | `double` | `0.5` | SSD detection score threshold (0.0-1.0) |
| `performanceConfig` | `PerformanceConfig` | `auto` | Interpreter configuration of the detector and the classifier |
| `posePerformanceConfig` | `PerformanceConfig?` | `performanceConfig`; XNNPACK for RTMPose on Apple devices | Interpreter configuration of the pose model |

`AnimalDetector.create()` takes all of these. It takes these options as well, and so does `initialize()`:

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `models` | `AnimalModels` | `bundled()` | Where the model files come from (see [Getting the models](#getting-the-models)) |
| `useCompiledModel` | `bool` | `false` | The engine: CompiledModel or Interpreter (see [Performance](#performance)) |
| `accelerators` | `Set<Accelerator>` | `{gpu, cpu}` | The hardware CompiledModel may use |
| `precision` | `Precision` | `fp32` | GPU precision of CompiledModel |

### Pose Model Variants

| Model | Size | Decoder |
|-------|------|---------|
| **RTMPose-S** (`AnimalPoseModel.rtmpose`, the default) | 12.2 MB | SimCC-based |
| **HRNet-w32** (`AnimalPoseModel.hrnet`) | 57.3 MB | Heatmap-based, the more accurate of the two |

Because of its size, bundle HRNet only when you use it (A or B), or download it
when the user picks it (C and D in [Getting the models](#getting-the-models)).

### Detection Result

Each detected animal is returned as an `Animal` object:

| Field | Type | Description |
|-------|------|-------------|
| `boundingBox` | `BoundingBox` | Body bounding box in absolute pixel coordinates |
| `score` | `double` | SSD detector confidence (0.0-1.0) |
| `species` | `String?` | Predicted species (e.g. `"dog"`, `"cat"`) |
| `breed` | `String?` | Predicted breed (e.g. `"golden_retriever"`, `"tabby"`) |
| `speciesConfidence` | `double?` | Species classifier confidence (0.0-1.0) |
| `pose` | `AnimalPose?` | Body pose keypoints (null if pose estimation disabled) |
| `imageWidth` | `int` | Width of the source image in pixels |
| `imageHeight` | `int` | Height of the source image in pixels |

### Bounding Boxes

The `boundingBox` property returns a `BoundingBox` object representing the animal body bounding box in absolute pixel coordinates.

```dart
final BoundingBox boundingBox = animal.boundingBox;

// Access edges
final double left = boundingBox.left;
final double top = boundingBox.top;
final double right = boundingBox.right;
final double bottom = boundingBox.bottom;

// Calculate dimensions
final double width = boundingBox.right - boundingBox.left;
final double height = boundingBox.bottom - boundingBox.top;

print('Box: ($left, $top) to ($right, $bottom)');
print('Size: $width x $height');
```

### Body Pose Keypoints (24-Point)

The `pose` property returns an `AnimalPose` object with up to 24 SuperAnimal body keypoints.

#### Keypoint Groups

| Group | Count | Points |
|-------|-------|--------|
| Neck/Throat | 4 | Neck base, neck end, throat base, throat end |
| Spine | 3 | Back base (withers), back middle, back end |
| Tail | 2 | Tail base, tail tip |
| Front legs | 6 | Left/right thigh, knee, paw |
| Back legs | 6 | Left/right thigh, knee, paw |
| Body | 3 | Belly bottom, body middle left/right |

#### Accessing Keypoints

```dart
final Animal animal = animals.first;

if (animal.pose != null) {
  // Iterate through all keypoints
  for (final kp in animal.pose!.landmarks) {
    print('${kp.type.name}: (${kp.x}, ${kp.y}) confidence=${kp.confidence}');
  }

  // Access a specific keypoint
  final tail = animal.pose!.getLandmark(AnimalPoseLandmarkType.tailEnd);
  if (tail != null) {
    print('Tail tip at (${tail.x}, ${tail.y})');
  }
}
```

Every point has a `confidence` from 0 to 1. A point that is hidden or outside the
photo still gets a position, with a low confidence, so skip the points under about
0.3 to 0.5 when you draw them.

#### Drawing the Skeleton

Use the `animalPoseConnections` constant to draw skeleton lines between connected keypoints:

```dart
for (final connection in animalPoseConnections) {
  final from = animal.pose!.getLandmark(connection[0]);
  final to = animal.pose!.getLandmark(connection[1]);
  if (from != null && to != null) {
    canvas.drawLine(Offset(from.x, from.y), Offset(to.x, to.y), paint);
  }
}
```

### Supported Species

The classifier recognizes the following species and breeds (mapped from ImageNet classes):

| Species | Breed Count | Examples |
|---------|-------------|----------|
| Dog | 151 | Chihuahua, Labrador, German Shepherd, Golden Retriever, Pug, Dalmatian |
| Cat | 5 | Tabby, Tiger Cat, Persian, Siamese, Egyptian |
| Fox | 4 | Red Fox, Kit Fox, Arctic Fox, Grey Fox |
| Bear | 4 | Brown Bear, American Black Bear, Polar Bear, Sloth Bear |
| Rabbit | 3 | Wood Rabbit, Hare, Angora |
| Cow | 3 | Ox, Water Buffalo, Bison |
| Sheep | 3 | Ram, Bighorn, Ibex |
| Deer | 3 | Hartebeest, Impala, Gazelle |
| Horse | 1 | Sorrel |
| Zebra | 1 | Zebra |

Animals detected but not matching a known species are labeled `"unknown_animal"`.

### Model Details

| Model | Size | Input | Purpose |
|-------|------|-------|---------|
| SSD body detector | 4.5 MB | 320x320 | Animal body detection and bounding box |
| Species classifier | 6.3 MB | 224x224 | Species and breed classification |
| RTMPose-S | 12.2 MB | 256x256 | 24-point body pose estimation (default) |
| HRNet-w32 | 57.3 MB | 256x256 | 24-point body pose estimation (accurate) |

### OpenCV Mat Input

If you already have an OpenCV `Mat`, pass it to `detectFromMat`:

```dart
import 'dart:typed_data';

import 'package:animal_detection/animal_detection.dart';

Future<List<Animal>> detectDecoded(
  AnimalDetector detector,
  Uint8List imageBytes,
) async {
  final mat = imdecode(imageBytes, IMREAD_COLOR);
  try {
    return await detector.detectFromMat(mat);
  } finally {
    mat.dispose();
  }
}
```

For camera frames use `detectFromCameraImage`, see [Live Camera Detection](#live-camera-detection).

### Background Isolates

`AnimalDetector` already runs inference in its own isolate. To build the
pipeline yourself in a background isolate, load the bytes on the main isolate
(for example with `AnimalModels.bundled().load(file)` or
`AnimalModels.download().load(file)`) and use `initializeFromBuffers`:

```dart
await detector.initializeFromBuffers(
  bodyDetectorBytes: bodyModelBytes,
  classifierBytes: classifierModelBytes,
  speciesMappingJson: speciesMappingJsonString,
  poseModelBytes: poseModelBytes,   // optional
);
```

## Performance

### Hardware Acceleration

<a id="litert-next-compiledmodel"></a>

On Android, iOS, macOS, Windows and Linux, `AnimalDetector` runs on one of two LiteRT engines. You choose when you create the detector:

- **Interpreter** (the default). Runs on the CPU through XNNPACK, and on the GPU through Metal on Apple devices. Set it up with `performanceConfig`.
- **CompiledModel** (`useCompiledModel: true`). LiteRT's newer engine. Runs on the GPU where it can and on the CPU otherwise, on every native platform. Set it up with `accelerators` and `precision`.

| Platform | Interpreter | Interpreter with `PerformanceConfig.gpu()` | CompiledModel |
|----------|-------------|--------------------------------------------|---------------|
| Android | CPU (XNNPACK) | CPU (XNNPACK) | GPU on `arm64-v8a` and `x86_64`, CPU on `armeabi-v7a` |
| iOS | GPU (Metal) | GPU (Metal) | GPU |
| macOS | CPU (XNNPACK) | GPU (Metal) | GPU |
| Windows, Linux | CPU (XNNPACK) | CPU | GPU |

A device or emulator without a usable GPU runs on the CPU. On iOS and macOS the Interpreter always runs the RTMPose body pose model on the CPU, because Metal gives wrong points for it.

```dart
// The default: Interpreter.
final detector = await AnimalDetector.create();

// CompiledModel, on the GPU with CPU fallback.
final gpuDetector = await AnimalDetector.create(useCompiledModel: true);
```

Every compiled model is checked once when it loads: its output is compared with that of a plain CPU Interpreter. A GPU model whose output is wrong is built again for the CPU. If that fails too, or if the engine cannot run the model at all, only that model uses the Interpreter. Each step back prints one line to the log, and creating the detector does not fail because of it.

A model that cannot be compared is used as it is, also with a line in the log.

`detector.activeAccelerator` tells what you got: `'gpu'` when at least one model runs on the GPU, else `'npu'` or `'cpu'`. It is `null` when the Interpreter runs every model, and before the detector is ready.

The example app starts live camera on CompiledModel and has a button that switches engines while it runs, so you can compare the two on your own device.

### Accelerator selection (CompiledModel)

Two optional parameters set up CompiledModel. They have no effect on the Interpreter.

- `accelerators` (`Set<Accelerator>`, default `{Accelerator.gpu, Accelerator.cpu}`). The hardware the engine may use.
- `precision` (`Precision`, default `Precision.fp32`). `Precision.fp16` uses half precision on the GPU and can change the results. Check them on your target devices before you use it.

```dart
// CPU only.
final cpuDetector = await AnimalDetector.create(
  useCompiledModel: true,
  accelerators: {Accelerator.cpu},
);

// NPU where the device has a supported one, with CPU fallback.
final npuDetector = await AnimalDetector.create(
  useCompiledModel: true,
  accelerators: {Accelerator.npu, Accelerator.cpu},
);

// Half precision on the GPU.
final fp16Detector = await AnimalDetector.create(
  useCompiledModel: true,
  precision: Precision.fp16,
);
```

The NPU needs a supported device, and on Android files that your app supplies; see
[NPU support status](https://pub.dev/packages/flutter_litert#npu-support-status).

`Accelerator` and `Precision` are exported from the package.

### Advanced Performance Configuration

`performanceConfig` sets up the **Interpreter** only. It has no effect on a model that runs on CompiledModel.

```dart
// Auto mode (the default): Metal on iOS, XNNPACK everywhere else.
final detector = await AnimalDetector.create();

// XNNPACK on every native platform, with your own thread count.
final xnnpackDetector = await AnimalDetector.create(
  performanceConfig: PerformanceConfig.xnnpack(numThreads: 4),
);

// Metal on iOS and macOS, the CPU elsewhere.
final metalDetector = await AnimalDetector.create(
  performanceConfig: PerformanceConfig.gpu(),
);

// The plain CPU path, without XNNPACK.
final plainDetector = await AnimalDetector.create(
  performanceConfig: PerformanceConfig.disabled,
);
```

## Errors

<a id="error-handling"></a>

When there is no animal in the picture, `detect` returns an empty list. That is not an error. Anything that goes wrong is thrown:

| Exception | When |
|-----------|------|
| `AnimalModelException` | A model file could not be loaded. `file` and `reason` say which one and why, and `message` says what to do. All reasons are in [doc/models.md](doc/models.md#errors). |
| `StateError` | A detection call before `initialize()`; an image that cannot be decoded, has a side under 2 pixels, or has one side over 400 times the other; raw pixels or a camera frame whose length does not match the size; an error in a model or in the image processing (the message holds the original error). |
| `FileSystemException` | `detectFromFilepath` could not read the file. |
| `ArgumentError` | A model file name or download option that does not exist or makes no sense. |

```dart
try {
  final detector = await AnimalDetector.create();
  final animals = await detector.detect(imageBytes);
} on AnimalModelException catch (e) {
  print(e.message); // which model, why, and the command that adds it
} on StateError catch (e) {
  print('Cannot use this image: $e');
}
```

In a loop over many images or camera frames, catch errors per image. The detector stays usable for the next one.

## Troubleshooting

**`AnimalModelException` with reason `notBundled`**

The model is not in your app's assets. Run `dart run animal_detection:download_models` in your app's root folder, check that `pubspec.yaml` lists the folder it wrote to, and build the app again. A hot reload does not add assets.

**`AnimalModelException` with reason `offline`, although the device is online**

The app may not use the network. An Android release build needs the `INTERNET` permission, and a sandboxed macOS app needs the `com.apple.security.network.client` entitlement. [Platform notes](doc/models.md#platform-notes-for-runtime-downloads) has the exact lines.

**Creating the detector takes long with CompiledModel**

The engine prepares every model for the GPU of the device and checks it once. Create the detector once, early, and keep it. On native platforms the detector waits up to 120 seconds for its models before it gives up.

**The camera preview is black, missing or upside down**

- Check the entries in [Camera permissions](#camera-permissions). On macOS the sandbox entitlement is needed as well as the text in `Info.plist`.
- On macOS, Windows and Linux the `camera` package needs `camera_desktop` next to it.
- A picture that is upside down on an iPhone held in landscape comes from `camera` 0.12.2. Use 0.12.1, see [Camera packages](#camera-packages).
- On macOS, an app started from a terminal or an IDE can be judged by the camera permission of that program. Allow it in System Settings, under Privacy & Security, Camera.

## Model sources and licences

<a id="license"></a>

The Dart code in this package is Apache 2.0 (see [`LICENSE`](LICENSE)). The model files are separate works with their own licences, listed here file by file.

| File | What it does | Original source | Weights licence | Commercial use | SHA-256 (first 16) |
|---|---|---|---|---|---|
| `superanimal_ssdlite_float16.tflite` | Body detector (always loaded) | float16 TFLite conversion of the SuperAnimal-Quadruped SSDLite checkpoint, [mwmathis/DeepLabCutModelZoo-SuperAnimal-Quadruped](https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-Quadruped) | SuperAnimal "Modified MIT": academic, non-commercial use only, non-transferable | **No** | `f2461d8b2abce44d` |
| `superanimal_rtmpose_s_float16.tflite` | Body pose, `AnimalPoseModel.rtmpose` (default) | same, RTMPose-s checkpoint | same | **No** | `e677fe25b16ab6d1` |
| `superanimal_hrnet_w32_float16.tflite` | Body pose, `AnimalPoseModel.hrnet` | same, HRNet-w32 checkpoint | same | **No** | `e8ed9197e97a5969` |
| `species_classifier_float16.tflite` | Species and breed classifier (always loaded) | Conversion of torchvision `MobileNet_V3_Small_Weights.IMAGENET1K_V1` | BSD-3-Clause ([torchvision](LICENSES/BSD-3-Clause-torchvision.txt)); trained on ImageNet, whose terms may apply | Yes under BSD-3-Clause; check the ImageNet terms | `89be997693189429` |
| `species_mapping.json` | Maps classifier outputs to species and breed labels | This package | Apache 2.0 | Yes | ships in the package |

### What your app must do

- **Non-commercial use only.** The SuperAnimal weights are licensed for academic, non-commercial purposes only, and that licence is non-transferable. The Dart code can be used commercially with detection and pose models you supply yourself. Commercial permission for the SuperAnimal models is not this package author's to give: contact Prof. Mackenzie W. Mathis (mackenzie@post.harvard.edu) or the EPFL Technology Transfer Office (tto@epfl.ch).
- **SuperAnimal:** keep its copyright and licence notice, cite the paper in [Credits](#credits), and do not use the models to harm any animal deliberately (a condition of that licence).
- **Species classifier (BSD-3-Clause):** reproduce the torchvision copyright notice, conditions and disclaimer.
- [`NOTICE`](NOTICE) has the full texts. The package adds it to Flutter's licence page (`showLicensePage`, under "animal_detection models") the first time it loads a model. An app with its own licences screen should show the `NOTICE` there too.

## Credits

The body detection and pose models are format conversions of the
[SuperAnimal-Quadruped](https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-Quadruped)
checkpoints from the Mathis Laboratory, part of
[DeepLabCut](https://github.com/DeepLabCut/DeepLabCut). If you use them, please
cite:

```bibtex
@article{ye2024superanimal,
  title={SuperAnimal pretrained pose estimation models for behavioral analysis},
  author={Ye, Shaokai and Filippova, Anastasiia and Lauer, Jessy and
          Schneider, Steffen and Vidal, Maxime and Qiu, Tian and
          Mathis, Alexander and Mathis, Mackenzie Weygandt},
  journal={Nature Communications},
  volume={15},
  number={1},
  pages={5165},
  year={2024},
  doi={10.1038/s41467-024-48792-2}
}
```

The species classifier is converted from torchvision's
`MobileNet_V3_Small_Weights.IMAGENET1K_V1`.

## Example

The [`example/`](https://github.com/hugocornellier/animal_detection/tree/main/example) folder is a complete app for Android, iOS, macOS, Windows and Linux. Live camera, still image and video file. All three draw body boxes, species labels and the 24 pose keypoints. The video demo smooths the pose over time and plays the result in the app.
