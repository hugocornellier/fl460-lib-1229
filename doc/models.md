# Model loading in animal_detection

The details behind [Getting the models](../README.md#getting-the-models) in the README. A, B, C and D are the four options described there.

## The `download_models` command

`dart run animal_detection:download_models` puts model files into your app's assets, so the
app bundles them and needs no network for them. Run it in your app's root
folder (the one with `pubspec.yaml` and `lib/`). It is plain Dart: it runs on
your computer, never inside the app.

| Flag | What it does |
|------|--------------|
| (none) | The same as `--auto`. |
| `--auto` | Scans `lib/` for the animal_detection API your code uses and bundles only the files that code needs. Prints every decision and the reason for it. |
| `--models <file>,<file>` | Bundles exactly these files (names from `--list`). Can be repeated. |
| `--all` | Bundles every model file. |
| `--list` | Prints every file with its size, what it is for, its SHA-256 and its hosts. Downloads nothing. |
| `--out <dir>` | Puts the files in `<dir>` instead of `assets/animal_detection/models/`. `<dir>` must be inside the app. Load the files with `AnimalModels.bundled(directory: '<dir>')`. |
| `--host <url>` | Downloads from this host instead of the default hosts. Repeat it for more hosts; they are tried in order. A default host's URL keeps its meaning (see [`hosts`](#hosts)). |
| `--force` | Downloads again even when a verified copy is already there. |
| `--no-pubspec` | Leaves `pubspec.yaml` alone and prints the lines to add. |
| `-h`, `--help` | Prints the help. |

Pass only one of `--auto`, `--models` and `--all`.

**How `--auto` decides.** The command reads every `.dart` file under `lib/`.
Comments and the text inside strings do not count. It is a text scan, not a
compiler, and when it cannot tell which value an argument has, it bundles
every file that argument could need and says so:

1. If neither `AnimalDetector` nor `AnimalDetectorCore` appears anywhere, it bundles nothing and exits with code 1.
2. For each call of it (`AnimalDetector(...)`, `AnimalDetector.create(...)`,
   `AnimalDetector.modelFilesFor(...)`, ...), it reads the named arguments in the
   table below. A missing argument means its default. A constant (`true`,
   `false`, `EnumType.value` or `.value`) bundles that value's files. Any
   other expression (a variable, a condition) bundles the files of every
   value. If the class is only mentioned and never called, the defaults are
   used once.
3. The names in the last rows add their files wherever they appear outside
   those arguments (for example a model passed through a variable).

| Code in your `lib/` | Files it bundles |
|---|---|
| Any use of `AnimalDetector` or `AnimalDetectorCore` | `superanimal_ssdlite_float16.tflite`, `species_classifier_float16.tflite` |
| `enablePose: true` (also when the argument is left out) | no extra file |
| `enablePose: false` | no extra file |
| `poseModel: AnimalPoseModel.rtmpose` (also when the argument is left out), unless `enablePose: false` | `superanimal_rtmpose_s_float16.tflite` |
| `poseModel: AnimalPoseModel.hrnet`, unless `enablePose: false` | `superanimal_hrnet_w32_float16.tflite` |
| `AnimalPoseModel.rtmpose` anywhere else in `lib/` | `superanimal_rtmpose_s_float16.tflite` |
| `AnimalPoseModel.hrnet` anywhere else in `lib/` | `superanimal_hrnet_w32_float16.tflite` |
| `AnimalPoseModel.values` anywhere else in `lib/` | `superanimal_rtmpose_s_float16.tflite`, `superanimal_hrnet_w32_float16.tflite` |

`poseModel:` is only read when `enablePose:` can be true: with
`enablePose: false` no pose model is bundled.

After downloading, `--auto` names the files in the package's folder (or the
`--out` folder) that your code no longer needs, so you can delete them to make
the app smaller. It never deletes anything itself. To bundle less than
`--auto` chooses, use `--models`.

**Checks and retries.** Every download is checked against its SHA-256. A file
that is already in the folder with the right SHA-256 is skipped (`--force`
downloads it again); a file with a wrong SHA-256 is downloaded again. Each
host gets 3 attempts, with waits of 1 s and then 2 s, for network errors,
timeouts (30 s), HTTP 408, 429 and 5xx, and wrong bytes. Any other HTTP status
(for example 403 or 404) moves to the next host at once. The command has no
flags for the attempts or the timeout.

**Exit codes.** `0` when every file is ready; `1` when a file failed, when
there is no `lib/` folder, or when `--auto` found no use; `64` for invalid
arguments (an unknown flag or file name, more than one of `--auto`, `--models`
and `--all`, or an `--out` that names the app's root folder).

**`pubspec.yaml`.** The command adds each folder it wrote to under
`flutter:` `assets:`, unless it is already listed:

```yaml
flutter:
  assets:
    - assets/animal_detection/models/
```

Flutter does not include subfolders of a listed folder, so the folder itself
must be listed. Rebuild the app after running the command: a hot reload does
not add assets. If `--out` names a folder outside the current folder, the
command prints a note and does not edit `pubspec.yaml`.

## Runtime download options

`AnimalModels.download()` and `AnimalModels.bundledThenDownload()` take the same options.
Every one is optional:

```dart
final models = AnimalModels.download(
  hosts: ['https://models.example.com/animal_detection', ...AnimalModels.defaultHosts],
  allowedModels: {'superanimal_hrnet_w32_float16.tflite'},
  cacheDirectory: '/path/to/a/folder/of/its/own',
  attemptsPerHost: 3,
  timeout: const Duration(seconds: 30),
  fetcher: ModelFetcher.platform(),
);
```

| Option | Default | What it does |
|--------|---------|--------------|
| `hosts` | `AnimalModels.defaultHosts` | The hosts to download from, in order. Replaces the default hosts. |
| `allowedModels` | every file | The only files this provider ever downloads. Any other file fails with reason `notAllowed`, without touching the network. A name that is not a file of the package throws `ArgumentError` at once. |
| `cacheDirectory` | the app's data folder | Where downloaded files are stored (see [Where downloads are stored](#where-downloads-are-stored)). Ignored on the web. |
| `attemptsPerHost` | `3` | Attempts at each host before the next one. Must be at least 1. |
| `timeout` | 30 seconds | How long to wait for a host to answer, and for the next part of a file once it is arriving. Must be more than zero. |
| `fetcher` | `ModelFetcher.platform(timeout: timeout)` | Performs every HTTP GET. Replaces the `httpClient` option of earlier versions. |
| `headerTimeout` | `timeout` | How long to wait for a host's response headers. Must be more than zero. |
| `onCacheWriteFailed` | a line in the app's log | Web only: called with a file the browser refused to store (quota). The file is then kept in memory for this page only. |
| `directory`, `bundle` | each file's asset folder, `rootBundle` | `bundledThenDownload` only: where the bundled files are, as in `AnimalModels.bundled()`. |

A bad `attemptsPerHost` or `timeout` throws `ArgumentError` when the provider
is created.

### hosts

A host is a base URL: the file name is added to it, so
`https://models.example.com/animal_detection` serves
`https://models.example.com/animal_detection/superanimal_hrnet_w32_float16.tflite`. Your own host can carry any
subset of the files: every file is checked against its SHA-256, whichever host
served it. Spread `AnimalModels.defaultHosts` after your own to keep the defaults as
fallbacks.

The default hosts are the package's GitHub release and its Hugging Face mirror.
On the web, GitHub release downloads send no CORS headers, so the web default is
the same files on `raw.githubusercontent.com` at the release tag:

| Platform | `defaultHosts`, in order |
|---|---|
| Android, iOS, macOS, Windows, Linux | `https://github.com/hugocornellier/animal_detection/releases/download/models-v1`<br>`https://huggingface.co/hugocornellier/animal_detection-models/resolve/1c5222e3835ea4a3a5eb41b79adad58bc0473d75` |
| Web | `https://raw.githubusercontent.com/hugocornellier/animal_detection/models-v1/assets/models`<br>`https://huggingface.co/hugocornellier/animal_detection-models/resolve/1c5222e3835ea4a3a5eb41b79adad58bc0473d75` |

Not every file is on Hugging Face: `superanimal_hrnet_w32_float16.tflite`, `superanimal_rtmpose_s_float16.tflite`, `superanimal_ssdlite_float16.tflite` are on GitHub only, and Hugging Face is skipped for them.

A default host's URL in `hosts` stands for its kind (GitHub or Hugging Face),
not for that exact URL: for each file it means that file's own host of that
kind, and on the web the GitHub release URL means the `raw.githubusercontent.com`
one. A file the kind does not carry skips it. Trailing slashes
are ignored and the same URL is tried only once. With `hosts: []` nothing is
downloaded and every file fails with reason `notFound`.

### Retries

Each host gets `attemptsPerHost` attempts (by default 3, with waits of 1 s and
then 2 s) for network errors, timeouts, HTTP 408, 429 and 5xx, and wrong bytes
(a SHA-256 that does not match, including a file cut short). Any other HTTP
status (for example 403 or 404) moves to the next host at once. When every
host has failed, loading throws an `AnimalModelException` (see [Errors](#errors)).

### fetcher

On Android, iOS, macOS, Windows and Linux, downloads use `dart:io`'s
`HttpClient`, which follows redirects and uses the `http_proxy`,
`https_proxy` and `no_proxy` environment variables but not the system's proxy
settings. On the web they use the browser's `fetch`. To use your own HTTP stack
(a proxy, authentication headers, a test double), pass a `fetcher:`, a
`ModelFetcher` whose `get(uri)` returns a `ModelFetchResponse` (the status
code, the content length if known, and the body as a byte stream):

```dart
class MyFetcher extends ModelFetcher {
  @override
  Future<ModelFetchResponse> get(Uri uri) async {
    final response = await myHttp.get(uri); // your client
    return ModelFetchResponse(
      statusCode: response.statusCode,
      contentLength: response.contentLength,
      body: response.byteStream,
    );
  }
}

final models = AnimalModels.download(fetcher: MyFetcher());
```

`get` must follow redirects itself and return every status code as it is. It
throws only when there is no answer at all (no network, a DNS or TLS error, a
refused connection). The provider does the retries, the timeout and the
SHA-256 check. To add something to the default fetcher, wrap it:

```dart
class LoggingFetcher extends ModelFetcher {
  final ModelFetcher _inner = ModelFetcher.platform();

  @override
  Future<ModelFetchResponse> get(Uri uri) {
    print('GET $uri');
    return _inner.get(uri);
  }
}
```

## Checking, downloading and removing files

```dart
final models = AnimalModels.download();
final files = AnimalDetector.modelFilesFor(poseModel: AnimalPoseModel.hrnet);

final missing = await models.missing(files); // never uses the network
if (missing.isNotEmpty) {
  await models.download(files, onProgress: (p) {
    print('${p.file} (${p.fileIndex + 1} of ${p.fileCount}): '
        '${(p.fraction * 100).round()}% of all files');
  });
}
final detector = AnimalDetector(poseModel: AnimalPoseModel.hrnet);
await detector.initialize(models: models);

final cached = await models.isAvailable('superanimal_hrnet_w32_float16.tflite');
await models.remove('superanimal_hrnet_w32_float16.tflite'); // one cached file
await models.clearCache(); // this package's own cached model files only
```

| Member | What it does |
|--------|--------------|
| `AnimalDetector.modelFilesFor(...)` | The files a detector configuration needs. Takes the same configuration arguments as the detector. |
| `models.missing(files)` | The files among `files` that are neither bundled nor cached, so loading them would download them (or fail, with `AnimalModels.bundled()`). Never uses the network. Always empty for `AnimalModels.custom()`. |
| `models.download(files, onProgress: ...)` | Downloads and caches the missing files, without loading them into a detector. Every file is checked first: with `AnimalModels.bundled()` a missing file fails with `notBundled`, and a file not in `allowedModels` fails with `notAllowed`, before anything is downloaded. |
| `models.isAvailable(file)` | Whether `file` can be loaded without the network: bundled, or cached with the right SHA-256 (a cached copy with a wrong SHA-256 is deleted). Always true for `AnimalModels.custom()`. |
| `models.remove(file)` | Deletes the cached copy of `file`. Does nothing for `AnimalModels.bundled()` and `AnimalModels.custom()`; bundled files are never removed. |
| `models.clearCache()` | Deletes the cached copies of this package's own model files, and partial downloads of them. Nothing else is ever deleted (another file in a `cacheDirectory:` folder stays). Does nothing for `AnimalModels.bundled()` and `AnimalModels.custom()`. |
| `models.load(file)` | The bytes of `file`, from wherever this provider gets them. Detectors call it; you rarely need to. |
| `AnimalModels.files` | Every model file of the package (`ModelFile`: `name`, `sizeBytes`, `sha256`, `description`, ...). |
| `AnimalModels.defaultHosts` | The default hosts for the current platform (see [hosts](#hosts)). |

Every method throws `ArgumentError` for a name that is not a file of the
package.

`onProgress` receives a `ModelDownloadProgress` while each file arrives:

| Field | Meaning |
|-------|---------|
| `file` | The file being downloaded. |
| `fileIndex` | Its position among the files being downloaded, from 0. |
| `fileCount` | How many files are being downloaded (files already available are not counted). |
| `fileBytes`, `fileTotal` | Bytes of this file received so far, and its size. |
| `bytes`, `totalBytes` | Bytes of all files received so far, and their total size. |
| `fraction` | `bytes / totalBytes`, from 0.0 to 1.0, over all files. |

The last event always has a `fraction` of 1.0 when the download succeeds. When
nothing is missing there is a single event, with `fileCount` 0 and a `fraction`
of 1.0.

## Where downloads are stored

Downloaded files are stored in `<app folder>/<package>/<release tag>/`, here
`<app folder>/animal_detection/models-v1/`, where the app folder is:

| Platform | App folder |
|----------|------------|
| Android | The app's `files` folder (`/data/user/<user>/<application id>/files`), the folder `path_provider`'s `getApplicationSupportDirectory()` returns. |
| iOS | `Library/Application Support` in the app's container, as `getApplicationSupportDirectory()`. |
| macOS | `~/Library/Application Support/<bundle id>` (inside the app's container when it is sandboxed), as `getApplicationSupportDirectory()`. |
| Windows | `%LOCALAPPDATA%\<executable name>` |
| Linux | `$XDG_DATA_HOME/<executable name>`, or `~/.local/share/<executable name>` when `XDG_DATA_HOME` is not set to an absolute path. |
| Web | No folder: the browser's Cache Storage, in a cache named `animal_detection-models-v1`. |

- `cacheDirectory:` wins over all of these on native platforms: every
  downloaded file then goes straight into that folder, with no subfolders.
  It can be any folder of the app: `clearCache()` deletes only this package's
  own model files there (and partial downloads of them), never another file.
- On Android, if the app's folder cannot be found, files go to a folder under
  the temporary folder, and the app's log says so once.
- On the web, if Cache Storage is not available (an insecure origin, some
  private modes) or is full, files are kept in memory until the page is closed.
- If the folder cannot be found or written (for example `LOCALAPPDATA` or
  `HOME` is not set), loading fails with reason `cacheWriteFailed`; pass a
  writable `cacheDirectory:`.
- A file is written to a temporary name and then renamed, so a crash never
  leaves half a file. A cached file is checked against its SHA-256 each time it
  is read; a bad copy is deleted and downloaded again.
- Bundled files are never copied into the cache.

## Errors

Every model loading failure is an `AnimalModelException` (a subclass of
`ModelException`) with:

- `file`: the file that could not be loaded;
- `reason`: a `ModelErrorReason` (table below);
- `attempts`: every attempt in order (the bundle check, the `allowedModels`
  check, then each download), each a `ModelAttempt` with `host` (`GitHub`,
  `Hugging Face`, a host name, `bundle` or `cache`), `uri`, `reason`,
  `statusCode` and `detail`;
- `message`: a first line that sums up every attempt (for example
  `GitHub 3x offline; Hugging Face 3x offline`), then what to do.

```dart
try {
  final detector = AnimalDetector();
  await detector.initialize(models: AnimalModels.download());
} on AnimalModelException catch (e) {
  print('${e.file}: ${e.reason}');
  for (final attempt in e.attempts) {
    print(attempt); // host (url): what went wrong
  }
  print(e.message);
}
```

`AnimalModelException` extends `ModelException`, which this package also exports.
`ModelException`, `ModelErrorReason`, `ModelFile` and the other shared names
come from flutter_litert's model loading library (see
[Model loading types for packages](https://pub.dev/packages/flutter_litert#model-loading-types-for-packages)).
Detection packages built on flutter_litert 4.5.0 or later all export these same
types, so an app that imports two of them needs no import prefix for these
names.

| `reason` | When | What to do |
|----------|------|------------|
| `notBundled` | `AnimalModels.bundled()` and the file is not in the app's assets. | Run the command the message gives (`dart run animal_detection:download_models --models <file>`), check that `pubspec.yaml` lists the folder, and rebuild the app. Or download the file at run time (C or D). |
| `notAllowed` | The file is not in `allowedModels`. Nothing was downloaded. | Add it to `allowedModels`, bundle it, or use a configuration that does not need it. |
| `offline` | No host could be reached at all. | Check that the device is online. Android release builds need the `INTERNET` permission and sandboxed macOS apps the `network.client` entitlement (see [Platform notes](#platform-notes-for-runtime-downloads)). On the web, check that every host sends CORS headers. |
| `timeout` | No host answered in time, or a download stalled for longer than `timeout` (some hosts may have been unreachable). | Check the connection, or pass a longer `timeout:`. |
| `notFound` | Every host answered 404 (or `hosts` had none that carries the file). | Check that each of your hosts serves `<host>/<file>`, or spread `AnimalModels.defaultHosts` into `hosts`. |
| `httpError` | The hosts answered with other errors (such as 403 or 503, or a mix of errors). | Try again later; `attempts` shows each answer. |
| `checksumMismatch` | A host sent bytes that do not match the SHA-256 (a wrong or stale mirror, a captive portal, a file cut short). | Check your own hosts' files; on a public network, sign in to it first. |
| `cacheWriteFailed` | The file was downloaded and verified but could not be stored. | Free some storage, or pass a writable `cacheDirectory:`. |

A name that is not a file of the package (in `allowedModels`, `load`, `missing`,
`download`, `isAvailable` or `remove`) throws an `ArgumentError`, and so do an
`attemptsPerHost` below 1 and a `timeout` that is not positive. The errors of
the detector itself are in [Errors](../README.md#errors) in the README.

## Platform notes for runtime downloads

These apply to C and D only; bundled models need nothing.

- **Android:** release builds need
  `<uses-permission android:name="android.permission.INTERNET"/>` in
  `android/app/src/main/AndroidManifest.xml` (debug builds have it already).
- **macOS:** a sandboxed app needs
  `<key>com.apple.security.network.client</key><true/>` in both
  `macos/Runner/DebugProfile.entitlements` and `macos/Runner/Release.entitlements`.
- **iOS, Linux, Windows:** nothing to add.
- **Web:** the detector uses OpenCV through FFI and does not run on the web.
  The model loading API does: there, hosts must send CORS headers. The web
  default hosts (`raw.githubusercontent.com` and Hugging Face) do; GitHub
  release downloads do not.

Without network access a download fails with reason `offline` (or `timeout`).
Bundle the models (A or B) for apps that must work offline.

## No extra dependencies

Model loading is flutter_litert's [model loading](https://pub.dev/packages/flutter_litert#model-loading-types-for-packages), which this package
already depends on. On Android, iOS, macOS, Linux and Windows a download
streams to disk (a large file is never held whole in memory) and a cut
download resumes where it stopped, also after an app restart; its docs cover
this and `loadFile` and `importFile`.

Model loading adds no packages to your app: no `http`, no `crypto` and no
`path_provider`. The SHA-256 check is built in, downloads use `dart:io`'s
`HttpClient` (the browser's `fetch` on the web), and the cache folder is found
without a plugin. `download_models` is plain Dart and runs with the Flutter SDK
alone.

## Using several detection packages together

[cat_detection](https://pub.dev/packages/cat_detection) and
[dog_detection](https://pub.dev/packages/dog_detection) run four files of
animal_detection (`superanimal_ssdlite_float16.tflite`,
`species_classifier_float16.tflite` and the two pose models). They keep them in
animal_detection's own folder, so an app that uses animal_detection with
cat_detection or dog_detection bundles and downloads them only once:

| Files | Bundled in | Downloaded to |
|-------|------------|---------------|
| `superanimal_*.tflite`, `species_classifier_float16.tflite` | `assets/animal_detection/models/` | the `animal_detection` cache |

- `dart run animal_detection:download_models`,
  `dart run cat_detection:download_models` and
  `dart run dog_detection:download_models` all write these files to
  `assets/animal_detection/models/`. A file that is already there with the
  right SHA-256 is skipped, whichever command put it there.
- Runtime downloads (C and D) are cached per owner package: a file downloaded
  by `AnimalModels.download()` is the one `CatModels.download()` and
  `DogModels.download()` find, and `remove` on one is seen by the others.
  `AnimalModels.download().clearCache()` deletes them (they are its own
  files); `clearCache()` of cat_detection or dog_detection leaves them
  alone. A `cacheDirectory:` is the exception: it holds only the files
  downloaded through the provider it was given to.
