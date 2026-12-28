import 'dart:math' as math;
import 'dart:typed_data';
import 'package:opencv_dart/opencv_dart.dart' as cv;
import 'package:flutter_litert/flutter_litert.dart';
import '../types.dart';

/// Utility functions for image preprocessing using OpenCV.
class ImageUtils {
  /// Returns [image] as the 3-channel BGR image the models work on.
  ///
  /// A grayscale or BGRA image is converted into a new Mat, which the caller
  /// must dispose. Any other image is returned as it is, so compare with
  /// [identical] before disposing.
  static cv.Mat toBgr(cv.Mat image) {
    final int type = image.type.value;
    if (type == cv.MatType.CV_8UC1.value) {
      return cv.cvtColor(image, cv.COLOR_GRAY2BGR);
    }
    if (type == cv.MatType.CV_8UC4.value) {
      return cv.cvtColor(image, cv.COLOR_BGRA2BGR);
    }
    return image;
  }

  /// Rebuilds a [cv.Mat] from a backend-neutral packed camera-image layout.
  static cv.Mat matFromPackedLayout(
    PackedImageLayout layout,
    Uint8List bytes,
    cv.MatType type,
  ) {
    final mat = cv.Mat.create(rows: layout.rows, cols: layout.cols, type: type);
    try {
      layout.copyTo(mat.data, bytes);
      return mat;
    } catch (_) {
      mat.dispose();
      rethrow;
    }
  }

  /// Decodes a [CameraFrame] into a three-channel BGR [cv.Mat].
  ///
  /// The layout, stride handling, and safe operation order come from
  /// flutter_litert. This method only maps that plan onto OpenCV primitives.
  static cv.Mat cameraFrameToBgrMat(CameraFrame frame, {int? maxDim}) {
    final plan = frame.decodePlan();
    final source = matFromPackedLayout(
      plan.sourceLayout,
      frame.bytes,
      plan.sourceLayout.channels == 4 ? cv.MatType.CV_8UC4 : cv.MatType.CV_8UC1,
    );

    cv.Mat maybeResize(cv.Mat mat) {
      if (maxDim == null || (mat.cols <= maxDim && mat.rows <= maxDim)) {
        return mat;
      }
      final scale = maxDim / (mat.cols > mat.rows ? mat.cols : mat.rows);
      return cv.resize(mat, (
        (mat.cols * scale).toInt(),
        (mat.rows * scale).toInt(),
      ), interpolation: cv.INTER_LINEAR);
    }

    final int? rotateFlag = switch (plan.rotation) {
      CameraFrameRotation.cw90 => cv.ROTATE_90_CLOCKWISE,
      CameraFrameRotation.cw180 => cv.ROTATE_180,
      CameraFrameRotation.cw270 => cv.ROTATE_90_COUNTERCLOCKWISE,
      null => null,
    };

    cv.Mat maybeRotate(cv.Mat mat) =>
        rotateFlag == null ? mat : cv.rotate(mat, rotateFlag);

    final cvtCode = switch (plan.conversion) {
      CameraFrameConversion.bgra2bgr => cv.COLOR_BGRA2BGR,
      CameraFrameConversion.rgba2bgr => cv.COLOR_RGBA2BGR,
      CameraFrameConversion.yuv2bgrNv12 => cv.COLOR_YUV2BGR_NV12,
      CameraFrameConversion.yuv2bgrNv21 => cv.COLOR_YUV2BGR_NV21,
      CameraFrameConversion.yuv2bgrI420 => cv.COLOR_YUV2BGR_I420,
    };

    // Every Mat made on the way, in order. All but the result are disposed at
    // the end, also when a step throws.
    final steps = <cv.Mat>[source];
    cv.Mat? result;
    void step(cv.Mat Function(cv.Mat mat) op) {
      final next = op(steps.last);
      if (!identical(next, steps.last)) steps.add(next);
    }

    try {
      switch (plan.order) {
        case CameraFrameDecodeOrder.resizeRotateThenColorConvert:
          if (plan.hasStridePadding) {
            step(
              (mat) => mat.region(
                cv.Rect(0, 0, plan.visibleWidth, plan.visibleHeight),
              ),
            );
          }
          step(maybeResize);
          step(maybeRotate);
          step((mat) => cv.cvtColor(mat, cvtCode));

        case CameraFrameDecodeOrder.colorConvertThenResizeRotate:
          step((mat) => cv.cvtColor(mat, cvtCode));
          step(maybeResize);
          step(maybeRotate);
      }
      return result = steps.last;
    } finally {
      // Views before the Mat they look into.
      for (final mat in steps.reversed) {
        if (!identical(mat, result)) mat.dispose();
      }
    }
  }

  /// Per-channel mean values (R, G, B) used for ImageNet normalization.
  static const List<double> imagenetMean = [0.485, 0.456, 0.406];

  /// Per-channel standard deviation values (R, G, B) used for ImageNet normalization.
  static const List<double> imagenetStd = [0.229, 0.224, 0.225];

  /// Letterbox-resize [src] to [targetSize]x[targetSize], preserving aspect ratio.
  /// Returns (resized Mat, LetterboxParams).
  static (cv.Mat, LetterboxParams) letterboxResize(cv.Mat src, int targetSize) {
    final params = computeLetterboxParams(
      srcWidth: src.cols,
      srcHeight: src.rows,
      targetWidth: targetSize,
      targetHeight: targetSize,
    );
    // A very thin crop rounds to a side of zero pixels, which OpenCV refuses.
    final newWidth = math.max(1, params.newWidth);
    final newHeight = math.max(1, params.newHeight);
    final resized = cv.resize(src, (newWidth, newHeight));
    try {
      final padded = cv.copyMakeBorder(
        resized,
        params.padTop,
        targetSize - newHeight - params.padTop,
        params.padLeft,
        targetSize - newWidth - params.padLeft,
        cv.BORDER_CONSTANT,
        value: cv.Scalar.black,
      );
      return (padded, params);
    } finally {
      resized.dispose();
    }
  }

  /// Crop [bbox] from [src] with [margin] fraction on each side, then resize to [targetSize]x[targetSize].
  /// Returns (cropped+resized Mat, crop metadata for coordinate mapping).
  static (cv.Mat, CropMetadata) cropAndResize(
    cv.Mat src,
    BoundingBox bbox,
    double margin,
    int targetSize,
  ) {
    final bw = bbox.right - bbox.left;
    final bh = bbox.bottom - bbox.top;
    final cx1 = (bbox.left - bw * margin).clamp(0.0, src.cols.toDouble());
    final cy1 = (bbox.top - bh * margin).clamp(0.0, src.rows.toDouble());
    final cx2 = (bbox.right + bw * margin).clamp(0.0, src.cols.toDouble());
    final cy2 = (bbox.bottom + bh * margin).clamp(0.0, src.rows.toDouble());
    // The region taken is integral, so the metadata describing it must use the
    // same integers. Returning the pre-truncation floats made callers map
    // normalized coordinates against an origin up to 1px from where the crop
    // actually began, and against a slightly too-large extent. Measured over
    // the 311-image CatFLW holdout with real localizer boxes, that placed
    // landmarks +0.61px right and +0.52px down of ground truth and cost 0.255
    // NME_IOD, rising to 1.14 at the 95th percentile. The Python training code
    // normalizes against the integer crop, so this also aligns inference with
    // how the models were trained.
    final int ix1 = cx1.toInt();
    final int iy1 = cy1.toInt();
    final int iw = (cx2 - cx1).toInt();
    final int ih = (cy2 - cy1).toInt();

    final cropped = src.region(cv.Rect(ix1, iy1, iw, ih));
    final cv.Mat resized;
    try {
      resized = cv.resize(cropped, (targetSize, targetSize));
    } finally {
      cropped.dispose();
    }

    return (
      resized,
      CropMetadata(
        cx1: ix1.toDouble(),
        cy1: iy1.toDouble(),
        cropW: iw.toDouble(),
        cropH: ih.toDouble(),
      ),
    );
  }

  /// Convert BGR Mat to RGB Float32List normalized to `[0, 1]`.
  static Float32List matToFloat32(cv.Mat mat) {
    return bgrBytesToRgbFloat32(
      bytes: mat.data,
      totalPixels: mat.rows * mat.cols,
    );
  }

  /// Convert BGR Mat to RGB Float32List normalized to `[0, 1]` via OpenCV's
  /// SIMD path, writing into [buffer] when one is supplied.
  ///
  /// Numerically equivalent to [matToFloat32] (verified to within one float32
  /// ULP) but avoids the per-pixel Dart loop, which dominates preprocessing at
  /// larger input sizes: 10.5 ms versus 0.08 ms at 384x384 in profile mode on
  /// macOS/ARM.
  ///
  /// Pass a [buffer] of `mat.rows * mat.cols * 3` floats to reuse an
  /// allocation across frames. A new buffer is allocated when [buffer] is null
  /// or the wrong length. [mat] must be a continuous CV_8UC3 BGR image.
  static Float32List matToFloat32Simd(cv.Mat mat, {Float32List? buffer}) {
    final cv.Mat f32 = _toRgbFloat(mat);
    try {
      return _copyFloats(f32, buffer);
    } finally {
      f32.dispose();
    }
  }

  /// [mat] (BGR, 8 bits per channel) as an RGB `CV_32FC3` Mat in `[0, 1]`.
  static cv.Mat _toRgbFloat(cv.Mat mat) {
    final cv.Mat rgb = cv.cvtColor(mat, cv.COLOR_BGR2RGB);
    try {
      return rgb.convertTo(cv.MatType.CV_32FC3, alpha: 1.0 / 255.0);
    } finally {
      rgb.dispose();
    }
  }

  /// Copies the floats of [f32] (continuous `CV_32FC3`) into [buffer], or into
  /// a new list when [buffer] is null or has the wrong length.
  static Float32List _copyFloats(cv.Mat f32, Float32List? buffer) {
    final int totalFloats = f32.rows * f32.cols * 3;
    final Float32List dst = (buffer != null && buffer.length == totalFloats)
        ? buffer
        : Float32List(totalFloats);
    dst.setRange(0, totalFloats, Float32List.sublistView(f32.data));
    return dst;
  }

  /// Runs [op] on [mat] and a Mat of the same size filled with [r], [g], [b].
  static cv.Mat _withRgbConstant(
    cv.Mat mat,
    cv.Mat Function(cv.Mat mat, cv.Mat constant) op,
    double r,
    double g,
    double b,
    double last,
  ) {
    final scalar = cv.Scalar(r, g, b, last);
    cv.Mat? constant;
    try {
      constant = cv.Mat.fromScalar(
        mat.rows,
        mat.cols,
        cv.MatType.CV_32FC3,
        scalar,
      );
      return op(mat, constant);
    } finally {
      constant?.dispose();
      scalar.dispose();
    }
  }

  /// Convert BGR Mat to RGB Float32List with ImageNet normalization via
  /// OpenCV's SIMD path, writing into [buffer] when one is supplied.
  ///
  /// Numerically equivalent to [matToFloat32ImageNet]. Each channel becomes
  /// `(pixel/255 - mean) / std`, folded into a single scale-and-offset per
  /// channel so OpenCV applies it in one vectorized pass:
  /// `pixel * (1 / (255 * std)) - (mean / std)`.
  static Float32List matToFloat32ImageNetSimd(
    cv.Mat mat, {
    Float32List? buffer,
  }) {
    // convertTo applies one alpha/beta to every channel, so do the per-channel
    // affine with scaleAdd-style scalar ops, which are also vectorized.
    final cv.Mat f32 = _toRgbFloat(mat);
    cv.Mat? centered;
    cv.Mat? scaled;
    try {
      centered = _withRgbConstant(
        f32,
        (mat, mean) => cv.subtract(mat, mean),
        imagenetMean[0],
        imagenetMean[1],
        imagenetMean[2],
        0,
      );
      scaled = _withRgbConstant(
        centered,
        (mat, std) => cv.divide(mat, std),
        imagenetStd[0],
        imagenetStd[1],
        imagenetStd[2],
        1,
      );
      return _copyFloats(scaled, buffer);
    } finally {
      scaled?.dispose();
      centered?.dispose();
      f32.dispose();
    }
  }

  /// Convert BGR Mat to RGB Float32List with ImageNet normalization.
  ///
  /// Each channel is normalized: (pixel/255 - mean) / std
  /// where mean=`[0.485, 0.456, 0.406]` and std=`[0.229, 0.224, 0.225]`.
  static Float32List matToFloat32ImageNet(cv.Mat mat) {
    final int totalPixels = mat.rows * mat.cols;
    final Uint8List bytes = mat.data;
    final result = Float32List(totalPixels * 3);

    for (int i = 0; i < totalPixels; i++) {
      final int bgr = i * 3;
      final int rgb = i * 3;
      // BGR -> RGB, normalize with ImageNet stats
      final double r = bytes[bgr + 2] / 255.0;
      final double g = bytes[bgr + 1] / 255.0;
      final double b = bytes[bgr + 0] / 255.0;
      result[rgb + 0] = (r - imagenetMean[0]) / imagenetStd[0];
      result[rgb + 1] = (g - imagenetMean[1]) / imagenetStd[1];
      result[rgb + 2] = (b - imagenetMean[2]) / imagenetStd[2];
    }

    return result;
  }

  /// Letterbox-resize and apply ImageNet normalization.
  static (Float32List, LetterboxParams) letterboxAndNormalizeImageNet(
    cv.Mat src,
    int targetSize,
  ) {
    final (padded, params) = letterboxResize(src, targetSize);
    try {
      return (matToFloat32ImageNet(padded), params);
    } finally {
      padded.dispose();
    }
  }

  /// Expands a bounding box by [margin] fraction on each side, clamped to image bounds.
  ///
  /// Returns (x1, y1, x2, y2) as integers.
  static (int, int, int, int) expandBox(
    double x1,
    double y1,
    double x2,
    double y2,
    double margin,
    int imgW,
    int imgH,
  ) {
    final bw = x2 - x1;
    final bh = y2 - y1;
    return (
      (x1 - bw * margin).clamp(0, imgW).toInt(),
      (y1 - bh * margin).clamp(0, imgH).toInt(),
      (x2 + bw * margin).clamp(0, imgW).toInt(),
      (y2 + bh * margin).clamp(0, imgH).toInt(),
    );
  }
}
