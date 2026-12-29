"""Writes the three tiny landmark models for ensemble_compiled_test.dart.

    pip install tensorflow-cpu "numpy<2.6"
    python3 integration_test/make_ensemble_models.py integration_test/test_images

Run it from the example's directory. The package ships no ensemble models of its
own. Each file takes one image [1, S, S, 3] and returns four points [1, 8].
"""
import sys

import tensorflow as tf

for size in (256, 320, 384):
    tf.keras.utils.set_random_seed(size)
    model = tf.keras.Sequential([
        tf.keras.Input((size, size, 3), batch_size=1),
        tf.keras.layers.AveragePooling2D(size // 4),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(8, activation='sigmoid'),
    ])
    data = tf.lite.TFLiteConverter.from_keras_model(model).convert()
    path = f'{sys.argv[1]}/ensemble_{size}.tflite'
    with open(path, 'wb') as f:
        f.write(data)
    print(path, len(data))
