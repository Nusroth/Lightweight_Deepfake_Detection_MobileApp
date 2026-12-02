from __future__ import annotations

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


@keras.utils.register_keras_serializable(
    package="Deepfake"
)
class FixedHighPass(layers.Layer):
    def call(self, inputs):
        kernel = tf.constant(
            [
                [0.0, -1.0, 0.0],
                [-1.0, 4.0, -1.0],
                [0.0, -1.0, 0.0],
            ],
            dtype=inputs.dtype,
        )
        kernel = kernel[:, :, tf.newaxis, tf.newaxis]
        kernel = tf.tile(kernel, [1, 1, 3, 1])
        return tf.nn.depthwise_conv2d(inputs, kernel, [1, 1, 1, 1], "SAME")


def _backbone(name: str, image_size: int):
    input_shape = (image_size, image_size, 3)
    if name == "mobilenetv3small":
        return keras.applications.MobileNetV3Small(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape,
            pooling=None,
            include_preprocessing=True,
        )
    if name == "mobilenetv3large":
        return keras.applications.MobileNetV3Large(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape,
            pooling=None,
            include_preprocessing=True,
        )
    if name == "efficientnetb0":
        return keras.applications.EfficientNetB0(
            include_top=False,
            weights="imagenet",
            input_shape=input_shape,
            pooling=None,
        )
    raise ValueError(f"Unsupported backbone: {name}")


def build_frame_model(backbone_name: str, image_size: int, highpass: bool = False) -> keras.Model:
    inputs = keras.Input((image_size, image_size, 3), name="face_rgb_0_255")
    x = inputs
    if highpass:
        hp = FixedHighPass(name="fixed_highpass")(x)
        hp = layers.BatchNormalization(name="highpass_norm")(hp)
        x = layers.Concatenate(name="rgb_highpass_concat")([x, hp])
        x = layers.Conv2D(3, 1, padding="same", name="highpass_fusion")(x)
    base = _backbone(backbone_name, image_size)
    base.trainable = False
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="global_pool")(x)
    x = layers.Dropout(0.30, name="dropout")(x)
    x = layers.Dense(128, activation="swish", name="embedding")(x)
    x = layers.Dropout(0.20, name="embedding_dropout")(x)
    logits = layers.Dense(1, activation=None, dtype="float32", name="fake_logit")(x)
    model = keras.Model(inputs, logits, name=f"{backbone_name}_deepfake")
    model.backbone = base
    return model


def unfreeze_tail(model: keras.Model, last_layers: int) -> None:
    base = getattr(model, "backbone", None)
    if base is None:
        raise AttributeError("Model has no attached backbone")
    base.trainable = True
    freeze_until = max(0, len(base.layers) - int(last_layers))
    for i, layer in enumerate(base.layers):
        layer.trainable = i >= freeze_until
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
