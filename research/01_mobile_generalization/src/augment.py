from __future__ import annotations

import tensorflow as tf


def _random_jpeg(image: tf.Tensor) -> tf.Tensor:
    image_u8 = tf.cast(tf.clip_by_value(image, 0.0, 255.0), tf.uint8)
    quality = tf.random.uniform([], 35, 101, dtype=tf.int32)
    return tf.cast(tf.image.adjust_jpeg_quality(image_u8, quality), tf.float32)


def _random_down_up(image: tf.Tensor, image_size: int) -> tf.Tensor:
    scale = tf.random.uniform([], 0.45, 1.0)
    small = tf.maximum(32, tf.cast(tf.cast(image_size, tf.float32) * scale, tf.int32))
    x = tf.image.resize(image, [small, small], method="area")
    return tf.image.resize(x, [image_size, image_size], method="bilinear")


def _random_blur(image: tf.Tensor) -> tf.Tensor:
    kernel = tf.constant([1., 2., 1.], tf.float32)
    kernel = tf.tensordot(kernel, kernel, axes=0)
    kernel = kernel / tf.reduce_sum(kernel)
    kernel = kernel[:, :, tf.newaxis, tf.newaxis]
    kernel = tf.tile(kernel, [1, 1, 3, 1])
    x = tf.nn.depthwise_conv2d(image[tf.newaxis], kernel, strides=[1, 1, 1, 1], padding="SAME")
    return x[0]


def domain_augment(image: tf.Tensor, label: tf.Tensor, meta: dict, image_size: int):
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, max_delta=18.0)
    image = tf.image.random_contrast(image, lower=0.75, upper=1.25)
    image = tf.image.random_saturation(image, lower=0.75, upper=1.25)
    image = tf.cond(tf.random.uniform([]) < 0.55, lambda: _random_jpeg(image), lambda: image)
    image = tf.cond(tf.random.uniform([]) < 0.45, lambda: _random_down_up(image, image_size), lambda: image)
    image = tf.cond(tf.random.uniform([]) < 0.20, lambda: _random_blur(image), lambda: image)
    image = tf.cond(
        tf.random.uniform([]) < 0.20,
        lambda: image + tf.random.normal(tf.shape(image), stddev=tf.random.uniform([], 1.0, 6.0)),
        lambda: image,
    )
    return tf.clip_by_value(image, 0.0, 255.0), label, meta
