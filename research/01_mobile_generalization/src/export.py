from __future__ import annotations

from pathlib import Path

import tensorflow as tf


def export_tflite_variants(model, export_dir: str | Path, representative_ds=None) -> dict[str, str]:
    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    float_model = converter.convert()
    path = export_dir / "model_float32.tflite"
    path.write_bytes(float_model)
    paths["float32"] = str(path)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    path = export_dir / "model_float16.tflite"
    path.write_bytes(converter.convert())
    paths["float16"] = str(path)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    path = export_dir / "model_dynamic_int8.tflite"
    path.write_bytes(converter.convert())
    paths["dynamic_int8"] = str(path)

    if representative_ds is not None:
        def representative():
            for images, _ in representative_ds.unbatch().batch(1).take(300):
                yield [tf.cast(images, tf.float32)]
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.uint8
        converter.inference_output_type = tf.int8
        path = export_dir / "model_full_int8.tflite"
        path.write_bytes(converter.convert())
        paths["full_int8"] = str(path)
    return paths
