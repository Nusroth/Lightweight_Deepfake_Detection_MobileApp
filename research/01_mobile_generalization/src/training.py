from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import tensorflow as tf
from tensorflow import keras

from .augment import domain_augment
from .models import build_frame_model, unfreeze_tail
from .tfrecords import list_record_files, raw_dataset


def _strip_meta(image, label, meta):
    return image, label


def make_train_dataset(record_dir: str | Path, cfg: dict, augmentation: str):
    image_size = int(cfg["image_size"])
    real = raw_dataset(list_record_files(record_dir, "train", "real"), image_size, deterministic=False)
    fake = raw_dataset(list_record_files(record_dir, "train", "fake"), image_size, deterministic=False)
    if augmentation == "domain":
        real = real.map(lambda x, y, m: domain_augment(x, y, m, image_size), num_parallel_calls=tf.data.AUTOTUNE)
        fake = fake.map(lambda x, y, m: domain_augment(x, y, m, image_size), num_parallel_calls=tf.data.AUTOTUNE)
    real = real.map(_strip_meta, num_parallel_calls=tf.data.AUTOTUNE).shuffle(1024, seed=cfg["seed"]).repeat()
    fake = fake.map(_strip_meta, num_parallel_calls=tf.data.AUTOTUNE).shuffle(4096, seed=cfg["seed"] + 1).repeat()
    ds = tf.data.Dataset.sample_from_datasets([real, fake], weights=[0.5, 0.5], seed=cfg["seed"])
    return ds.batch(int(cfg["batch_size"]), drop_remainder=True).prefetch(tf.data.AUTOTUNE)


def make_eval_dataset(record_dir: str | Path, split: str, cfg: dict, include_meta: bool = False):
    ds = raw_dataset(list_record_files(record_dir, split), int(cfg["image_size"]), deterministic=True)
    if not include_meta:
        ds = ds.map(_strip_meta, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(int(cfg["batch_size"])).prefetch(tf.data.AUTOTUNE)


def compile_model(model: keras.Model, learning_rate: float, weight_decay: float):
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=weight_decay),
        loss=keras.losses.BinaryCrossentropy(from_logits=True, label_smoothing=0.03),
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy", threshold=0.0),
            keras.metrics.AUC(name="roc_auc", from_logits=True),
            keras.metrics.AUC(name="pr_auc", curve="PR", from_logits=True),
        ],
    )


def _counts(manifest_dir: str | Path) -> tuple[int, int]:
    df = pd.read_csv(Path(manifest_dir) / "train_frames.csv")
    return int((df.label == 0).sum()), int((df.label == 1).sum())


def callbacks_for(output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    return [
        keras.callbacks.ModelCheckpoint(output_dir / "best.keras", monitor="val_roc_auc", mode="max", save_best_only=True),
        keras.callbacks.EarlyStopping(monitor="val_roc_auc", mode="max", patience=4, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", mode="min", factor=0.3, patience=2, min_lr=1e-7),
        keras.callbacks.CSVLogger(output_dir / "history.csv", append=False),
    ]


def train_experiment(cfg: dict, exp: dict, dirs: dict[str, Path]) -> keras.Model:
    exp_dir = dirs["models"] / exp["name"]
    best_path = exp_dir / "best.keras"
    if best_path.exists():
        return keras.models.load_model(best_path, custom_objects={})

    train_ds = make_train_dataset(dirs["tfrecords"], cfg, exp.get("augmentation", "none"))
    val_ds = make_eval_dataset(dirs["tfrecords"], "val", cfg, include_meta=False)
    real_count, fake_count = _counts(dirs["manifests"])
    steps = math.ceil(2 * max(real_count, fake_count) / int(cfg["batch_size"]))

    model = build_frame_model(exp["backbone"], int(cfg["image_size"]), bool(exp.get("highpass", False)))
    compile_model(model, float(cfg["head_learning_rate"]), float(cfg["weight_decay"]))
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=int(cfg["head_epochs"]),
        steps_per_epoch=steps,
        callbacks=callbacks_for(exp_dir),
    )

    unfreeze_tail(model, int(cfg["unfreeze_last_layers"]))
    compile_model(model, float(cfg["finetune_learning_rate"]), float(cfg["weight_decay"]))
    model.fit(
        train_ds,
        validation_data=val_ds,
        initial_epoch=int(cfg["head_epochs"]),
        epochs=int(cfg["head_epochs"]) + int(cfg["finetune_epochs"]),
        steps_per_epoch=steps,
        callbacks=callbacks_for(exp_dir),
    )
    model.save(exp_dir / "final.keras")
    return keras.models.load_model(best_path, custom_objects={})


class Distiller(keras.Model):
    def __init__(self, student: keras.Model, teacher: keras.Model, temperature: float, alpha: float):
        super().__init__()
        self.student = student
        self.teacher = teacher
        self.temperature = float(temperature)
        self.alpha = float(alpha)
        self.loss_tracker = keras.metrics.Mean(name="loss")
        self.hard_loss_tracker = keras.metrics.Mean(name="hard_loss")
        self.soft_loss_tracker = keras.metrics.Mean(name="soft_loss")

    @property
    def metrics(self):
        return [self.loss_tracker, self.hard_loss_tracker, self.soft_loss_tracker]

    def compile(self, optimizer):
        super().compile(optimizer=optimizer)
        self.hard_loss_fn = keras.losses.BinaryCrossentropy(from_logits=True, label_smoothing=0.03)
        self.soft_loss_fn = keras.losses.BinaryCrossentropy(from_logits=False)

    def train_step(self, data):
        x, y = data
        teacher_logits = tf.stop_gradient(self.teacher(x, training=False))
        with tf.GradientTape() as tape:
            student_logits = self.student(x, training=True)
            hard_loss = self.hard_loss_fn(y, student_logits)
            teacher_soft = tf.sigmoid(teacher_logits / self.temperature)
            student_soft = tf.sigmoid(student_logits / self.temperature)
            soft_loss = self.soft_loss_fn(teacher_soft, student_soft) * (self.temperature ** 2)
            loss = self.alpha * hard_loss + (1.0 - self.alpha) * soft_loss
        grads = tape.gradient(loss, self.student.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.student.trainable_variables))
        self.loss_tracker.update_state(loss)
        self.hard_loss_tracker.update_state(hard_loss)
        self.soft_loss_tracker.update_state(soft_loss)
        return {m.name: m.result() for m in self.metrics}


def distill_experiment(cfg: dict, exp: dict, dirs: dict[str, Path]) -> keras.Model:
    teacher_path = dirs["models"] / exp["teacher_experiment"] / "best.keras"
    if not teacher_path.exists():
        raise FileNotFoundError(f"Train teacher first: {teacher_path}")
    teacher = keras.models.load_model(teacher_path)
    teacher.trainable = False
    student = build_frame_model(exp["backbone"], int(cfg["image_size"]), bool(exp.get("highpass", False)))
    unfreeze_tail(student, int(cfg["unfreeze_last_layers"]))
    train_ds = make_train_dataset(dirs["tfrecords"], cfg, exp.get("augmentation", "domain"))
    real_count, fake_count = _counts(dirs["manifests"])
    steps = math.ceil(2 * max(real_count, fake_count) / int(cfg["batch_size"]))
    distiller = Distiller(student, teacher, exp.get("temperature", 3.0), exp.get("alpha", 0.55))
    distiller.compile(keras.optimizers.AdamW(float(cfg["finetune_learning_rate"]), weight_decay=float(cfg["weight_decay"])))
    out_dir = dirs["models"] / exp["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    distiller.fit(train_ds, epochs=int(cfg["finetune_epochs"]), steps_per_epoch=steps)
    student.save(out_dir / "best.keras")
    return student
