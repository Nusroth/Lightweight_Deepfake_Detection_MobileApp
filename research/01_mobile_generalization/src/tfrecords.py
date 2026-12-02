from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tqdm.auto import tqdm

from .face_pipeline import MediaPipeFaceCropper, extract_video_faces


def _bytes(value: bytes) -> tf.train.Feature:
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))


def _int(value: int) -> tf.train.Feature:
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[int(value)]))


def _float(value: float) -> tf.train.Feature:
    return tf.train.Feature(float_list=tf.train.FloatList(value=[float(value)]))


def serialize_frame(
    jpeg_bytes: bytes,
    label: int,
    video_key: str,
    relative_path: str,
    frame_index: int,
    detection_score: float,
    dataset: str,
) -> bytes:
    features = {
        "image_jpeg": _bytes(jpeg_bytes),
        "label": _int(label),
        "video_key": _bytes(video_key.encode("utf-8")),
        "relative_path": _bytes(relative_path.encode("utf-8")),
        "frame_index": _int(frame_index),
        "detection_score": _float(detection_score),
        "dataset": _bytes(dataset.encode("utf-8")),
    }
    return tf.train.Example(features=tf.train.Features(feature=features)).SerializeToString()


def encode_jpeg(rgb: np.ndarray, quality: int) -> bytes:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return encoded.tobytes()


class ShardWriter:
    def __init__(self, out_dir: Path, prefix: str, records_per_shard: int):
        self.out_dir = out_dir
        self.prefix = prefix
        self.records_per_shard = int(records_per_shard)
        self.count = 0
        self.shard_index = -1
        self.writer: tf.io.TFRecordWriter | None = None
        self.paths: list[str] = []

    def _rotate(self) -> None:
        if self.writer is not None:
            self.writer.close()
        self.shard_index += 1
        path = self.out_dir / f"{self.prefix}-{self.shard_index:03d}.tfrecord"
        self.writer = tf.io.TFRecordWriter(str(path), options="GZIP")
        self.paths.append(str(path))

    def write(self, record: bytes) -> str:
        if self.writer is None or self.count % self.records_per_shard == 0:
            self._rotate()
        assert self.writer is not None
        self.writer.write(record)
        self.count += 1
        return self.paths[-1]

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
            self.writer = None


def clear_matching_records(out_dir: Path, split_name: str) -> None:
    for path in out_dir.glob(f"{split_name}_*.tfrecord"):
        path.unlink()


def build_split_records(
    split_df: pd.DataFrame,
    split_name: str,
    dataset_root: str | Path,
    out_dir: str | Path,
    manifest_dir: str | Path,
    preview_dir: str | Path,
    cfg: dict,
) -> pd.DataFrame:
    dataset_root = Path(dataset_root)
    out_dir = Path(out_dir)
    manifest_dir = Path(manifest_dir)
    preview_dir = Path(preview_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)
    clear_matching_records(out_dir, split_name)

    writers = {
        0: ShardWriter(out_dir, f"{split_name}_real", cfg["records_per_shard"]),
        1: ShardWriter(out_dir, f"{split_name}_fake", cfg["records_per_shard"]),
    }
    rows: list[dict] = []
    failures: list[dict] = []
    preview_images: list[np.ndarray] = []

    with MediaPipeFaceCropper(
        cfg["mediapipe_model"],
        min_confidence=0.5,
        margin=cfg["face_margin"],
    ) as cropper:
        for _, row in tqdm(split_df.iterrows(), total=len(split_df), desc=f"Extract {split_name}"):
            video_path = dataset_root / row["relative_path"]
            if not video_path.exists():
                failures.append({**row.to_dict(), "reason": "missing_video"})
                continue
            faces = extract_video_faces(
                video_path,
                cropper,
                int(cfg["frames_per_video"]),
                int(cfg["image_size"]),
            )
            if len(faces) < int(cfg["min_valid_frames"]):
                failures.append({
                    **row.to_dict(),
                    "reason": "insufficient_valid_faces",
                    "valid_faces": len(faces),
                })
                continue
            for face in faces:
                jpeg = encode_jpeg(face.rgb, int(cfg["jpeg_quality"]))
                record = serialize_frame(
                    jpeg,
                    int(row["label"]),
                    str(row["video_key"]),
                    str(row["relative_path"]),
                    int(face.frame_index),
                    float(face.detection_score),
                    str(row.get("dataset", "unknown")),
                )
                shard_path = writers[int(row["label"])].write(record)
                rows.append({
                    "split": split_name,
                    "video_key": row["video_key"],
                    "relative_path": row["relative_path"],
                    "label": int(row["label"]),
                    "label_name": row["label_name"],
                    "frame_index": int(face.frame_index),
                    "detection_score": float(face.detection_score),
                    "pixel_mean": float(face.rgb.mean()),
                    "pixel_std": float(face.rgb.std()),
                    "jpeg_bytes": len(jpeg),
                    "shard_path": shard_path,
                })
                if len(preview_images) < 32:
                    preview_images.append(face.rgb)

    for writer in writers.values():
        writer.close()

    manifest = pd.DataFrame(rows)
    failure_df = pd.DataFrame(failures)
    manifest.to_csv(manifest_dir / f"{split_name}_frames.csv", index=False)
    failure_df.to_csv(manifest_dir / f"{split_name}_failures.csv", index=False)
    summary = {
        "split": split_name,
        "input_videos": int(len(split_df)),
        "accepted_videos": int(manifest["video_key"].nunique()) if not manifest.empty else 0,
        "written_frames": int(len(manifest)),
        "failed_videos": int(len(failure_df)),
        "real_frames": int((manifest["label"] == 0).sum()) if not manifest.empty else 0,
        "fake_frames": int((manifest["label"] == 1).sum()) if not manifest.empty else 0,
        "minimum_pixel_std": float(manifest["pixel_std"].min()) if not manifest.empty else 0.0,
        "shards": {str(k): v.paths for k, v in writers.items()},
    }
    (manifest_dir / f"{split_name}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _save_preview(preview_images, preview_dir / f"{split_name}_preview.jpg")
    if manifest.empty:
        raise RuntimeError(f"No valid frames were written for {split_name}")
    if float(manifest["pixel_std"].min()) <= 2.0:
        raise RuntimeError(f"Blank or nearly constant frame detected in {split_name}")
    return manifest


def _save_preview(images: list[np.ndarray], output_path: Path) -> None:
    if not images:
        return
    tile = 224
    cols = 4
    rows = int(np.ceil(len(images) / cols))
    canvas = np.zeros((rows * tile, cols * tile, 3), dtype=np.uint8)
    for i, image in enumerate(images):
        r, c = divmod(i, cols)
        resized = cv2.resize(image, (tile, tile))
        canvas[r * tile:(r + 1) * tile, c * tile:(c + 1) * tile] = resized
    cv2.imwrite(str(output_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


FEATURE_SPEC = {
    "image_jpeg": tf.io.FixedLenFeature([], tf.string),
    "label": tf.io.FixedLenFeature([], tf.int64),
    "video_key": tf.io.FixedLenFeature([], tf.string),
    "relative_path": tf.io.FixedLenFeature([], tf.string),
    "frame_index": tf.io.FixedLenFeature([], tf.int64),
    "detection_score": tf.io.FixedLenFeature([], tf.float32),
    "dataset": tf.io.FixedLenFeature([], tf.string),
}


def parse_record(serialized: tf.Tensor, image_size: int):
    ex = tf.io.parse_single_example(serialized, FEATURE_SPEC)
    image = tf.io.decode_jpeg(ex["image_jpeg"], channels=3)
    image = tf.image.resize(image, [image_size, image_size], antialias=True)
    image = tf.cast(image, tf.float32)
    label = tf.cast(ex["label"], tf.float32)
    meta = {
        "video_key": ex["video_key"],
        "relative_path": ex["relative_path"],
        "frame_index": ex["frame_index"],
        "dataset": ex["dataset"],
    }
    return image, label, meta


def list_record_files(record_dir: str | Path, split: str, label_name: str | None = None) -> list[str]:
    record_dir = Path(record_dir)
    pattern = f"{split}_{label_name}-*.tfrecord" if label_name else f"{split}_*-*.tfrecord"
    return sorted(str(p) for p in record_dir.glob(pattern))


def raw_dataset(files: Iterable[str], image_size: int, deterministic: bool = True):
    files = list(files)
    if not files:
        raise FileNotFoundError("No TFRecord files matched")
    ds = tf.data.TFRecordDataset(files, compression_type="GZIP", num_parallel_reads=tf.data.AUTOTUNE)
    options = tf.data.Options()
    options.experimental_deterministic = deterministic
    ds = ds.with_options(options)
    return ds.map(lambda x: parse_record(x, image_size), num_parallel_calls=tf.data.AUTOTUNE)
