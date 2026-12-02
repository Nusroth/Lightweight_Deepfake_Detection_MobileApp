from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    average_precision_score,
)

from .training import make_eval_dataset


def collect_frame_predictions(model, record_dir: str | Path, split: str, cfg: dict) -> pd.DataFrame:
    ds = make_eval_dataset(record_dir, split, cfg, include_meta=True)
    rows: list[dict] = []
    for images, labels, meta in ds:
        logits = tf.reshape(model(images, training=False), [-1]).numpy()
        probs = 1.0 / (1.0 + np.exp(-logits))
        for i in range(len(probs)):
            rows.append({
                "video_key": meta["video_key"][i].numpy().decode("utf-8"),
                "relative_path": meta["relative_path"][i].numpy().decode("utf-8"),
                "frame_index": int(meta["frame_index"][i].numpy()),
                "label": int(labels[i].numpy()),
                "logit": float(logits[i]),
                "probability": float(probs[i]),
            })
    return pd.DataFrame(rows)


def aggregate_videos(frame_df: pd.DataFrame, max_frames: int | None = None) -> pd.DataFrame:
    df = frame_df.sort_values(["video_key", "frame_index"]).copy()
    if max_frames is not None:
        df = df.groupby("video_key", group_keys=False).head(int(max_frames))
    video_df = df.groupby("video_key", as_index=False).agg(
        label=("label", "first"),
        relative_path=("relative_path", "first"),
        video_logit=("logit", "mean"),
        frame_probability_mean=("probability", "mean"),
        frames_used=("frame_index", "count"),
    )
    video_df["video_probability"] = 1.0 / (1.0 + np.exp(-video_df["video_logit"]))
    return video_df


def choose_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    fpr, tpr, thresholds = roc_curve(y_true, scores)
    finite = np.isfinite(thresholds)
    if not finite.any():
        return 0.5
    idx = np.argmax((tpr - fpr)[finite])
    return float(thresholds[finite][idx])


def equal_error_rate(y_true: np.ndarray, scores: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, scores)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[idx] + fnr[idx]) / 2.0)


def metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    pred = (scores >= threshold).astype(int)
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "precision_fake": float(precision_score(y_true, pred, zero_division=0)),
        "recall_fake": float(recall_score(y_true, pred, pos_label=1, zero_division=0)),
        "recall_real": float(recall_score(y_true, pred, pos_label=0, zero_division=0)),
        "f1_fake": float(f1_score(y_true, pred, zero_division=0)),
        "eer": equal_error_rate(y_true, scores),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "videos": int(len(y_true)),
    }


def evaluate_experiment(model, exp_name: str, cfg: dict, dirs: dict[str, Path]) -> dict:
    val_frames = collect_frame_predictions(model, dirs["tfrecords"], "val", cfg)
    test_frames = collect_frame_predictions(model, dirs["tfrecords"], "test", cfg)
    val_videos = aggregate_videos(val_frames)
    test_videos = aggregate_videos(test_frames)
    threshold = choose_threshold(val_videos.label.to_numpy(), val_videos.video_probability.to_numpy())
    result = metrics(test_videos.label.to_numpy(), test_videos.video_probability.to_numpy(), threshold)
    result["experiment"] = exp_name
    out = dirs["results"] / exp_name
    out.mkdir(parents=True, exist_ok=True)
    val_frames.to_csv(out / "val_frame_predictions.csv", index=False)
    test_frames.to_csv(out / "test_frame_predictions.csv", index=False)
    val_videos.to_csv(out / "val_video_predictions.csv", index=False)
    test_videos.to_csv(out / "test_video_predictions.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    temporal_rows = []
    for frames in [1, 2, 4, 8, 16]:
        vd = aggregate_videos(test_frames, max_frames=frames)
        m = metrics(vd.label.to_numpy(), vd.video_probability.to_numpy(), threshold)
        m["frames_per_video"] = frames
        temporal_rows.append(m)
    pd.DataFrame(temporal_rows).to_csv(out / "temporal_ablation.csv", index=False)
    return result
