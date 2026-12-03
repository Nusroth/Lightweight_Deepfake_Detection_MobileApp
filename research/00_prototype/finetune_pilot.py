# -*- coding: utf-8 -*-
"""
Capstone C: cautious pilot fine-tuning of the existing MobileNetV3-Large.

Run from the same folder as predict_video.py:
    conda activate capstone-deepfake
    python finetune_pilot.py

Safety:
    - Never loads any rows from the held-out TEST split.
    - Never changes predict_video.py, best.pt, the 60 videos, or Android V1.
    - Uses the current face sampler, YuNet detector, crop preprocessing,
      and video-level mean-logit -> sigmoid scoring rule.
    - Trains ONLY the existing MobileNetV3 classifier head (not convolutional features).
    - Balances the binary training labels by repeating the REAL examples each epoch.
    - Selects an experimental checkpoint using validation loss, not test results.

The 42-training-video / 9-validation-video pilot is small; results are not a
reliable measure of real-world performance and do not establish improved
cross-generator or cross-dataset generalization.

IMPORTANT: The new checkpoint is for a separate Python evaluation script.
Do not replace the original best.pt or Android ONNX file with it.
"""

from __future__ import annotations

from pathlib import Path
from collections import Counter
import copy
import csv
import hashlib
import json
import random

import torch
import torch.nn.functional as F

from predict_video import (
    DEVICE,
    DECISION_THRESHOLD,
    load_model,
    create_face_detector,
    extract_face_crops,
    crop_to_tensor,
)

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "synthetic_dataset"
SPLITS_CSV = DATASET_DIR / "dataset_splits.csv"
OUTPUT_DIR = DATASET_DIR / "pilot_finetuning"
CHECKPOINT_PATH = OUTPUT_DIR / "pilot_best_val_loss.pt"
HISTORY_CSV = OUTPUT_DIR / "training_history.csv"
ORIGINAL_VALIDATION_CSV = OUTPUT_DIR / "original_validation_check.csv"
FINETUNED_VALIDATION_CSV = OUTPUT_DIR / "pilot_validation_predictions.csv"

SEED = 42
EPOCHS = 15
EARLY_STOP_PATIENCE = 5
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-3

EXPECTED_CATEGORIES = {"real": 0, "fully_ai_generated": 1, "face_manipulated": 1}
EXPECTED_COUNTS = {"train": 42, "val": 9, "test": 9}


def read_and_check_splits():
    if not SPLITS_CSV.is_file():
        raise FileNotFoundError(f"Missing split CSV: {SPLITS_CSV}")

    rows = list(csv.DictReader(SPLITS_CSV.open("r", encoding="utf-8-sig", newline="")))
    required = {"group_id", "filename", "category", "label", "split", "relative_path"}
    if len(rows) != 60 or not rows or not required.issubset(rows[0]):
        raise ValueError("Expected exactly 60 rows and standard columns in dataset_splits.csv")

    splits_by_group = {}
    seen_names = set()
    split_counts = Counter()
    for row in rows:
        group_id = str(row["group_id"]).strip()
        split = row["split"].strip()
        category = row["category"].strip()
        if category not in EXPECTED_CATEGORIES:
            raise ValueError(f"Unexpected category: {category}")
        if int(row["label"]) != EXPECTED_CATEGORIES[category]:
            raise ValueError(f"Wrong category/label pair: {row['filename']}")
        if split not in EXPECTED_COUNTS:
            raise ValueError(f"Unexpected split for {row['filename']}: {split}")
        if group_id in splits_by_group and splits_by_group[group_id] != split:
            raise ValueError(f"Data leakage: group {group_id} appears in different splits")
        splits_by_group[group_id] = split
        expected_name = {"real": "real", "fully_ai_generated": "ai", "face_manipulated": "manipulated"}[category] + f"_{int(group_id):02d}.mp4"
        if row["filename"] != expected_name:
            raise ValueError(f"Filename/group mismatch: {row['filename']} vs {expected_name}")
        if row["filename"] in seen_names:
            raise ValueError(f"Duplicate filename in split CSV: {row['filename']}")
        seen_names.add(row["filename"])
        video_path = (DATASET_DIR / row["relative_path"]).resolve()
        if not video_path.is_relative_to(DATASET_DIR.resolve()):
            raise ValueError(f"Unsafe relative path: {row['relative_path']}")
        if not video_path.is_file():
            raise FileNotFoundError(f"Video file missing: {video_path}")
        row["video_path"] = video_path
        split_counts[split] += 1
    if dict(split_counts) != EXPECTED_COUNTS:
        raise ValueError(f"Split counts incorrect: {dict(split_counts)}")
    for group_id in splits_by_group:
        matching = [r for r in rows if r["group_id"] == group_id]
        if len(matching) != 3:
            raise ValueError(f"Group {group_id} must have 3 related videos")

    return (
        sorted([r for r in rows if r["split"] == "train"], key=lambda r: (int(r["group_id"]), r["category"])),
        sorted([r for r in rows if r["split"] == "val"], key=lambda r: (int(r["group_id"]), r["category"])),
        hashlib.sha256(SPLITS_CSV.read_bytes()).hexdigest(),
    )


def extract_embeddings(rows, detector, backbone, device, split_name):
    """Cache frozen features once; train only the head afterwards."""
    dataset = []
    backbone.eval()
    for n, row in enumerate(rows, 1):
        video_path = row["video_path"]
        selected, valid, _, _ = extract_face_crops(video_path, detector)
        if not selected:
            raise RuntimeError(f"No face crops in {video_path}")
        crops = torch.stack([crop_to_tensor(face["crop"]) for face in selected]).to(device)
        with torch.no_grad():
            feats = backbone.features(crops)
            pooled = backbone.avgpool(feats)
            embedding = torch.flatten(pooled, 1)
            # Verify that this reproduces the original backbone forward.
            # The only skipped operations are inside classifier, applied later.
            if n == 1:
                direct = backbone(crops).reshape(-1)
                rebuilt = backbone.classifier(embedding).reshape(-1)
                if not torch.allclose(direct, rebuilt, atol=1e-4, rtol=1e-4):
                    raise RuntimeError("Feature cache does not reproduce original MobileNetV3 outputs. Stop: check model structure.")
        dataset.append({
            "filename": row["filename"],
            "category": row["category"],
            "label": int(row["label"]),
            "group_id": row["group_id"],
            "features": embedding.detach().cpu(),
            "faces": len(selected),
        })
        print(f"  [{split_name} {n:02d}/{len(rows)}] {row['filename']}: {len(valid)} valid faces, {len(selected)} crops")
    return dataset


def logits_for_video(classifier, example, device):
    # Exactly matches mean-logit video aggregation (before sigmoid).
    features = example["features"].to(device)
    return classifier(features).reshape(-1).mean()


def evaluate(classifier, dataset, device, threshold):
    classifier.eval()
    per_video = []
    category_totals = Counter()
    category_correct = Counter()
    losses = {0: [], 1: []}
    with torch.no_grad():
        for example in dataset:
            mean_logit = logits_for_video(classifier, example, device)
            label = example["label"]
            target = torch.tensor(float(label), device=device)
            loss = F.binary_cross_entropy_with_logits(mean_logit, target).item()
            probability = torch.sigmoid(mean_logit).item()
            prediction = int(probability >= threshold)
            category_totals[example["category"]] += 1
            category_correct[example["category"]] += int(prediction == label)
            losses[label].append(loss)
            per_video.append({
                "filename": example["filename"],
                "group_id": example["group_id"],
                "category": example["category"],
                "actual_label": label,
                "fake_probability": probability,
                "predicted_label": prediction,
                "correct": int(prediction == label),
                "faces_used": example["faces"],
            })

    tp = sum(r["actual_label"] == 1 and r["predicted_label"] == 1 for r in per_video)
    tn = sum(r["actual_label"] == 0 and r["predicted_label"] == 0 for r in per_video)
    fp = sum(r["actual_label"] == 0 and r["predicted_label"] == 1 for r in per_video)
    fn = sum(r["actual_label"] == 1 and r["predicted_label"] == 0 for r in per_video)
    acc = (tp + tn) / len(per_video)
    balanced_acc = ((tp / (tp + fn)) + (tn / (tn + fp))) / 2
    # Treat the two binary classes equally for checkpoint selection, because
    # the video counts are 3 REAL and 6 FAKE in this validation split.
    balanced_bce = (sum(losses[0]) / len(losses[0]) + sum(losses[1]) / len(losses[1])) / 2
    return {
        "validation_balanced_bce": balanced_bce,
        "accuracy": acc,
        "balanced_accuracy": balanced_acc,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "by_category": {cat: f"{category_correct[cat]}/{category_totals[cat]}" for cat in EXPECTED_CATEGORIES},
        "per_video": per_video,
    }


def save_predictions(path, results):
    columns = ["filename", "group_id", "category", "actual_label", "fake_probability", "predicted_label", "correct", "faces_used"]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(results)


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device(DEVICE)
    print("=" * 72)
    print("CAPSTONE C — EXPERIMENTAL HEAD-ONLY FINE-TUNING (PILOT)")
    print("=" * 72)
    print("Original best.pt will NOT be changed. Test videos will NOT be used.")
    print(f"Device: {device}; fixed threshold: {DECISION_THRESHOLD:.10f}")
    train_rows, val_rows, split_hash = read_and_check_splits()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Split SHA256: {split_hash}")
    print(f"Training videos: {len(train_rows)}; validation videos: {len(val_rows)}; test videos: NOT LOADED")

    model, _original_checkpoint = load_model()
    model.to(device)
    model.eval()
    backbone = model.backbone
    if not (hasattr(backbone, "features") and hasattr(backbone, "avgpool") and hasattr(backbone, "classifier")):
        raise RuntimeError("Expected torchvision MobileNetV3 backbone with features, avgpool and classifier. No training performed.")
    if not isinstance(backbone.classifier, torch.nn.Module):
        raise RuntimeError("Classifier head is not a torch.nn.Module")
    detector = create_face_detector()

    print("\nExtracting frozen MobileNetV3 features using the ORIGINAL video preprocessing...")
    train = extract_embeddings(train_rows, detector, backbone, device, "train")
    val = extract_embeddings(val_rows, detector, backbone, device, "val")
    # Conv/BN features stay fixed. Only the classifier head will train.
    for param in backbone.parameters():
        param.requires_grad = False
    for param in backbone.classifier.parameters():
        param.requires_grad = True

    baseline = evaluate(backbone.classifier, val, device, DECISION_THRESHOLD)
    print("\nORIGINAL checkpoint, same 9 validation videos:")
    print(f"  correct: {baseline['tn'] + baseline['tp']}/9; balanced accuracy: {100 * baseline['balanced_accuracy']:.2f}%")
    print(f"  per category: {baseline['by_category']}")
    save_predictions(ORIGINAL_VALIDATION_CSV, baseline["per_video"])
    if baseline["tn"] + baseline["tp"] != 2:
        raise RuntimeError(
            "Original-model validation check does not reproduce your prior 2/9 result. "
            "Stop here and inspect original_validation_check.csv before training."
        )

    optimizer = torch.optim.AdamW(
        [p for p in backbone.classifier.parameters() if p.requires_grad],
        lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
    )
    train_indices = list(range(len(train)))
    # REAL occurs 14 times and FAKE occurs 28 times: repeat the REAL videos
    # once per epoch to give 28 REAL and 28 FAKE presentations.
    real_indices = [idx for idx, item in enumerate(train) if item["label"] == 0]
    if len(real_indices) != 14:
        raise ValueError(f"Expected 14 REAL training examples, got {len(real_indices)}")
    epoch_indices = train_indices + real_indices
    history = []
    best_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    print("\nFine-tuning classifier only (frozen convolutional backbone)...")
    for epoch in range(1, EPOCHS + 1):
        backbone.classifier.train()
        order = list(epoch_indices)
        random.shuffle(order)
        total_train_loss = 0.0
        for idx in order:
            item = train[idx]
            optimizer.zero_grad(set_to_none=True)
            logit = logits_for_video(backbone.classifier, item, device)
            target = torch.tensor(float(item["label"]), device=device)
            loss = F.binary_cross_entropy_with_logits(logit, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(backbone.classifier.parameters(), max_norm=1.0)
            optimizer.step()
            total_train_loss += loss.item()

        metrics = evaluate(backbone.classifier, val, device, DECISION_THRESHOLD)
        record = {
            "epoch": epoch,
            "train_bce": total_train_loss / len(order),
            "val_balanced_bce": metrics["validation_balanced_bce"],
            "val_accuracy": metrics["accuracy"],
            "val_balanced_accuracy": metrics["balanced_accuracy"],
            "val_real_correct": metrics["by_category"]["real"],
            "val_ai_correct": metrics["by_category"]["fully_ai_generated"],
            "val_manipulated_correct": metrics["by_category"]["face_manipulated"],
        }
        history.append(record)
        print(
            f"Epoch {epoch:02d} | train BCE={record['train_bce']:.4f} | "
            f"val balanced BCE={record['val_balanced_bce']:.4f} | "
            f"val correct={metrics['tp'] + metrics['tn']}/9 | "
            f"val balanced accuracy={100 * metrics['balanced_accuracy']:.1f}% | "
            f"real={record['val_real_correct']}, AI={record['val_ai_correct']}, manipulated={record['val_manipulated_correct']}"
        )

        # Selection based ONLY on validation class-balanced BCE.
        if metrics["validation_balanced_bce"] < best_loss - 1e-5:
            best_loss = metrics["validation_balanced_bce"]
            best_epoch = epoch
            epochs_without_improvement = 0
            # Saves the wrapped model's entire state for explicit loading later.
            torch.save({
                "model_state_dict": copy.deepcopy(model.state_dict()),
                "pilot_config": {
                    "epoch": epoch,
                    "seed": SEED,
                    "head_only": True,
                    "learning_rate": LEARNING_RATE,
                    "weight_decay": WEIGHT_DECAY,
                    "threshold_unchanged": float(DECISION_THRESHOLD),
                    "training_videos": len(train),
                    "validation_videos": len(val),
                    "split_sha256": split_hash,
                    "selection_metric": "validation_binary_class_balanced_BCE",
                },
            }, CHECKPOINT_PATH)
            save_predictions(FINETUNED_VALIDATION_CSV, metrics["per_video"])
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= EARLY_STOP_PATIENCE:
            print(f"Early stopping: no improvement for {EARLY_STOP_PATIENCE} epochs")
            break

    with HISTORY_CSV.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    print("\n" + "=" * 72)
    print("PILOT COMPLETE — DO NOT REPLACE best.pt OR THE ANDROID ONNX MODEL")
    print(f"Best validation-loss epoch: {best_epoch}")
    print(f"Best validation balanced BCE: {best_loss:.5f}")
    print(f"New experimental checkpoint: {CHECKPOINT_PATH}")
    print(f"Training history: {HISTORY_CSV}")
    print(f"Original validation check: {ORIGINAL_VALIDATION_CSV}")
    print(f"Experimental validation results: {FINETUNED_VALIDATION_CSV}")
    print("The held-out test videos were NOT loaded or evaluated.")
    print("IMPORTANT: results on 9 validation videos are preliminary, not a general accuracy estimate.")
    print("=" * 72)


if __name__ == "__main__":
    main()
