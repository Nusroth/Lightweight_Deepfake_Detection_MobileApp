# -*- coding: utf-8 -*-
"""
Capstone C — Original-model baseline evaluation on the new pilot dataset.

Uses the existing predict_video.py preprocessing and trained best.pt checkpoint.
Does not retrain the model, modify the dataset, or change the Android app.

By design this script only allows train and val. Keep the test split untouched
until the final independent evaluation plan has been fixed.

Run:
    python baseline_evaluate.py
    python baseline_evaluate.py --split train
"""

from pathlib import Path
from collections import Counter
import argparse
import csv
import json

import torch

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
OUTPUT_DIR = DATASET_DIR / "baseline_results"
VALID_CATEGORIES = {"real", "fully_ai_generated", "face_manipulated"}


def load_rows(split):
    if not SPLITS_CSV.is_file():
        raise FileNotFoundError(f"Missing split file: {SPLITS_CSV}")

    with SPLITS_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
        all_rows = list(csv.DictReader(handle))

    required = {"group_id", "filename", "category", "label", "split", "relative_path"}
    if not all_rows or not required.issubset(all_rows[0].keys()):
        raise ValueError("dataset_splits.csv is empty or missing expected columns")

    if len(all_rows) != 60:
        raise ValueError(f"Expected 60 rows in dataset_splits.csv; found {len(all_rows)}")

    group_splits = {}
    for row in all_rows:
        group_id = row["group_id"]
        assignment = row["split"]
        if group_id in group_splits and group_splits[group_id] != assignment:
            raise ValueError(f"Related files split across sets: group {group_id}")
        group_splits[group_id] = assignment

        if row["category"] not in VALID_CATEGORIES:
            raise ValueError(f"Unexpected category: {row['category']}")
        expected_label = "0" if row["category"] == "real" else "1"
        if row["label"] != expected_label:
            raise ValueError(f"Label does not match category: {row['filename']}")

        path = (DATASET_DIR / row["relative_path"]).resolve()
        if not path.is_relative_to(DATASET_DIR.resolve()):
            raise ValueError(f"Invalid file path in CSV: {row['relative_path']}")

    rows = [row for row in all_rows if row["split"] == split]
    expected_count = 9 if split == "val" else 42
    if len(rows) != expected_count:
        raise ValueError(f"Expected {expected_count} rows for {split}, got {len(rows)}")

    return sorted(rows, key=lambda r: (int(r["group_id"]), r["category"]))


def predict_one(model, detector, row):
    video_path = DATASET_DIR / row["relative_path"]
    if not video_path.is_file():
        raise FileNotFoundError(f"Missing video: {video_path}")

    # This is the four-value extraction signature in the diagnostic
    # predict_video.py currently used for this capstone project.
    selected_faces, valid_candidates, _, _ = extract_face_crops(video_path, detector)
    if not selected_faces:
        raise RuntimeError("No usable faces selected")

    batch = torch.stack(
        [crop_to_tensor(face["crop"]) for face in selected_faces]
    ).to(DEVICE)

    with torch.no_grad():
        # EXACT original aggregation: average logits, THEN apply sigmoid.
        logits = model.backbone(batch).reshape(-1)
        fake_probability = torch.sigmoid(logits.mean()).item()
        frame_probabilities = torch.sigmoid(logits).cpu().tolist()

    predicted_label = int(fake_probability >= DECISION_THRESHOLD)
    actual_label = int(row["label"])

    return {
        "group_id": row["group_id"],
        "split": row["split"],
        "filename": row["filename"],
        "category": row["category"],
        "actual_label": actual_label,
        "predicted_label": predicted_label,
        "prediction": "DEEPFAKE" if predicted_label else "REAL",
        "correct": predicted_label == actual_label,
        "fake_probability": fake_probability,
        "decision_threshold": float(DECISION_THRESHOLD),
        "valid_faces_found": len(valid_candidates),
        "faces_used": len(selected_faces),
        "selected_frames": ",".join(str(int(face["frame_index"])) for face in selected_faces),
        "frame_fake_probabilities": json.dumps(frame_probabilities),
        "status": "OK",
        "error": "",
    }


def main():
    parser = argparse.ArgumentParser(description="Baseline evaluation using original best.pt")
    parser.add_argument(
        "--split", choices=("val", "train"), default="val",
        help="Choose 'val' (default) or 'train'. Test is intentionally withheld.",
    )
    args = parser.parse_args()
    split = args.split

    rows = load_rows(split)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_csv = OUTPUT_DIR / f"original_model_{split}_results.csv"

    print("=" * 75)
    print("CAPSTONE C — ORIGINAL MODEL BASELINE")
    print("=" * 75)
    print(f"Split: {split}")
    print(f"Number of videos: {len(rows)}")
    print(f"Device: {DEVICE}")
    print(f"Locked threshold: {DECISION_THRESHOLD:.10f}")
    print("Loading original trained model and YuNet detector...")

    model, _checkpoint = load_model()
    model.eval()
    detector = create_face_detector()

    results = []
    for index, row in enumerate(rows, start=1):
        print(f"\n[{index}/{len(rows)}] {row['filename']} ({row['category']})")
        try:
            result = predict_one(model, detector, row)
            print(
                f"  Fake score: {result['fake_probability'] * 100:.8f}% "
                f"| Prediction: {result['prediction']} "
                f"| Correct: {'YES' if result['correct'] else 'NO'} "
                f"| Faces used: {result['faces_used']}"
            )
        except Exception as exc:
            print(f"  ERROR: {exc}")
            result = {
                "group_id": row["group_id"], "split": split,
                "filename": row["filename"], "category": row["category"],
                "actual_label": int(row["label"]), "predicted_label": "",
                "prediction": "", "correct": "", "fake_probability": "",
                "decision_threshold": float(DECISION_THRESHOLD),
                "valid_faces_found": "", "faces_used": "", "selected_frames": "",
                "frame_fake_probabilities": "", "status": "ERROR", "error": str(exc),
            }
        results.append(result)

    fieldnames = [
        "group_id", "split", "filename", "category", "actual_label",
        "predicted_label", "prediction", "correct", "fake_probability",
        "decision_threshold", "valid_faces_found", "faces_used",
        "selected_frames", "frame_fake_probabilities", "status", "error",
    ]
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    good = [r for r in results if r["status"] == "OK"]
    errors = [r for r in results if r["status"] != "OK"]
    correct = sum(bool(r["correct"]) for r in good)
    tp = sum(r["actual_label"] == 1 and r["predicted_label"] == 1 for r in good)
    tn = sum(r["actual_label"] == 0 and r["predicted_label"] == 0 for r in good)
    fp = sum(r["actual_label"] == 0 and r["predicted_label"] == 1 for r in good)
    fn = sum(r["actual_label"] == 1 and r["predicted_label"] == 0 for r in good)
    positives, negatives = tp + fn, tn + fp

    print("\n" + "=" * 75)
    print("BASELINE SUMMARY")
    print("=" * 75)
    print(f"Videos completed: {len(good)}/{len(results)}")
    print(f"Errors: {len(errors)}")
    if good:
        print(f"Accuracy (processed videos): {correct}/{len(good)} ({100 * correct / len(good):.2f}%)")
    print(f"Confusion matrix: TP={tp}, TN={tn}, FP={fp}, FN={fn}")
    if positives and negatives:
        sensitivity = tp / positives
        specificity = tn / negatives
        print(f"Fake recall: {100 * sensitivity:.2f}%")
        print(f"Real specificity: {100 * specificity:.2f}%")
        print(f"Balanced accuracy: {100 * (sensitivity + specificity) / 2:.2f}%")

    for category in ("real", "fully_ai_generated", "face_manipulated"):
        subset = [r for r in good if r["category"] == category]
        n_correct = sum(r["correct"] for r in subset)
        print(f"  {category}: {n_correct}/{len(subset)} correctly classified")

    print(f"\nResults saved: {output_csv}")
    print("Reminder: This pilot split is tiny. Do not tune the model or threshold on the held-out test data.")


if __name__ == "__main__":
    main()
