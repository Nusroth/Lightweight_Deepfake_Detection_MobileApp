
# Capstone C - Experiment 6
# Temporal video feature extraction
# No training. No test videos. Original model unchanged.

from pathlib import Path
from collections import Counter
import csv

import cv2
import numpy as np

from prepare_experiment5 import (
    verify_locked_splits,
    GROUPS,
    CATEGORIES,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "synthetic_dataset"
OUT = DATA / "experiment6_temporal"

FEATURE_CSV = OUT / "temporal_features.csv"
SUMMARY_CSV = OUT / "temporal_summary.csv"

NUM_FRAMES = 16
SAMPLE_FPS = 8.0
IMAGE_SIZE = 160

FEATURE_NAMES = [
    "flow_mean",
    "flow_std",
    "flow_acceleration",
    "pixel_change_mean",
    "pixel_change_std",
    "brightness_std",
    "edge_change_mean",
]


def read_video_window(path):
    cap = cv2.VideoCapture(str(path))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if not (np.isfinite(fps) and 8 <= fps <= 120):
            raise RuntimeError(
                f"Invalid FPS: {path}: {fps}"
            )

        span = (NUM_FRAMES - 1) * fps / SAMPLE_FPS

        if total <= span + 2:
            raise RuntimeError(
                f"Video too short: {path}"
            )

        start = max(
            0, int((total - 1 - span) // 2)
        )

        targets = [
            start + round(i * fps / SAMPLE_FPS)
            for i in range(NUM_FRAMES)
        ]

        if len(set(targets)) != NUM_FRAMES:
            raise RuntimeError(
                f"Duplicate frame indices: {path}"
            )

        cap.set(cv2.CAP_PROP_POS_FRAMES, start)

        needed = set(targets)
        selected = {}

        for index in range(start, targets[-1] + 1):
            ok, frame = cap.read()

            if not ok or frame is None:
                raise RuntimeError(
                    f"Cannot decode frame {index}: {path}"
                )

            if index not in needed:
                continue

            height, width = frame.shape[:2]
            side = min(height, width)

            x = (width - side) // 2
            y = (height - side) // 2

            frame = frame[
                y:y + side,
                x:x + side,
            ]

            frame = cv2.resize(
                frame,
                (IMAGE_SIZE, IMAGE_SIZE),
                interpolation=cv2.INTER_AREA,
            )

            gray = cv2.cvtColor(
                frame, cv2.COLOR_BGR2GRAY
            )

            selected[index] = gray

        if len(selected) != NUM_FRAMES:
            raise RuntimeError(
                f"Expected 16 frames: {path}"
            )

        frames = np.stack([
            selected[i] for i in targets
        ])

        return frames, fps

    finally:
        cap.release()


def get_temporal_features(video_path):
    frames, fps = read_video_window(video_path)

    flow_magnitudes = []
    flow_fields = []
    pixel_changes = []

    brightness = [
        float(frame.mean()) / 255.0
        for frame in frames
    ]

    edge_energy = [
        float(
            np.abs(
                cv2.Laplacian(frame, cv2.CV_32F)
            ).mean()
        )
        for frame in frames
    ]

    for previous, current in zip(
        frames[:-1], frames[1:]
    ):
        flow = cv2.calcOpticalFlowFarneback(
            previous,
            current,
            None,
            0.5,
            2,
            15,
            2,
            5,
            1.2,
            0,
        )

        magnitude = np.linalg.norm(
            flow, axis=2
        )

        flow_magnitudes.append(
            float(magnitude.mean())
        )

        pixel_change = np.abs(
            current.astype(np.float32)
            - previous.astype(np.float32)
        ).mean() / 255.0

        pixel_changes.append(
            float(pixel_change)
        )

        flow_fields.append(flow)

    acceleration = []

    for previous, current in zip(
        flow_fields[:-1], flow_fields[1:]
    ):
        change = current - previous

        acceleration.append(
            float(
                np.linalg.norm(
                    change, axis=2
                ).mean()
            )
        )

    flow_magnitudes = np.array(
        flow_magnitudes
    )

    pixel_changes = np.array(
        pixel_changes
    )

    result = {
        "flow_mean": float(
            flow_magnitudes.mean()
        ),
        "flow_std": float(
            flow_magnitudes.std()
        ),
        "flow_acceleration": float(
            np.mean(acceleration)
        ),
        "pixel_change_mean": float(
            pixel_changes.mean()
        ),
        "pixel_change_std": float(
            pixel_changes.std()
        ),
        "brightness_std": float(
            np.std(brightness)
        ),
        "edge_change_mean": float(
            np.abs(
                np.diff(edge_energy)
            ).mean()
        ),
    }

    if not all(
        np.isfinite(value)
        for value in result.values()
    ):
        raise RuntimeError(
            f"Invalid temporal features: {video_path}"
        )

    return result, fps


def save_csv(path, rows, columns):
    with path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=columns
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    split_hash = verify_locked_splits()

    # Never overwrite a previous experiment.
    if FEATURE_CSV.exists():
        raise FileExistsError(
            f"Existing results: {FEATURE_CSV}"
        )

    manifest = (
        DATA / "experiment5_ai_detector"
        / "frame_manifest.csv"
    )

    if not manifest.is_file():
        raise FileNotFoundError(manifest)

    OUT.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("CAPSTONE C - EXPERIMENT 6")
    print("TEMPORAL VIDEO FEATURE EXTRACTION")
    print("=" * 65)
    print("Training: DISABLED")
    print("Test videos: NOT LOADED")
    print("Original model: UNCHANGED")

    rows = []

    for split in ("train", "val"):
        for category, (
            folder, prefix, label
        ) in CATEGORIES.items():

            for group_id in sorted(GROUPS[split]):
                filename = (
                    f"{prefix}_{group_id:02d}.mp4"
                )

                video = (
                    DATA / folder / filename
                )

                if not video.is_file():
                    raise FileNotFoundError(video)

                features, fps = (
                    get_temporal_features(video)
                )

                rows.append({
                    "split": split,
                    "category": category,
                    "label": label,
                    "group_id": group_id,
                    "video": filename,
                    # Audit metadata only.
                    # Do not use FPS as model input.
                    "source_fps_audit_only": fps,
                    **features,
                })

                print(
                    f"[{split}] {filename}"
                    f" | flow={features['flow_mean']:.4f}"
                    f" | change={features['pixel_change_mean']:.4f}"
                )

    if len(rows) != 51:
        raise RuntimeError(
            f"Expected 51 videos, found {len(rows)}"
        )

    counts = Counter(
        (r["split"], r["category"])
        for r in rows
    )

    for split, expected in (
        ("train", 14),
        ("val", 3),
    ):
        for category in CATEGORIES:
            if counts[(split, category)] != expected:
                raise RuntimeError(
                    f"Unexpected count for {split}/{category}"
                )

    columns = [
        "split",
        "category",
        "label",
        "group_id",
        "video",
        "source_fps_audit_only",
        *FEATURE_NAMES,
    ]

    save_csv(FEATURE_CSV, rows, columns)

    summary = []

    for split in ("train", "val"):
        for category in CATEGORIES:
            subset = [
                r for r in rows
                if r["split"] == split
                and r["category"] == category
            ]

            entry = {
                "split": split,
                "category": category,
                "video_count": len(subset),
            }

            for feature in FEATURE_NAMES:
                values = [
                    r[feature]
                    for r in subset
                ]

                entry[feature + "_mean"] = float(
                    np.mean(values)
                )

            summary.append(entry)

    save_csv(
        SUMMARY_CSV,
        summary,
        list(summary[0].keys()),
    )

    (OUT / "split_sha256.txt").write_text(
        split_hash + "\n",
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("EXPERIMENT 6 EXTRACTION COMPLETE")
    print("=" * 65)
    print("Training videos: 42")
    print("Validation videos: 9")
    print("Total videos processed: 51")
    print("Test videos: NOT LOADED")
    print("Features:", FEATURE_CSV)
    print("Summary:", SUMMARY_CSV)
    print("Original best.pt unchanged.")


if __name__ == "__main__":
    main()
