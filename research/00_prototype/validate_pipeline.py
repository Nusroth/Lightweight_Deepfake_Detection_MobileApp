"""Rerun the nine existing validation videos, keeping the held-out test untouched."""
from collections import Counter
import csv
import json
from pathlib import Path

from predict_video_onnx import predict_video_onnx

ROOT = Path(__file__).resolve().parent


def main():
    data = ROOT / "synthetic_dataset"
    with (data / "dataset_splits.csv").open(newline="", encoding="utf-8-sig") as stream:
        rows = [r for r in csv.DictReader(stream) if r["split"] == "val"]
    with (data / "baseline_results" / "original_model_val_results.csv").open(newline="", encoding="utf-8-sig") as stream:
        baseline = {r["filename"]: r for r in csv.DictReader(stream)}
    results = []
    for row in rows:
        result = predict_video_onnx(data / row["relative_path"])
        old = baseline[row["filename"]]
        difference = abs(result["fake_probability"] - float(old["fake_probability"]))
        if difference >= 1e-5:
            raise AssertionError(f"Unexpected score drift: {row['filename']}: {difference}")
        expected_frames = [int(x) for x in old["selected_frames"].split(",")]
        if result["frame_indices"] != expected_frames:
            raise AssertionError(f"Frame selection changed: {row['filename']}")
        result.update(category=row["category"], label=int(row["label"]), baseline_difference=difference)
        results.append(result)
        print(row["filename"], result["fake_probability"], result["assessment"], flush=True)
    report = dict(
        evaluation="Existing validation only; no new generalization claim",
        n=len(results),
        max_probability_difference=max(r["baseline_difference"] for r in results),
        binary_decisions_unchanged=all(r["prediction"] == baseline[r["video"]]["prediction"] for r in results),
        assessments=dict(Counter(r["assessment"] for r in results)),
        results=results,
    )
    output = ROOT / "diagnostics" / "pipeline_validation.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("Saved:", output)


if __name__ == "__main__":
    main()
