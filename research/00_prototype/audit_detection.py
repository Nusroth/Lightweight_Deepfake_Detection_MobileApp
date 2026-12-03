"""Reproduce the false-negative audit from saved results; never tune on test data.

Run from any directory: python prototype/audit_detection.py
Outputs are separate from all original experiment artifacts.
"""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "synthetic_dataset"
RESEARCH = ROOT.parent / "artifacts" / "full_experiments"
OUT = ROOT / "diagnostics"
LOCKED_THRESHOLD = 0.8007274222957093


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def metrics(rows, threshold, label="label", score="probability"):
    counts = Counter()
    for row in rows:
        actual = int(row[label])
        probability = float(row[score])
        if actual not in (0, 1) or not 0 <= probability <= 1:
            raise ValueError("Invalid label or probability")
        counts[(actual, int(probability >= threshold))] += 1
    tn, fp, fn, tp = (counts[x] for x in ((0, 0), (0, 1), (1, 0), (1, 1)))
    real_recall = tn / (tn + fp) if tn + fp else None
    fake_recall = tp / (tp + fn) if tp + fn else None
    return dict(n=len(rows), tn=tn, fp=fp, fn=fn, tp=tp,
                real_recall=real_recall, fake_recall=fake_recall,
                balanced_accuracy=(real_recall + fake_recall) / 2
                if real_recall is not None and fake_recall is not None else None)


def validation_threshold(rows, label="label", score="probability"):
    """Maximum balanced accuracy, then specificity; caller supplies validation only."""
    candidates = sorted({0.0, 1.0, *(float(r[score]) for r in rows)})
    return max(candidates, key=lambda t: (
        metrics(rows, t, label, score)["balanced_accuracy"],
        metrics(rows, t, label, score)["real_recall"], t))


def main():
    OUT.mkdir(exist_ok=True)
    source = RESEARCH / "celebdf" / "runs" / "winner_seed42"
    val = read_csv(source / "validation_predictions.csv")
    test = read_csv(source / "test_predictions.csv")
    target = read_csv(DATA / "baseline_results" / "original_model_val_results.csv")
    assert all(row["split"] == "val" and row["status"] == "OK" for row in target)
    target_faces = [r for r in target if r["category"] != "fully_ai_generated"]
    # Diagnostic only: never writes a deployment configuration or replaces weights.
    candidate = validation_threshold(target_faces, "actual_label", "fake_probability")
    thresholds = sorted({LOCKED_THRESHOLD, 0.5, candidate})
    threshold_report = []
    for threshold in thresholds:
        threshold_report.append(dict(
            threshold=threshold,
            target_face_validation=metrics(target_faces, threshold, "actual_label", "fake_probability"),
            target_all_validation=metrics(target, threshold, "actual_label", "fake_probability"),
            original_validation=metrics(val, threshold),
            original_test_descriptive_only=metrics(test, threshold)))

    experiments = {}
    for path in sorted(DATA.glob("*/training_history.csv")):
        rows = read_csv(path)
        eligibility = next((k for k in ("eligible_for_checkpoint", "eligible") if k in rows[0]), None)
        experiments[path.parent.name] = dict(
            epochs=len(rows), first_epoch=rows[0], last_epoch=rows[-1],
            eligible_epochs=sum(int(r[eligibility]) for r in rows) if eligibility else None)
    for name, relative in (
        ("experiment5", "experiment5_ai_detector/ufd_video_predictions.csv"),
        ("baseline", "baseline_results/original_model_val_results.csv"),
    ):
        rows = read_csv(DATA / relative)
        experiments[name] = {category: dict(
            n=len(group := [r for r in rows if r["category"] == category]),
            correct=sum(str(r["correct"]).lower() in ("true", "1") for r in group))
            for category in sorted({r["category"] for r in rows})}
    for number, directory, filename in (
        (8, "experiment8_model_comparison", "comparison_summary.json"),
        (9, "experiment9_final_test", "test_summary.json"),
    ):
        experiments[f"experiment{number}"] = json.loads((DATA / directory / filename).read_text())
    experiments["experiment6"] = read_csv(DATA / "experiment6_temporal" / "temporal_summary.csv")

    jpeg = read_csv(ROOT / "jpeg_preprocessing_comparison.csv")
    aggregation = read_csv(ROOT / "test_videos" / "aggregation_test" / "aggregation_comparison_results.csv")
    aggregation_metrics = {}
    for score in ("mean_logit", "max_probability", "mean_probability", "top2_average"):
        normalized = [dict(label=int(r["ground_truth"] == "DEEPFAKE"), probability=r[score]) for r in aggregation]
        aggregation_metrics[score] = metrics(normalized, LOCKED_THRESHOLD)

    splits = read_csv(DATA / "dataset_splits.csv")
    groups = {}
    for row in splits:
        groups.setdefault(row["group_id"], set()).add(row["split"])
    assert all(len(s) == 1 for s in groups.values()), "Group leakage"
    metadata = read_csv(DATA / "metadata.csv")
    report = dict(
        purpose="Read-only diagnosis, not a model promotion or unbiased new test evaluation",
        original_threshold=LOCKED_THRESHOLD,
        diagnostic_candidate_from_target_face_validation_only=candidate,
        threshold_comparison=threshold_report,
        experiments=experiments,
        jpeg_comparison=dict(n=len(jpeg), changed_decisions=sum(
            r["current_prediction"] != r["direct_prediction"] for r in jpeg)),
        aggregation_comparison=aggregation_metrics,
        face_audit_status=dict(Counter(r["status"] for r in read_csv(DATA / "preprocessing_audit" / "face_audit_results.csv"))),
        split_counts=dict(Counter(r["split"] for r in splits)),
        group_split_leakage=False,
        authenticity_metadata=dict(Counter(r["authenticity_verified"] for r in metadata)),
        model_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT / "models").iterdir() if p.is_file()},
        notebook_inventory={p.name: len(json.loads(p.read_text(encoding="utf-8"))["cells"])
                            for p in (ROOT.parent / "notebooks").glob("*.ipynb")},
        original_experiment_summaries={str(p.relative_to(ROOT.parent)): json.loads(p.read_text())
                                      for p in (ROOT.parent / "artifacts").rglob("final_summary.json")},
        cross_dataset_metrics=read_csv(RESEARCH / "celebdf" / "reports" / "cross_dataset" / "celeb_to_ffpp_seed_metrics.csv"),
        original_split_checks=read_csv(ROOT.parent / "artifacts" / "splits" / "validation_checks.csv"),
    )
    output = OUT / "audit_summary.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(dict(threshold_comparison=threshold_report, aggregation=aggregation_metrics), indent=2))
    print("Saved:", output)


if __name__ == "__main__":
    main()
