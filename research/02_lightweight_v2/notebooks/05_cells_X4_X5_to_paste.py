# Cell X4 — Is the bad cross-dataset confusion matrix an imbalance problem, a threshold problem, or a model problem?
#
# Three operating points on the SAME frozen model and the SAME target test videos:
#   A  frozen   : source temperature + source-validation threshold (the honest headline number)
#   B  recal.   : temperature + threshold re-fitted on the TARGET VALIDATION split (a few labelled target
#                 videos; the target test set is never touched) -> "deployment calibration"
#   C  oracle   : EER threshold chosen on the target TEST set itself. Diagnostic upper bound only: never report
#                 it as a result.
# AUC is identical for A/B/C (thresholds cannot change ranking). If B/C fix the matrix -> threshold/calibration
# problem. If even C stays poor -> the features do not transfer (model problem; needs SBI / joint training).
from sklearn.metrics import roc_curve


def eer_threshold(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    i = int(np.nanargmin(np.abs(fpr - (1 - tpr))))
    return float(np.clip(thr[i], 0.0, 1.0))


def operating_points(src_T, src_thr, val_v, test_v):
    """val_v / test_v: target-domain video tables with columns label, logit (raw)."""
    yv, zv = val_v["label"].to_numpy(int), val_v["logit"].to_numpy(float)
    yt, zt = test_v["label"].to_numpy(int), test_v["logit"].to_numpy(float)
    T_t = fit_temperature(yv, zv)
    thr_t, _ = lock_threshold(yv, stable_sigmoid(zv / T_t))
    thr_o = eer_threshold(yt, stable_sigmoid(zt / src_T))
    points = {"A frozen source threshold": (src_T, src_thr),
              "B target-validation recalibration": (T_t, thr_t),
              "C oracle EER on test (diagnostic only)": (src_T, thr_o)}
    rows, cms = [], {}
    for name, (T, thr) in points.items():
        m = binary_metrics(yt, zt / T, thr)
        rows.append({"operating_point": name, "temperature": T, "threshold": thr,
                     **{k: m[k] for k in ["auc", "balanced_accuracy", "accuracy", "f1", "recall_real", "recall_fake",
                                          "tn", "fp", "fn", "tp"]}})
        cms[name] = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    return pd.DataFrame(rows), cms


def plot_operating_points(results, out_png):
    fig, axes = plt.subplots(len(results), 3, figsize=(15, 4.3 * len(results)), squeeze=False)
    for r, (direction, (table, cms)) in enumerate(results.items()):
        for c, (name, cm) in enumerate(cms.items()):
            ax = axes[r, c]
            norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
            ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{norm[i, j]:.0%}\n({cm[i, j]})", ha="center", va="center",
                            color="white" if norm[i, j] > 0.5 else "black", fontsize=11)
            row = table.iloc[c]
            ax.set_xticks([0, 1], ["real", "fake"])
            ax.set_yticks([0, 1], ["real", "fake"])
            ax.set(xlabel="predicted", ylabel="actual",
                   title=f"{direction}\n{name}\nbal-acc {row.balanced_accuracy:.3f} · AUC {row.auc:.3f}")
            ax.grid(False)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.show()


def plot_score_shift(src_val, tgt_test, T, thr, title, out_png):
    """Why the frozen threshold fails: the target score distribution moves relative to the source one."""
    fig, ax = plt.subplots(figsize=(9, 4.2))
    bins = np.linspace(0, 1, 41)
    for df, dom, ls in [(src_val, "source val", "-"), (tgt_test, "target test", "--")]:
        p = stable_sigmoid(df["logit"].to_numpy(float) / T)
        for lab, col in [(0, "#1f77b4"), (1, "#d62728")]:
            ax.hist(p[df["label"].to_numpy() == lab], bins=bins, density=True, histtype="step", lw=2, ls=ls,
                    color=col, label=f"{dom} — {'real' if lab == 0 else 'fake'}")
    ax.axvline(thr, color="black", ls=":", label=f"frozen threshold {thr:.3f}")
    ax.set(title=title, xlabel="calibrated P(fake) with source temperature", ylabel="density")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    plt.show()

# ======== paste as a new cell ========
# Cell X5 — Run the three operating points for every cross-dataset direction that exists
def extract_celeb(videos):
    man = pd.read_csv(CELEB_V3 / "preprocessing" / "crop_manifest.csv").assign(split="celeb")
    man = man[man.relative_path.isin(set(videos.relative_path))]
    want = set(man.crop_member_name)
    for csv_path in sorted((CELEB_V3 / "preprocessing" / "shards").glob("*_crops.csv")):
        names = set(pd.read_csv(csv_path, usecols=["crop_member_name"]).crop_member_name) & want
        names = {n for n in names if not (celeb_root / "celeb" / n).is_file()}
        if names:
            with zipfile.ZipFile(str(csv_path).replace("_crops.csv", "_crops.zip")) as zf:
                for n in names:
                    zf.extract(n, celeb_root / "celeb")
    return build_crop_map(man)

def score_videos(run_dir, videos, cmap, root):
    cfg = json.loads((Path(run_dir) / "config.json").read_text())
    model, _ = load_best(run_dir)
    frames = predict_frames(model, eval_frame_items(videos, cmap), root, cfg["image_size"], 64, BASE_CFG["num_workers"])
    return aggregate_videos(frames)

celeb_val = pd.read_csv(CELEB_V3 / "runs_standard" / "val_videos.csv")
celeb_val_map = extract_celeb(celeb_val)
jobs = []
if (RUN_ROOT / "R01" / "test_metrics.json").is_file():
    jobs.append(("FF++ → Celeb-DF", RUN_ROOT / "R01", (celeb_val, celeb_val_map), (celeb_test, celeb_map), celeb_root))
for protocol in ["standard", "strict"]:
    rd = CELEB_V3 / f"runs_{protocol}" / "R01"
    if (rd / "test_metrics.json").is_file():
        jobs.append((f"Celeb-DF ({protocol}) → FF++", rd, (DATA["val_videos"], ffpp_map),
                     (DATA["test_videos"], ffpp_map), ffpp_root))

out_dir = REPORT_ROOT / "cross_dataset"
out_dir.mkdir(parents=True, exist_ok=True)
results, tables = {}, []
for name, rd, (vv, vm), (tv, tm), root in jobs:
    saved = json.loads((rd / "test_metrics.json").read_text())
    T, thr = saved["temperature"], saved["threshold_from_validation"]
    val_scores, test_scores = score_videos(rd, vv, vm, root), score_videos(rd, tv, tm, root)
    table, cms = operating_points(T, thr, val_scores, test_scores)
    results[name] = (table, cms)
    tables.append(table.assign(direction=name))
    slug = name.replace(" ", "_").replace("→", "to").replace("(", "").replace(")", "")
    plot_score_shift(pd.read_csv(rd / "val_video_predictions.csv"), test_scores, T, thr,
                     f"{name}: source vs target score distributions", out_dir / f"score_shift_{slug}.png")
plot_operating_points(results, out_dir / "threshold_vs_model_confusion_matrices.png")
OPS = pd.concat(tables, ignore_index=True)
OPS.to_csv(out_dir / "threshold_vs_model.csv", index=False)
display(OPS[["direction", "operating_point", "auc", "balanced_accuracy", "recall_real", "recall_fake", "f1",
             "tn", "fp", "fn", "tp"]].round(3))