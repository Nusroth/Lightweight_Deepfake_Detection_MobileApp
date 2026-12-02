# deepfake_multistream_v4 — multi-stream extension (notebook 07)

Adds hand-crafted forensic streams to the existing MobileNetV3 detector and tests whether they help,
especially **FF++ → Celeb-DF** (cross-dataset AUC ≈ 0.78 today).

**The existing project is not modified.** `deepfake_lightweight_v2/` (splits, crops, checkpoints, reports) is only read.
Cell 3 fingerprints those files and Cell 12 confirms they are unchanged. All outputs land in this folder.

## Streams
| Stream | Signal | Source |
|---|---|---|
| RGB CNN | frozen R01 models (Celeb-DF strict / FF++), no retraining | cached crops |
| High-pass | SRM residuals (2nd-order, KB 3×3, KV 5×5), Laplacian, Sobel/Canny at the face boundary | cached crops |
| Noise + FFT | local noise level & consistency, chroma noise, radial spectrum (slope, HF share, upsampling peaks) | cached crops |
| Temporal | frame-to-frame jumps of the high-pass / noise statistics over 16 frames | cached crops |
| Optical flow | Farnebäck on aligned (t, t+1) pairs: motion the head does not explain, warp error | raw videos (optional) |

Face regions (inner face, boundary ring, background) come from the YuNet landmarks already stored with each crop.

## Protocol
Streams are fitted on **source train** (identity-grouped CV), fusion weights + threshold on **source validation**,
the **target test** set is scored once. ΔAUC vs the CNN uses a paired bootstrap (same resampled videos).
Two fusions are reported: *stacked* (logistic regression on source val) and *equal weight* (z-scored average).
For FF++ → Celeb-DF a diagnostic row re-learns the weights on labelled Celeb-DF validation (marked \*, not zero-shot).

## Run (Colab)
1. Open `07_MultiStream_Forensic_Fusion.ipynb`, GPU runtime optional (only Cell 7 uses it).
2. Cells 1–4, then **Cell 5** (Stage 1, ~20–40 min with `QUICK=True`; rerun until it prints the feature tables).
3. **Cell 6** optical flow is optional and time-boxed (`FLOW["enabled"] = False` to skip; ~1 h with QUICK).
4. Cells 7–12. Results: `results/SUMMARY.md`, `results/multistream_results.csv`; figures in `figures/`
   (`headline_auc.png`, `delta_auc_forest.png`, `roc_streams.png`, `stream_gallery.png`, ...).

Every stage is resumable (per-shard / per-chunk CSVs). If a worker pool ever shows no progress for 10+ minutes,
set `WORKERS = 1` in Cell 2 and rerun.

Tested end-to-end on a synthetic mini-project (stub CNN, fake shards and videos); not yet run on the real data.
