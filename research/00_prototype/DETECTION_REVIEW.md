# Deepfake detector investigation — 1 November 2026

The main fault is model generalization, not a reversed label or a missing sigmoid. The deployed Celeb-DF MobileNet recognizes its original manipulation distribution but misses many different manipulation types. The app compounded that problem by presenting every below-threshold score as a confident REAL result.

The software fixes below are implemented and tested. **The model's underlying fake-video recall has not been improved.** Its weights and research threshold are unchanged. No replacement among the saved experiments has sufficient evidence to promote into the app.

## Evidence reviewed

Reviewed the supplied PDF (including Table 9), the seven research notebooks' pipeline/training/evaluation code, original split/preprocessing checks, architecture and seed summaries, deployment code/checkpoint/export, benchmark results, JPEG and aggregation comparisons, face audit, and the saved results of the pilot and experiments 2–9. Read existing test results for diagnosis; did not use them to choose a new threshold or retrain on them. Did not rerun the full Colab training jobs or every historical experiment.

| Evaluation | Fake detection | What it establishes |
|---|---:|---|
| Deployed seed-42 model, original Celeb-DF test | 304/340 (89.41%) | Useful performance within its training domain |
| Same model, FF++ test | 62/560 (11.07%) | Severe failure to generalize; 498 fakes missed |
| HyperSwap validation | 0/3 | Current local face swaps are missed |
| Fully generated validation | 0/3 | The current model does not establish coverage of generated videos |
| HyperSwap held-out test, experiment 9 | 0/3 for both MobileNet and EfficientNet | Switching to the saved FF++ model is not a demonstrated solution |

The original checkpoint SHA-256 matches the archived Celeb-DF winner: `51e0997e47fa459a9177a41565a5f2b14db980eb9c6214fee3a6e65e6b67d183`. New checks reproduced PyTorch/ONNX agreement within `1e-5`. Both preprocessing implementations produce matching normalized tensors. The supplied JPEG comparison changed **0/16** binary decisions. The saved face audit reports usable crops for **60/60** local clips; successful face extraction does not by itself verify that the intended manipulated person was selected.

The PDF is older than part of the folder: it says only seed 42 completed the Celeb-DF-to-FF++ experiment, whereas `artifacts/full_experiments/celebdf/reports/cross_dataset/celeb_to_ffpp_seed_metrics.csv` contains seeds 42, 52 and 62. Their fake recalls are 11.07%, 9.29% and 11.61%. The failure persists across seeds.

## Why easy adjustments did not solve it

Recomputed these comparisons from the saved predictions. The tiny candidate threshold was selected using only the six local face-manipulation validation examples. It is diagnostic and was **not deployed**.

| Threshold | HyperSwap validation detected | Genuine Celeb-DF validation wrongly flagged |
|---|---:|---:|
| Original: 0.800727 | 0/3 | 4/78 |
| 0.5 | 0/3 | 12/78 |
| Local validation candidate: 0.0001003125 | 3/3 | 42/78 |

The lowest candidate still misses all three fully generated validation videos. These are overlapping score distributions, not simply an overly high cutoff. Three manipulated validation examples are also too few to justify a production threshold.

On the eight saved aggregation examples, replacing mean-logit aggregation with the maximum frame score increases detected fakes from 1/3 to 2/3 but increases real-video false alarms from 1/5 to 3/5. Balanced accuracy falls from 56.67% to 53.33%. High frame scores are therefore exposed as **review signals**, not substituted as a new validated decision rule.

## Existing experiments

| Experiment | Finding |
|---|---|
| Pilot head fine-tuning, 15 epochs | Training loss falls, but validation is unstable and genuine videos are frequently flagged. The saved pilot is not a validated replacement. |
| 2, mixed training, 10 epochs | Zero eligible checkpoints; generated-video validation detection remains 0/3. |
| 3, preservation/distillation, 12 epochs | Zero eligible checkpoints; local validation still detects none of the six fakes at the fixed threshold. |
| 4, partial backbone training, 6 epochs | Some HyperSwap improvement, but zero eligible checkpoints because preservation requirements fail; generated examples remain missed. |
| 5, UniversalFakeDetect | Saved results detect 0/3 swaps and 0/3 generated clips; do not promote it based on its name or paper results. |
| 6, temporal features | Descriptive motion summaries, not a validated detector. Real and manipulated motion summaries are similar; train/validation motion also differs. |
| 7, paired face-manipulation training, 8 epochs | Zero eligible checkpoints; HyperSwap validation stays 0/3. Very small learning rates and narrowly unfrozen layers are plausible constraints, not proven sole causes. |
| 8, model comparison | FF++ EfficientNet detects 1/3 HyperSwap validation examples vs MobileNet's 0/3. |
| 9, held-out evaluation | Both models detect 0/3 HyperSwap examples; the apparent validation advantage does not establish generalization. |

The local split has 14 training groups, 3 validation groups and 3 test groups, each containing related real/swap/generated examples. No group crosses splits. All 60 metadata records still say `NOT_YET_VERIFIED` for authenticity. In particular, confirm genuine source videos and visually confirm that manipulations succeeded; labels in filenames are not verification. Keep every derived or re-encoded version of a source in the same split.

## Implemented fixes

- `app.py` / `result_view.py`: removed the green “VIDEO CLASSIFIED AS REAL” assertion and the implication that the sigmoid is calibrated confidence for arbitrary videos. Added explicit authenticity-undetermined/review states, per-frame scores, crop selection, missing-face positions, model scope, and a downloadable diagnostic report.
- `detection_assessment.py`: shared interpretation for both inference paths; rejects NaN, infinity and out-of-range outputs. Insufficient facial evidence cannot become a real verdict. Limited crops, multiple faces and conflicting frame evidence trigger review messaging.
- `predict_video_onnx.py`: preserves original video scoring, adds individual scores across all usable sampled faces, validates output count and values, and creates a separate mutable YuNet detector per request to avoid concurrent-upload state races.
- `predict_video.py`: retains research outputs but now reports the same cautious assessment and rejects invalid model outputs.
- `verify_onnx.py` and `benchmark_deployment.py`: fixed callers that expected a crop list after `extract_face_crops` changed to returning four values. Verification now fails rather than merely printing a warning on numerical disagreement.
- `evaluate_experiment8.py`: records an integer candidate count instead of serializing entire face arrays into the CSV. Existing experimental evidence was preserved; this corrects future runs.
- `audit_detection.py`: reproducible audit and validation-only threshold comparison, writing separate diagnostic artifacts.
- `validate_pipeline.py`: reproduces all nine local validation predictions against the saved baseline, without loading local held-out test videos.

For compatibility, `prediction` and `binary_prediction` in inference dictionaries retain the original research REAL/DEEPFAKE decision. **Applications should display `assessment`, `explanation` and `warnings`**, as the updated Streamlit app does. `fake_probability` retains its old field name for existing consumers, but is displayed as a model score.

## Verification

- 11 regression tests passed, including real video inference, preprocessing parity, threshold boundary, invalid values, insufficient faces, separate detector instances and Streamlit result rendering.
- PyTorch/ONNX checks passed on the provided real/fake benchmark videos; maximum absolute difference was approximately `1.79e-7`.
- All nine existing local validation clips reran with identical selected frames and identical binary decisions. Details, score differences and frame-level evidence are in `diagnostics/pipeline_validation.json`.
- `manipulated_03.mp4`, formerly presented as REAL despite a high-scoring frame, is now flagged for review. Other missed fakes are **still missed by the classifier** and receive no authenticity guarantee. The genuine `real_08.mp4` still produces a false positive; the UI changes do not fix that model error.
- Original checkpoint and ONNX weights were not replaced. No new training run was performed.

## What is needed to improve detection

1. Verify source labels and manipulation success, then expand independent training and validation subjects, environments, compression levels and manipulation tools. The current 14 source groups cannot establish broad coverage. Reserve new source-disjoint test data: the current validation set has been repeatedly used across experiments, and the existing test results are now known.
2. Train and evaluate facial manipulation and fully generated video as separate coverage requirements. Include both Celeb-DF and FF++ training examples plus verified current swaps; treating generated videos as covered by a Celeb-DF face-swap classifier is unsupported by these results.
3. Run a new versioned training experiment, with validation-controlled backbone adaptation and balanced old/new data. Compare the current conservative freezing/rates against stronger adaptation, while retaining old-domain validation to measure forgetting. Measure each manipulation type and genuine false alarms separately; do not select solely by total accuracy or training loss.
4. Choose thresholds on validation for an explicitly agreed fake-recall/false-alarm trade-off. After model and thresholds are frozen, evaluate new independent test data once. Promote a checkpoint only when it improves target fake recall without unacceptable genuine-video false alarms. Export and validate its preprocessing, threshold and ONNX output together.
5. Investigate broader detector baselines under the same data protocol instead of assuming that a model name guarantees generalization. [DeepfakeBench](https://arxiv.org/abs/2307.01426) provides a standardized evaluation framework. [UniversalFakeDetect](https://arxiv.org/abs/2302.10174) studies unseen-generator generalization, but your saved experiment 5 demonstrates that published results do not establish performance on these clips.

These are next experiments, not a promise that one architecture or learning rate will solve unseen generators. The present evidence does not support shipping a newly “fixed” detector checkpoint.

## Run

From `D:\capstone\capstone C\400C`:

```powershell
python -m streamlit run prototype/app.py
python prototype/audit_detection.py
python prototype/validate_pipeline.py
python -m unittest discover -s prototype -p test_detection_regressions.py -v
python prototype/verify_onnx.py
```

No Streamlit server was started by this investigation. The project already has the required inference and Streamlit packages installed in its Python environment.
