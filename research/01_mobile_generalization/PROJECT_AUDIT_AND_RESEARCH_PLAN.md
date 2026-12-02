# Project Audit and Research Plan

## 1. Executive conclusion

The current model failure is deterministic, not mysterious. The existing split CSV files store absolute paths under `/content/deepfake_celebdf_runtime/data`. Those paths disappear when a new Colab runtime starts. The existing preprocessing function returns an all-zero sequence when no frame is decoded, and the TFRecord writer stores that sequence without rejecting it. The result is a fake-heavy collection of identical black clips. MobileNetV2-LSTM, EfficientNetB0-LSTM, and the dual-backbone LSTM therefore all converge to the same majority-class solution.

Do not continue the old experiment folder. Preserve it as evidence for the capstone failure analysis, then build the corrected pipeline in this package.

## 2. Failure chain in the old project

1. Notebook 00 extracts Celeb-DF under a temporary `/content/...` location.
2. The split CSV files save those temporary absolute paths.
3. Notebook 01 can run in another Colab session where the temporary extraction no longer exists.
4. OpenCV receives a missing path and decodes zero frames.
5. `read_face_sequence()` returns `np.zeros(...)` when the decoded sequence is empty.
6. `write_split_tfrecords()` serializes the zeros without a validity check.
7. The manifest still marks the video as written, while `face_count` remains zero.
8. Because fake videos are the majority, predicting fake for every sample produces deceptively high accuracy and fake recall but ROC-AUC 0.5 and real recall 0.

## 3. Corrected pipeline

```text
Celeb-DF ZIP in Drive
  -> copy ZIP to local Colab disk
  -> extract once per runtime
  -> build relative-path index
  -> preserve official Celeb-DF test list
  -> create train/validation split from non-test videos
  -> sample 8 frames uniformly per video
  -> detect and crop face with MediaPipe
  -> reject missing, blank, invalid, or low-face-count videos
  -> JPEG encode valid face frames
  -> GZIP TFRecords separated by split and class
  -> automatic manifest, failure report, and visual preview
  -> balanced real/fake frame sampler
  -> train lightweight frame detector
  -> choose threshold on source validation only
  -> aggregate frame logits to video score
  -> test within-dataset and cross-dataset
  -> export and benchmark LiteRT variants
```

The deployed application should run a face detector/tracker, classify only a few frames each second, average recent logits, and return `REAL`, `FAKE`, or `UNCERTAIN`. Do not classify every camera frame and do not deploy an LSTM unless it convincingly outperforms mean-logit aggregation.

## 4. Non-negotiable data gates

A training run may begin only after all gates pass:

- Split tables contain relative paths, never stale `/content/...` paths.
- Official Celeb-DF test videos are excluded from training and validation.
- Train, validation, and test video keys are disjoint.
- Every accepted video has at least 4 valid detected face frames.
- Every stored image has shape `224 x 224 x 3` and meaningful variance.
- No blank fallback image is ever stored.
- Both labels exist in every evaluation split.
- Preview grids show real faces and correct labels.
- Failure rates are reported separately for real and fake videos.
- Threshold selection uses validation data only.

## 5. Experiment sequence

### P00 — Forty-video pipeline pilot

**Purpose:** prove that extraction, labels, detection, cropping, TFRecord encoding, and decoding work.

**Data:** 20 real and 20 fake training videos, plus small balanced validation and test subsets.

**Pass condition:** no black records, both classes visible, at least 90% accepted videos when practical, and a tiny model can overfit the pilot.

**Action:** set `quick_debug: true` in `configs/base.yaml`, then run notebooks 00, 01, and 02.

### P01 — Full validated TFRecord rebuild

**Purpose:** create the reusable clean data layer once.

**Change:** set `quick_debug: false`, delete pilot TFRecords, rerun notebooks 00–02.

**Pass condition:** all audits pass and class-specific failure rates are not drastically different.

### E01 — MobileNetV3-Small balanced baseline

**Hypothesis:** a valid lightweight spatial baseline should learn both classes before temporal complexity is added.

**Fixed settings:** 224px faces, ImageNet weights, balanced class sampling, frozen-head stage followed by partial fine-tuning, no domain augmentation.

**Primary metrics:** video ROC-AUC, PR-AUC, balanced accuracy, real recall, fake recall.

**Pass condition:** ROC-AUC clearly above 0.5 and both class recalls materially above zero. If it cannot overfit a small sample, stop and re-audit the pipeline.

### E02 — Domain-randomized MobileNetV3-Small

**Hypothesis:** randomized JPEG compression, resize degradation, blur, noise, brightness, contrast, saturation, and small geometry changes reduce reliance on Celeb-DF-specific encoding artifacts.

**Only changed variable:** augmentation mode.

**Decision rule:** retain only if Celeb-DF validation remains acceptable and cross-dataset FF++ ROC-AUC or balanced accuracy improves.

### E03 — EfficientNet-B0 teacher/reference

**Hypothesis:** a modestly stronger backbone provides a useful accuracy ceiling and soft targets without becoming the deployed model.

**Use:** research reference and distillation teacher. Do not treat its larger size as the final mobile choice.

**Decision rule:** it must outperform or provide better calibrated logits than E02 to justify distillation.

### E04 — MobileNetV3-Small with fixed high-pass fusion

**Hypothesis:** a cheap residual branch exposes high-frequency inconsistencies and blending artifacts while preserving a single mobile backbone.

**Only changed variable:** fixed Laplacian residual fused into RGB input.

**Decision rule:** compare cross-dataset performance and actual LiteRT latency. Reject it if the gain is negligible or quantized latency becomes unsuitable.

### E05 — Teacher-student distillation

**Teacher:** E03 EfficientNet-B0.

**Student:** MobileNetV3-Small.

**Hypothesis:** soft teacher targets transfer part of the stronger model's decision structure into the small deployable student.

**Decision rule:** student should improve cross-dataset metrics over E02 without materially increasing model size or latency.

### E06 — Temporal aggregation ablation

**No retraining required.** Evaluate 1, 2, 4, 8, and 16 uniformly sampled frames per video and average logits before the sigmoid.

**Hypothesis:** inexpensive temporal evidence stabilizes predictions enough that an LSTM is unnecessary.

**Decision rule:** choose the smallest frame count near the performance plateau. Report accuracy and latency together.

### E07 — Celeb-DF to FaceForensics++ cross-dataset test

**Train:** Celeb-DF training split.

**Threshold:** Celeb-DF validation only.

**Test:** FF++ test split at c23 and c40, unchanged threshold.

**Report:** overall metrics and per-manipulation metrics for DeepFakes, Face2Face, FaceSwap, and NeuralTextures.

**Important:** do not tune augmentation or threshold on the FF++ test set.

### E08 — Reverse cross-dataset test

**Train:** FF++ training split.

**Threshold:** FF++ validation split.

**Test:** official Celeb-DF test set.

This establishes whether the improvement is symmetric or specific to one training domain.

### E09 — Leave-one-manipulation-out FF++

Train on three FF++ manipulation methods and test on the held-out fourth. Repeat four times. This is a direct unseen-manipulation generalization test.

### E10 — LiteRT deployment variants

Export and evaluate:

1. Float32 baseline.
2. Float16 weights.
3. Dynamic-range quantization.
4. Full integer INT8 with a representative validation sample.

Measure model size, output agreement with TensorFlow, video ROC-AUC after conversion, CPU latency, and peak memory on the target phone.

## 6. Advanced generalization experiments after the core pipeline is stable

### A01 — Same-source real/fake pairing

Construct batches containing an original source and its manipulated counterpart whenever the dataset provides that relationship. This reduces shortcuts based on identity, background, camera, and source quality. FF++ is especially suitable because manipulated videos map to source sequences.

### A02 — Self-Blended Images

Generate pseudo-fakes from real face images by warping, transforming, and blending a face region back into the source. Add SBI as a controlled fraction of fake training examples. Compare it against E02 using exactly the same backbone and training budget.

### A03 — Augmentation consistency

Produce two independent degraded views of the same face and penalize prediction disagreement in addition to binary classification loss. Use a small consistency weight first.

### A04 — Temporal behavior model

Only after E06, test a lightweight temporal head such as a 1D temporal convolution or small GRU over frame embeddings. Compare against mean-logit aggregation under equal frame count and device latency constraints.

## 7. Evaluation protocol

All headline results must be video-level. Store frame-level outputs for debugging, then aggregate logits by video.

Required metrics:

- ROC-AUC.
- PR-AUC.
- Balanced accuracy.
- Real recall / specificity.
- Fake recall / sensitivity.
- Precision.
- F1 score.
- Equal error rate.
- Confusion matrix.
- Calibration plot or Brier score when possible.

Also report:

- Accepted/failed video counts by class and dataset.
- Face detection success rate.
- Number of frames used per video.
- Model parameters and file size.
- Colab training time.
- Target-device latency and memory.

Accuracy alone is not acceptable because an all-fake classifier can appear strong on a fake-heavy dataset.

## 8. Recommended capstone claims

A defensible contribution is not “the highest Celeb-DF accuracy.” A stronger capstone story is:

1. A failure-safe preprocessing pipeline that prevents silent black-frame training.
2. A controlled lightweight baseline and generalization ablations.
3. Honest Celeb-DF <-> FF++ cross-dataset evaluation.
4. A teacher-student or frequency-aware improvement that increases unseen-domain performance.
5. A mobile deployment with measured size, latency, and accuracy trade-offs.

## 9. Research basis

Use these works as the methodological foundation:

- Celeb-DF: Li et al., CVPR 2020.
- FaceForensics++: Rössler et al., ICCV 2019.
- Face X-Ray for general blending-boundary cues: Li et al., CVPR 2020.
- Self-Blended Images: Shiohara and Yamasaki, CVPR 2022.
- RealForensics: Haliassos et al., CVPR 2022.
- LipForensics: Haliassos et al., CVPR 2021.
- DeepfakeBench for standardized pipelines and evaluation: Yan et al., NeurIPS 2023 Datasets and Benchmarks.
- MobileNetV3 for mobile-efficient architecture design: Howard et al., ICCV 2019.
- MediaPipe Face Detection / BlazeFace for lightweight face localization.
- LiteRT post-training quantization documentation for mobile conversion.

## 10. Colab storage strategy

Keep the original Celeb-DF ZIP in Drive and extract to local `/content` at the beginning of a runtime. Keep only relative split tables, compressed TFRecords, manifests, models, and results in Drive. This avoids stale paths and avoids storing a second full extracted dataset in Drive.

FaceForensics++ is not currently present in the connected Drive. Obtain it through the dataset's official access process. For Colab, download/extract only the compression and manipulation subsets required for the current experiment, or use temporary cloud storage with adequate capacity.
