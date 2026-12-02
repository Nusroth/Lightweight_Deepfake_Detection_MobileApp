# Lightweight Cross-Dataset Deepfake Detection — Colab Pipeline

This project replaces the broken raw-float sequence TFRecords with a safer frame-based pipeline.

## Why the old pipeline failed

The old split CSVs stored temporary `/content/...` paths. A new Colab runtime did not contain those files. OpenCV returned no frames, and the preprocessing function silently created an all-zero sequence. The TFRecord writer accepted it as a valid sample. With a strongly fake-heavy dataset, every model learned to output `fake`.

## Design goals

- Celeb-DF official test split
- Paths stored relative to the extracted dataset root
- No black-frame fallback
- A video is rejected if fewer than 4 valid detected faces are available
- JPEG-compressed frames inside GZIP TFRecords
- Balanced real/fake training sampler
- Video-level metrics and validation-only threshold selection
- Cross-dataset adapters for FaceForensics++
- Mobile-ready frame detector plus temporal logit averaging
- Float32, float16, dynamic INT8, and full INT8 LiteRT exports

## Colab run order

1. `00_Setup_Audit_and_Split.ipynb`
2. `01_Build_Validated_TFRecords.ipynb`
3. `02_Audit_TFRecords.ipynb`
4. `03_Run_One_Experiment.ipynb` — run E01, then E02, E03, E04, E05 one at a time
5. `04_Cross_Dataset_Evaluation.ipynb`
6. `05_Export_LiteRT.ipynb`

## Experiments

| ID | Purpose | Deployable? |
|---|---|---|
| E01 | MobileNetV3-Small baseline with balanced sampling | Yes |
| E02 | E01 + compression, resizing, blur, noise, and color domain augmentation | Yes |
| E03 | EfficientNet-B0 teacher/reference model | No, teacher/reference |
| E04 | E02 + fixed high-pass residual fusion | Yes, benchmark latency |
| E05 | Distill E03 knowledge into MobileNetV3-Small | Yes |

The temporal experiment is produced automatically during evaluation by comparing 1, 2, 4, 8, and 16-frame mean-logit aggregation. Do not deploy an LSTM until this cheaper baseline is beaten convincingly.

## Cross-dataset protocol

- Train on Celeb-DF train
- Pick threshold only on Celeb-DF validation
- Test unchanged on FF++ c23 and c40
- Reverse direction: train on FF++ train, threshold on FF++ validation, test on official Celeb-DF test
- Report ROC-AUC, PR-AUC, balanced accuracy, real recall, fake recall, F1, EER, and confusion matrix

## FaceForensics++

FF++ is not included. Obtain it through its official repository/access process, extract it, then set the paths in notebook 04. The adapter expects the canonical `original_sequences` and `manipulated_sequences` layout.

## Important storage choice

Keep the original ~10 GB Celeb-DF ZIP in Drive. Extract it to `/content` in each Colab runtime. Store only split CSVs, compressed TFRecords, models, and reports in Drive. Do not keep another extracted copy in Drive.
