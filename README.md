# Lightweight DeepFake Video Detection: Cross-Dataset Generalized Mobile Application

Capstone project: a lightweight deepfake video detector (MobileNetV3-based) trained on **Celeb-DF v2** and **FaceForensics++ (FF++)**, evaluated across datasets, and deployed as an offline **Android app** that runs both models on the device.

## Android app (`android-app/DeepfakeDetectorV2`)
- On-device inference with ONNX Runtime and YuNet face detection; frames are read deterministically and 16 face crops are averaged per video.
- **Two models, one switch:**

| | Specialized (default) | Generalized |
|---|---|---|
| Trained on | Celeb-DF v2 strict split + self-blended fakes (SBI, run S02) | FaceForensics++ (run R01) |
| In-domain test AUC | 0.994 (Celeb-DF) | 0.985 (FF++) |
| Cross-dataset video AUC | 0.797 on FF++ | 0.778 on Celeb-DF |
| Model file | `assets/celebdf/deepfake_s02_sbi.onnx` | `assets/ffpp/deepfake_r01.onnx` |

To build it, open `android-app/DeepfakeDetectorV2` in Android Studio and run it on a device. The app's own README is at `android-app/DeepfakeDetectorV2/README_V2.md`.

## Research pipeline (`research/`)
| Folder | What it contains |
|---|---|
| `00_prototype/` | Early PyTorch prototype scripts: fine-tuning experiments 2–9, video prediction, ONNX export and checks, benchmarks, and the detection review (`DETECTION_REVIEW.md`) |
| `01_mobile_generalization/` | First frame-based TFRecord pipeline (Keras): setup, splits, experiments E01–E04, LiteRT export, score fusion, temporal pooling |
| `02_lightweight_v2/` | Main PyTorch pipeline: dataset EDA, splitting, Celeb-DF and FF++ full experiments, app model export. `artifacts/` holds the metrics of the final v3 runs and the app export settings |
| `03_multistream_fusion/` | Notebook 07: hand-crafted forensic streams (high-pass, noise, optical flow) fused with the CNN |
| `04_final_experiments/` | Notebooks 08–12: SBI generalization, robustness and stability, app model/video export, small vs. large backbone |

Every folder has its own `README.md` with details. The notebooks are written for Google Colab.

## Not included
- **Datasets.** Celeb-DF and FF++ cannot be redistributed. Request access from the authors:
  - Celeb-DF: https://github.com/yuezunli/celeb-deepfakeforensics
  - FaceForensics++: https://github.com/ondyari/FaceForensics
- From `02_lightweight_v2/artifacts`: the model weights (`best.pt`, `latest.pt`, `.onnx`, `.tflite`), frame-level prediction files, figures, older runs and face-crop archives. Only the metrics and settings of the final runs are included here. The app's FF++ model (`deepfake_r01.onnx`) is already in the Android app's assets.
- Test videos and frames taken from dataset or third-party videos.
