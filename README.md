# Lightweight DeepFake Video Detection: Cross-Dataset Generalized Mobile Application

This is our capstone project. We built a small deepfake video detector that runs fully offline on an Android phone. The models are trained on **Celeb-DF v2** and **FaceForensics++ (FF++)**. We tested how well a model trained on one dataset works on the other, because a model that only works on its own dataset is not much use in real life.

The repo has the whole project: the research notebooks, trained weights, results, and the Android app.

## Results

Video-level AUC on the test sets. Temperature and threshold were chosen on the validation set, and each test set was scored once.

| Model | Trained on | Same-dataset test AUC | Cross-dataset test AUC |
|---|---|---|---|
| R01 (Celeb-DF) | Celeb-DF v2, strict split | 0.997 | 0.623 on FF++ |
| **S02 (Celeb-DF + self-blended fakes)** | Celeb-DF v2 + SBI | **0.994** | **0.797** on FF++ |
| R01 (FF++) | FaceForensics++ | 0.985 | 0.787 on Celeb-DF |

What we learned:
- **Cross-dataset is the hard part.** Every model is close to perfect on its own dataset and drops a lot on the other one.
- **Self-blended images (SBI) helped the most.** Adding self-blended fakes to the Celeb-DF training raised the FF++ AUC from 0.623 to 0.797 and cost only 0.003 AUC on Celeb-DF. This model (S02) is the default in the app.
- **Compression matters less for the Celeb-DF model.** With WhatsApp-like compression (half resolution + JPEG q50), the Celeb-DF model's AUC moved from 0.997 to 0.995. The FF++ model dropped from 0.984 to 0.960 (notebook 09).
- The model is small enough for a phone: MobileNetV3 backbone, about 16 MB as ONNX.

Full tables with 95% confidence intervals are in `research/04_final_experiments/08_sbi/SUMMARY.md` and `research/04_final_experiments/09_robustness/SUMMARY.md`.

## Android app

`android-app/DeepfakeDetectorV2` is the final app.

- Runs fully offline with ONNX Runtime. The video never leaves the phone.
- Finds the face in each frame with YuNet, aligns it the same way as in training, and scores 16 frames per video.
- Gives a "Likely real" / "Likely deepfake" result with a confidence score, plus a per-frame chart. Tap a frame to jump to it in the video.
- Has a switch between two models:
  - **Specialized** (default): S02, trained on Celeb-DF + self-blended fakes
  - **Generalized**: R01, trained on FF++
- The same video always gives the same result. Frames are read by exact index, not by timestamp.

**To build it:** open `android-app/DeepfakeDetectorV2` in Android Studio, sync Gradle and run it on a phone with Android 9 (API 28) or newer. Both models are already in `app/src/main/assets/`. More details are in the app's own [README](android-app/DeepfakeDetectorV2/README_V2.md).

## Repository structure

```
android-app/
└── DeepfakeDetectorV2/          Final Android app (Kotlin), both models included
research/
├── 00_prototype/                First PyTorch prototype: fine-tuning experiments, ONNX export, benchmarks
├── 01_mobile_generalization/    First pipeline (Keras + TFRecords): experiments E01–E04, LiteRT export
├── 02_lightweight_v2/           Main PyTorch pipeline: EDA, splits, Celeb-DF and FF++ experiments, app export
│   └── artifacts/               Metrics, best.pt weights and app exports of the final runs
├── 03_multistream_fusion/       Notebook 07: CNN + hand-made forensic features (high-pass, noise, optical flow)
└── 04_final_experiments/        Notebooks 08–12: SBI, robustness, app export, small vs. large backbone
```

Each research folder has its own README.

## Running the notebooks

The notebooks are written for **Google Colab** with Google Drive.

1. Get the datasets (links below) and put them in your Google Drive.
2. Open a notebook in Colab and change the dataset paths in the first cells to match your Drive.
3. Run the notebooks in number order. In `02_lightweight_v2`, for example, go from `00_Dataset_EDA` to `06_Export_App_Model`.

A GPU runtime is needed for training. Evaluation and export run fine on CPU.

## Model weights

| What | Where |
|---|---|
| App models (ONNX) | `android-app/DeepfakeDetectorV2/app/src/main/assets/` |
| Final Celeb-DF and FF++ runs (`best.pt`) | `research/02_lightweight_v2/artifacts/full_experiments/` |
| SBI models (S01, S02) | `research/04_final_experiments/08_sbi/` |
| ONNX / TFLite exports | `research/02_lightweight_v2/artifacts/exports/` and `research/04_final_experiments/11_export_S02/` |

## Datasets

The datasets are **not** in this repo. Their licences don't allow sharing them. You can request access from the authors:
- Celeb-DF v2: https://github.com/yuezunli/celeb-deepfakeforensics
- FaceForensics++: https://github.com/ondyari/FaceForensics

Also left out: training resume checkpoints (`latest.pt`) from `02_lightweight_v2`, older runs, face-crop archives and test videos.

## Limitations

- Cross-dataset AUC is still around 0.79, so the app can be wrong on new kinds of deepfakes it never saw in training.
- The models only look at faces, so videos without a clear face can't be checked.
- Results get worse on very dark, blurry or heavily compressed videos.
- The app shows a probability, not proof. It is meant as a helper, not a final judge.
