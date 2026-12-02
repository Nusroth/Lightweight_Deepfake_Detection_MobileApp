# Deepfake Detector V2 (Android)

A cleaner, more reliable version of the on-device app. The original project in
`deepfake Detection App/DeepfakeDetector` is unchanged; V2 installs beside it
(application id `com.example.deepfakedetector.v2`).

## What was wrong in the previous build

| Symptom | Cause | Fix in V2 |
| --- | --- | --- |
| Many videos ended as "review required" | The bundle exported on 23 Nov came from the **FF++** run (`source_run: ffpp_v3/runs/R01`, threshold 0.433). On Celeb-DF-style and real-world clips that model only reaches AUC ≈ 0.78, so scores pile up in the uncertain band. | Ships the **Celeb-DF strict R01** bundle exported on 22 Nov (test AUC 0.997, T = 0.675, threshold 0.27). Verdict is real/fake with a confidence score; a low-confidence note replaces the separate "review" verdict. |
| A video classified correctly, then wrongly on the next run | Frames were fetched by timestamp with `OPTION_CLOSEST`, which can return a different frame between runs, and only 4 crops were averaged, so one changed frame could flip the verdict. | Frames are read by **exact frame index** (`getFrameAtIndex`), 16 frames are averaged, and every step is deterministic: the same video always gives the same frames, crops, scores and verdict. |
| Preprocessing differed from training | v2 used a 1.5× box, 224 px, no alignment and normalisation in the app. | Exact v3 preprocessing: YuNet face + landmarks → eyes levelled → square 1.3× crop → 256 px RGB 0..255 (normalisation is inside the model). All values are read from `app_preprocessing.json`. |

On the bundle's own 20 reference videos, V2's decision rule gets 19 right.

## Two models, one switch

A toggle under the header picks the detector. Analysis restarts on the current video when it changes,
and the choice is remembered.

| | Specialist · Celeb-DF + self-blended (default) | Generalist · FF++ → Celeb-DF |
| --- | --- | --- |
| Trained on | Celeb-DF v2 strict split + self-blended fakes (notebook 08, run S02) | FaceForensics++ only |
| In-domain test AUC | 0.994 (Celeb-DF test) | 0.985 (FF++ test) |
| Cross-dataset video AUC | 0.797 on FF++ (never trained on FF++) | 0.778 on Celeb-DF (never trained on Celeb-DF) |
| Temperature / threshold | 0.823 / 0.78 (chosen on validation) | 1.047 / 0.433 (chosen on FF++ validation) |
| 20 Celeb-DF reference videos | 19 / 20 | 11 / 20 (5/10 real, 6/10 fake) |

**Why the Specialist changed on 25 Nov.** Notebook 08 retrained the strict Celeb-DF R01 recipe with self-blended
fakes: real training faces blended with a slightly altered copy of themselves, which teaches generic blending traces
instead of one generator's fingerprint. Under the adoption rule fixed before training, it replaced R01 because
cross-dataset AUC on FF++ rose from 0.623 to 0.797 (ΔAUC 95% CI [+0.121, +0.227]), while Celeb-DF test AUC fell
by only 0.0035 (0.9971 → 0.9936) and WhatsApp-like AUC by 0.005. Notebook 11 exported it with the same pipeline;
ONNX matches PyTorch (max frame-logit difference 6e-5, identical AUC). The previous Specialist
(`celebdf_v3/runs_strict/R01`) is kept unchanged on Drive. Both models get the same 19 of the 20 reference videos
right; both call `YouTube-real/00279.mp4` fake.

Use the Specialist for the live demo. Switch to the Generalist to show cross-dataset
generalization: same video, a model that has never seen Celeb-DF. Expect lower confidence and
some real clips called fake, which is the honest cost of the domain shift.

Assets are split per model: `assets/celebdf/` holds `deepfake_s02_sbi.onnx` and `assets/ffpp/` holds
`deepfake_r01.onnx`, each with its own `app_preprocessing.json` and `reference_predictions.csv` (the engine reads
the model file name from the JSON); `face_detection_yunet_2023mar.onnx` is shared in `assets/`.

## New interface

- The selected video **plays at the top** (Media3 ExoPlayer) while it is analysed.
- **Live analysis just below the video**: a gauge with the running fake score, a progress bar,
  a bar per frame (green → amber → red) and the aligned face of each frame as it is scored.
- **Final result**: "Likely real" / "Likely deepfake", a **confidence score** ring, the calibrated fake
  probability against the threshold, and how many frames agree.
- Tap any bar or face to **jump the video to that moment**.
- "Re-analyze" repeats the analysis to show the result is stable.

Confidence is defined so the decision threshold maps to 50%: far above it → close to 100%
confident fake; far below it → close to 100% confident real.

## Build

1. Open the `DeepfakeDetectorV2` folder in Android Studio (same AGP 9.4.1 / Gradle setup as the original app).
2. Check the assets (each model is 16 MB; the project zip leaves both out):
   - `app/src/main/assets/face_detection_yunet_2023mar.onnx`
   - `app/src/main/assets/celebdf/deepfake_s02_sbi.onnx` + `app_preprocessing.json` + `reference_predictions.csv`
     (25 Nov S02 bundle from `deepfake_final_experiments/11_export_S02/app_bundle/`)
   - `app/src/main/assets/ffpp/deepfake_r01.onnx` + `app_preprocessing.json` (23 Nov FF++ bundle)
3. Sync Gradle, then Run on a phone with Android 9 (API 28) or newer.

New dependencies compared with the original app: `androidx.media3:media3-exoplayer` and
`androidx.media3:media3-ui` (1.11.1). ONNX Runtime 1.30.0 and OpenCV 4.13.0 are unchanged.

## Files

- `engine/DeepfakeEngine.kt`: frame-exact reader, YuNet, alignment, ONNX scoring, decision.
- `ui/ConfidenceGaugeView.kt`: animated ring gauge.
- `ui/FrameScoreChartView.kt`: per-frame score bars with the threshold line.
- `MainActivity.kt`: player, model switch, live updates and result screen.
- `res/layout/activity_main.xml`: the single-screen layout.


## Input warnings and on-device self-test (24 Nov, from notebook 09's robustness results)

**Warnings under the verdict.** The engine measures every analysed face and warns when the input is outside what
the model handles well:
- *Dark video*: median face brightness < 70/255. Under-exposed test video changed 11% of the Specialist's verdicts
  while AUC stayed 0.991, so dark clips mainly shift scores across the threshold.
- *Small face*: median face size < 80 px.
- *Several faces*: another face at least a quarter the size of the main one in ≥ 30% of frames (only the largest is analysed).
- *Few faces*: a face in fewer than 75% of the sampled frames.

Notebook 09 also showed that 16 frames with a plain mean are already as good as 32 frames or a median/trimmed mean,
and that skipping low-quality frames does not help, so the scoring itself is unchanged.

**On-device self-test.** *Run on-device self-test…* (bottom card) → choose a folder with the 20 reference videos
(`deepfake_final_experiments/app_videos/reference_20`, made by notebook 10). For the selected model the app compares
its probability and mean logit for each video with `assets/<model>/reference_predictions.csv` (the Python
pipeline's results for the same files). **PASS** = no verdict disagreement except where the reference probability is
within ±0.05 of the threshold, and median |Δ probability| ≤ 0.05. A CSV report is written to the app's files folder
(`Android/data/com.example.deepfakedetector.v2/files/`). Small differences are expected because Android and OpenCV
decode video slightly differently.
