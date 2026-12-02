# Lightweight Deepfake Detection — Dataset EDA

This project is the clean starting point for a lightweight deepfake-detection
pipeline. The first deliverable is
`notebooks/00_Dataset_EDA.ipynb`.

The notebook is designed for Google Colab. It:

- mounts Google Drive and reads the two source ZIP files;
- safely extracts them into temporary `/content` storage;
- inventories every video and validates labels and metadata;
- audits Celeb-DF base-clip relationships and legacy split contamination;
- validates the official FaceForensics++ sequence split when the small split
  files are reachable;
- performs a deterministic, sampled frame/face-quality audit with OpenCV YuNet;
- writes paper-ready tables and figures under `artifacts/eda/`.

It deliberately does **not** create train/validation/test files, face crops,
TFRecords, or model checkpoints. Those will be separate stages after the EDA
has been reviewed.

## Colab inputs

The notebook defaults to:

```text
/content/drive/MyDrive/Datasets/CelebDF_Video_Dataset.zip
/content/drive/MyDrive/Datasets/Faceforensic.zip
```

If the files have different names, edit the single configuration cell in the
notebook. Source ZIPs stay on Drive; extracted videos stay in ephemeral
runtime storage. Only compact caches, tables, figures, samples, and manifests
are persisted to Drive.

## Expected output

```text
artifacts/eda/
├── cache/
├── tables/
├── figures/
├── samples/
└── manifests/
```

The final notebook cell prints a PASS/WARN/FAIL summary and writes
`eda_summary.json` plus a run manifest containing archive fingerprints,
configuration, package versions, timestamps, and scan failures.

