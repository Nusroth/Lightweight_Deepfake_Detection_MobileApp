# 00 Prototype

The first PyTorch prototype of the detector, from before the main pipeline in `02_lightweight_v2`.

| Files | What they do |
|---|---|
| `finetune_pilot.py`, `finetune_experiment2.py` … `finetune_experiment7.py` | Fine-tuning experiments |
| `prepare_experiment5.py`, `evaluate_experiment5.py`, `evaluate_experiment8.py`, `evaluate_experiment9.py` | Experiment preparation and evaluation |
| `create_dataset_splits.py`, `baseline_evaluate.py`, `validate_pipeline.py` | Data splits and baseline checks |
| `predict_video.py`, `predict_video_onnx.py`, `app.py`, `result_view.py` | Video prediction (PyTorch and ONNX) and a simple demo app |
| `export_onnx.py`, `verify_onnx.py`, `verify_original_checkpoint.py`, `test_onnx_predictor.py` | ONNX export and PyTorch/ONNX agreement checks |
| `benchmark_deployment.py`, `benchmark_end_to_end.py`, `*_benchmark_results.json` | Speed benchmarks |
| `audit_faces.py`, `audit_detection.py`, `detection_assessment.py`, `test_detection_regressions.py`, `test_ai_video.py` | Face-crop and detection audits |
| `compare_aggregation.py`, `compare_jpeg_preprocessing.py`, `jpeg_preprocessing_comparison.csv` | Score aggregation and JPEG preprocessing comparisons |
| `experiment6_temporal_features.py`, `experiment6_visual_review.py` | Experiment 6: temporal features |
| `DETECTION_REVIEW.md` | Written review of why the first model missed many fakes, and what was fixed |

The model weights, test videos and dataset files are not included.
