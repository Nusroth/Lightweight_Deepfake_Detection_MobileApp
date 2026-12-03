"""Meaningful regression checks; run with python -m unittest discover -s prototype -p test_detection_regressions.py -v."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

from detection_assessment import DECISION_THRESHOLD, InsufficientFacesError, assess_score
import predict_video_onnx as onnx

ROOT = Path(__file__).resolve().parent


class AssessmentTests(unittest.TestCase):
    def test_tiny_score_does_not_certify_authenticity(self):
        result = assess_score(1e-12, [1e-12] * 4, 4)
        self.assertEqual(result["assessment"], "NO_DEEPFAKE_EVIDENCE")
        self.assertIn("does not establish", result["explanation"])

    def test_high_frame_hidden_by_averaging_requires_review(self):
        result = assess_score(0.00445, [3e-9, 0.052, 0.877, 0.237], 4)
        self.assertEqual(result["binary_prediction"], "REAL")
        self.assertEqual(result["assessment"], "REVIEW_REQUIRED")

    def test_threshold_boundary(self):
        self.assertEqual(assess_score(DECISION_THRESHOLD, [0.9] * 4, 4)["assessment"], "SUSPECTED_DEEPFAKE")

    def test_limited_coverage_and_multiple_faces(self):
        self.assertEqual(assess_score(0.01, [0.01] * 2, 2)["assessment"], "REVIEW_REQUIRED")
        self.assertEqual(assess_score(0.01, [0.01] * 4, 4, True)["assessment"], "REVIEW_REQUIRED")
        with self.assertRaises(InsufficientFacesError):
            assess_score(0.01, [0.01], 1)

    def test_invalid_model_output_never_becomes_real(self):
        for value in (float("nan"), float("inf"), -0.01, 1.01):
            with self.subTest(value=value), self.assertRaises(ValueError):
                assess_score(value, [0.1] * 4, 4)
        with self.assertRaises(ValueError):
            assess_score(0.1, [float("nan")] * 4, 4)


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(2)

    def test_preprocessing_matches_training_tensor(self):
        from predict_video import crop_to_tensor
        crop = np.random.default_rng(42).integers(0, 256, (224, 224, 3), dtype=np.uint8)
        np.testing.assert_allclose(onnx.crop_to_numpy(crop), crop_to_tensor(crop).numpy(), atol=1e-6)

    def test_yunet_is_not_shared_mutable_state(self):
        self.assertIsNot(onnx.load_face_detector(), onnx.load_face_detector())

    def test_no_faces_is_inconclusive_and_releases_video(self):
        class Capture:
            released = False
            def isOpened(self): return True
            def get(self, prop): return 100
            def set(self, prop, value): pass
            def read(self): return True, np.zeros((64, 64, 3), np.uint8)
            def release(self): self.released = True
        class Detector:
            def setInputSize(self, size): pass
            def detect(self, frame): return None, None
        capture = Capture()
        with patch.object(onnx.cv2, "VideoCapture", return_value=capture):
            with self.assertRaises(InsufficientFacesError):
                onnx.extract_face_crops("unused.mp4", Detector())
        self.assertTrue(capture.released)

    def test_onnx_pipeline_and_dynamic_frame_diagnostics(self):
        from predict_video import extract_face_crops, create_face_detector, crop_to_tensor, load_model
        import torch
        model, _ = load_model()
        for name in ("real_test.mp4", "fake_test.mp4"):
            with self.subTest(video=name):
                path = ROOT / "test_videos" / name
                result = onnx.predict_video_onnx(path)
                selected, _, _, _ = extract_face_crops(path, create_face_detector())
                frames = torch.stack([crop_to_tensor(face["crop"]) for face in selected])
                with torch.inference_mode():
                    expected = torch.sigmoid(model(frames.unsqueeze(0))).item()
                self.assertAlmostEqual(result["fake_probability"], expected, delta=1e-5)
                self.assertEqual(result["frame_indices"], [f["frame_index"] for f in selected])
                self.assertEqual(len(result["frame_diagnostics"]), result["faces_found"])
                self.assertEqual(sum(r["selected_for_video_score"] for r in result["frame_diagnostics"]), result["faces_used"])
                json.dumps(result, allow_nan=False)


class AppTests(unittest.TestCase):
    def test_upload_page_loads(self):
        app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=20)
        self.assertEqual(len(app.exception), 0)

    def test_all_result_states_render_without_real_success_banner(self):
        for score, frames in ((1e-12, [1e-12] * 4), (0.004, [0.9, 0.01, 0.01, 0.01]), (0.98, [0.98] * 4)):
            result = dict(
                **assess_score(score, frames, 4),
                video="fixture.mp4", fake_probability=score, threshold=DECISION_THRESHOLD,
                faces_used=4, sampled_frame_indices=[1, 2, 3, 4],
                frame_diagnostics=[dict(frame_index=i+1, fake_score=p) for i, p in enumerate(frames)],
            )
            code = "from result_view import render_result\nrender_result(" + repr(result) + ", 0.2)"
            app = AppTest.from_string(code).run(timeout=20)
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.success), 0)


if __name__ == "__main__":
    unittest.main()
