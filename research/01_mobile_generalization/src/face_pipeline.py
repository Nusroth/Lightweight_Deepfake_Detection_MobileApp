from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


@dataclass
class ExtractedFace:
    rgb: np.ndarray
    frame_index: int
    detection_score: float


class MediaPipeFaceCropper:
    def __init__(self, model_path: str | Path, min_confidence: float = 0.5, margin: float = 0.25):
        import mediapipe as mp
        self.mp = mp
        self.margin = float(margin)
        BaseOptions = mp.tasks.BaseOptions
        FaceDetector = mp.tasks.vision.FaceDetector
        FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions
        RunningMode = mp.tasks.vision.RunningMode
        options = FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.IMAGE,
            min_detection_confidence=float(min_confidence),
            min_suppression_threshold=0.3,
        )
        self.detector = FaceDetector.create_from_options(options)

    def close(self) -> None:
        self.detector.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def crop(self, frame_bgr: np.ndarray) -> tuple[np.ndarray | None, float]:
        if frame_bgr is None or frame_bgr.size == 0:
            return None, 0.0
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        mp_image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        result = self.detector.detect(mp_image)
        if not result.detections:
            return None, 0.0
        detection = max(
            result.detections,
            key=lambda d: int(d.bounding_box.width) * int(d.bounding_box.height),
        )
        box = detection.bounding_box
        h, w = rgb.shape[:2]
        pad_x = int(box.width * self.margin)
        pad_y = int(box.height * self.margin)
        x1 = max(0, int(box.origin_x) - pad_x)
        y1 = max(0, int(box.origin_y) - pad_y)
        x2 = min(w, int(box.origin_x + box.width) + pad_x)
        y2 = min(h, int(box.origin_y + box.height) + pad_y)
        if x2 <= x1 or y2 <= y1:
            return None, 0.0
        crop = rgb[y1:y2, x1:x2]
        if crop.size == 0 or float(crop.std()) < 2.0:
            return None, 0.0
        score = float(detection.categories[0].score) if detection.categories else 0.0
        return crop, score


def sample_frame_indices(total_frames: int, count: int) -> list[int]:
    if total_frames <= 0 or count <= 0:
        return []
    return np.linspace(0, max(0, total_frames - 1), num=min(count, total_frames), dtype=int).tolist()


def _read_random_access(cap: cv2.VideoCapture, indices: Iterable[int]) -> list[tuple[int, np.ndarray]]:
    frames: list[tuple[int, np.ndarray]] = []
    for index in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            frames.append((int(index), frame))
    return frames


def _read_sequential(video_path: str | Path, count: int) -> list[tuple[int, np.ndarray]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    targets = set(sample_frame_indices(total, count))
    output: list[tuple[int, np.ndarray]] = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx in targets and frame is not None and frame.size > 0:
            output.append((idx, frame))
        idx += 1
    cap.release()
    return output


def read_sampled_frames(video_path: str | Path, count: int) -> list[tuple[int, np.ndarray]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = sample_frame_indices(total, count)
    frames = _read_random_access(cap, indices)
    cap.release()
    if len(frames) >= max(1, count // 2):
        return frames
    return _read_sequential(video_path, count)


def extract_video_faces(
    video_path: str | Path,
    cropper: MediaPipeFaceCropper,
    frames_per_video: int,
    image_size: int,
) -> list[ExtractedFace]:
    output: list[ExtractedFace] = []
    for frame_index, frame_bgr in read_sampled_frames(video_path, frames_per_video):
        crop, score = cropper.crop(frame_bgr)
        if crop is None:
            continue
        interpolation = cv2.INTER_AREA if max(crop.shape[:2]) > image_size else cv2.INTER_CUBIC
        resized = cv2.resize(crop, (image_size, image_size), interpolation=interpolation)
        if resized.shape != (image_size, image_size, 3):
            continue
        if float(resized.std()) < 2.0 or np.count_nonzero(resized) < resized.size * 0.05:
            continue
        output.append(ExtractedFace(resized.astype(np.uint8), frame_index, score))
    return output
