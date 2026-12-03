# -*- coding: utf-8 -*-

"""
predict_video.py

Video deepfake prediction using the trained MobileNetV3 model.

This version keeps the original prediction pipeline unchanged.

Additional diagnostic:
- Shows fake probability for all 8 sampled frame positions.
- Shows which frames had a detected face.
- Shows which frames were finally selected for the video prediction.

IMPORTANT:
The final video prediction still uses the original method:
1. Select up to 4 valid face crops.
2. Get the frame logits.
3. Average those selected frame logits.
4. Apply sigmoid.
5. Compare with the 0.8007 decision threshold.
"""


from pathlib import Path
import argparse
import io

import cv2
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torchvision import models
from torchvision.transforms import functional as TF
from detection_assessment import (
    DECISION_THRESHOLD, InsufficientFacesError, assess_score, checked_probability,
)


# -------------------------------------------------
# CONFIGURATION
# -------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "best.pt"
YUNET_PATH = BASE_DIR / "models" / "face_detection_yunet_2023mar.onnx"


# Same settings used in the Celeb-DF full experiment
FRAME_POSITIONS = [
    0.10,
    0.21,
    0.33,
    0.44,
    0.56,
    0.67,
    0.79,
    0.90
]


MAX_CROPS_PER_VIDEO = 4
MIN_UNIQUE_CROPS = 2

FACE_MARGIN = 0.25
CROP_SIZE = 224
JPEG_QUALITY = 92

YUNET_SCORE_THRESHOLD = 0.60

IMAGENET_MEAN = [
    0.485,
    0.456,
    0.406
]

IMAGENET_STD = [
    0.229,
    0.224,
    0.225
]


# Seed-42 Celeb-DF validation-selected threshold


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# -------------------------------------------------
# MODEL
# -------------------------------------------------

class VideoClassifier(nn.Module):

    def __init__(self):

        super().__init__()

        # weights=None because we load our own trained checkpoint
        self.backbone = models.mobilenet_v3_large(
            weights=None
        )

        self.backbone.classifier[-1] = nn.Linear(
            self.backbone.classifier[-1].in_features,
            1
        )

    def forward(self, video_frames):

        batch_size, time_steps, channels, height, width = (
            video_frames.shape
        )

        frame_logits = self.backbone(
            video_frames.reshape(
                batch_size * time_steps,
                channels,
                height,
                width
            )
        )

        # Same video-level aggregation used during training
        video_logits = frame_logits.reshape(
            batch_size,
            time_steps
        ).mean(dim=1)

        return video_logits


def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model checkpoint not found:\n{MODEL_PATH}"
        )

    model = VideoClassifier().to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )

    if "model" not in checkpoint:

        raise RuntimeError(
            "Checkpoint does not contain the 'model' state dictionary."
        )

    model.load_state_dict(
        checkpoint["model"]
    )

    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    return model, checkpoint


# -------------------------------------------------
# FACE DETECTOR
# -------------------------------------------------

def create_face_detector():

    if not YUNET_PATH.exists():

        raise FileNotFoundError(
            f"YuNet model not found:\n{YUNET_PATH}"
        )

    detector = cv2.FaceDetectorYN.create(
        str(YUNET_PATH),
        "",
        (320, 320),
        YUNET_SCORE_THRESHOLD,
        0.3,
        5000
    )

    return detector


# -------------------------------------------------
# FACE EXTRACTION
# -------------------------------------------------

def extract_face_crops(video_path, detector):

    capture = cv2.VideoCapture(
        str(video_path)
    )

    if not capture.isOpened():

        raise RuntimeError(
            "Could not open the video."
        )

    frame_count = int(
        capture.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if frame_count <= 0:

        capture.release()

        raise RuntimeError(
            "Could not determine video frame count."
        )


    # -------------------------------------------------
    # CALCULATE THE SAME 8 FRAME INDICES
    # -------------------------------------------------

    frame_indices = sorted(
        set(
            int(
                round(
                    (frame_count - 1) * position
                )
            )
            for position in FRAME_POSITIONS
        )
    )


    valid_candidates = []


    # -------------------------------------------------
    # PROCESS ALL 8 SAMPLED POSITIONS
    # -------------------------------------------------

    for frame_index in frame_indices:

        capture.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_index
        )

        success, frame_bgr = capture.read()

        if not success or frame_bgr is None:
            continue


        image_h, image_w = frame_bgr.shape[:2]


        detector.setInputSize(
            (image_w, image_h)
        )


        _, faces = detector.detect(
            frame_bgr
        )


        if faces is None or len(faces) == 0:
            continue


        # Same rule as the experiment:
        # choose the largest detected face
        largest_face_index = int(
            np.argmax(
                faces[:, 2] * faces[:, 3]
            )
        )


        face = faces[
            largest_face_index
        ]


        x, y, width, height = map(
            float,
            face[:4]
        )


        center_x = x + width / 2
        center_y = y + height / 2


        # Same 25% face margin
        side = max(
            width,
            height
        ) * (1 + 2 * FACE_MARGIN)


        raw_x1 = int(
            np.floor(
                center_x - side / 2
            )
        )


        raw_y1 = int(
            np.floor(
                center_y - side / 2
            )
        )


        raw_x2 = int(
            np.ceil(
                center_x + side / 2
            )
        )


        raw_y2 = int(
            np.ceil(
                center_y + side / 2
            )
        )


        x1 = max(
            0,
            raw_x1
        )


        y1 = max(
            0,
            raw_y1
        )


        x2 = min(
            image_w,
            raw_x2
        )


        y2 = min(
            image_h,
            raw_y2
        )


        crop = frame_bgr[
            y1:y2,
            x1:x2
        ]


        if crop.size == 0:
            continue


        # Same reflective padding used during preprocessing
        crop = cv2.copyMakeBorder(
            crop,
            max(0, -raw_y1),
            max(0, raw_y2 - image_h),
            max(0, -raw_x1),
            max(0, raw_x2 - image_w),
            cv2.BORDER_REFLECT_101
        )


        crop = cv2.resize(
            crop,
            (CROP_SIZE, CROP_SIZE),
            interpolation=cv2.INTER_AREA
        )


        valid_candidates.append({
            "frame_index": frame_index,
            "crop": crop,
            "confidence": float(face[-1]),
            "face_count": int(len(faces)),
        })


    capture.release()


    # -------------------------------------------------
    # CHECK MINIMUM NUMBER OF VALID FACES
    # -------------------------------------------------

    if len(valid_candidates) < MIN_UNIQUE_CROPS:

        raise InsufficientFacesError(
            "Not enough valid face frames were found. "
            f"Required at least {MIN_UNIQUE_CROPS}, "
            f"but found {len(valid_candidates)}."
        )


    # -------------------------------------------------
    # ORIGINAL CROP-SELECTION METHOD
    # -------------------------------------------------

    positions = np.linspace(
        0,
        len(valid_candidates) - 1,
        min(
            MAX_CROPS_PER_VIDEO,
            len(valid_candidates)
        )
    ).round().astype(int)


    selected_indices = sorted(
        set(positions)
    )


    selected = [
        valid_candidates[index]
        for index in selected_indices
    ]


    return (
        selected,
        valid_candidates,
        selected_indices,
        frame_indices
    )


# -------------------------------------------------
# TRANSFORM CROPS
# -------------------------------------------------

def crop_to_tensor(crop_bgr):

    # Reproduce JPEG quality used by preprocessing
    success, encoded = cv2.imencode(
        ".jpg",
        crop_bgr,
        [
            cv2.IMWRITE_JPEG_QUALITY,
            JPEG_QUALITY
        ]
    )


    if not success:

        raise RuntimeError(
            "Could not encode face crop."
        )


    image = Image.open(
        io.BytesIO(
            encoded.tobytes()
        )
    ).convert("RGB")


    tensor = TF.to_tensor(
        image
    )


    tensor = TF.normalize(
        tensor,
        IMAGENET_MEAN,
        IMAGENET_STD
    )


    return tensor


# -------------------------------------------------
# PREDICTION
# -------------------------------------------------

def predict_video(video_path):

    video_path = Path(
        video_path
    )


    if not video_path.exists():

        raise FileNotFoundError(
            f"Video not found:\n{video_path}"
        )


    print("\nLoading model...")


    model, checkpoint = load_model()


    print(
        "Model:",
        checkpoint.get(
            "backbone",
            "mobilenet_v3_large"
        )
    )


    print(
        "Training seed:",
        checkpoint.get(
            "seed",
            "unknown"
        )
    )


    print(
        "Device:",
        DEVICE
    )


    detector = create_face_detector()


    print("\nAnalyzing video...")


    (
        selected_faces,
        all_valid_candidates,
        selected_indices,
        frame_indices
    ) = extract_face_crops(
        video_path,
        detector
    )


    # -------------------------------------------------
    # CREATE TENSORS FOR ALL VALID SAMPLED FRAMES
    # -------------------------------------------------

    all_tensors = [
        crop_to_tensor(
            candidate["crop"]
        )
        for candidate in all_valid_candidates
    ]


    # N x C x H x W
    all_frames = torch.stack(
        all_tensors
    )


    all_frames = all_frames.to(
        DEVICE
    )


    # -------------------------------------------------
    # MODEL INFERENCE
    # -------------------------------------------------

    with torch.no_grad():

        # Get the individual frame logits for ALL
        # sampled positions where a face was detected.
        #
        # Shape:
        #     N x 1
        #
        # This is only for diagnostic purposes.
        all_frame_logits = model.backbone(
            all_frames
        )


        # Convert each individual frame's logit
        # into a diagnostic fake probability.
        all_frame_probabilities = torch.sigmoid(
            all_frame_logits.reshape(-1)
        ).cpu().tolist()


        # -------------------------------------------------
        # ORIGINAL FINAL VIDEO PREDICTION
        # -------------------------------------------------

        # Select exactly the same candidates that the
        # original code would have selected.
        selected_frame_logits = all_frame_logits[
            selected_indices
        ]


        # IMPORTANT:
        #
        # The original model averages selected frame
        # logits FIRST, then applies sigmoid.
        #
        # We keep that exact behavior.
        logit = selected_frame_logits.mean()


        fake_probability = checked_probability(torch.sigmoid(
            logit
        ).item())


    # -------------------------------------------------
    # CREATE FRAME PROBABILITY LOOKUP
    # -------------------------------------------------

    probability_by_frame_index = {}

    for candidate, probability in zip(
        all_valid_candidates,
        all_frame_probabilities
    ):

        probability_by_frame_index[
            candidate["frame_index"]
        ] = probability


    # -------------------------------------------------
    # FINAL PREDICTION
    # -------------------------------------------------

    prediction = (
        "DEEPFAKE"
        if fake_probability >= DECISION_THRESHOLD
        else "REAL"
    )
    assessment = assess_score(
        fake_probability, all_frame_probabilities, len(selected_faces),
        multiple_faces=any(face["face_count"] > 1 for face in all_valid_candidates),
    )


    # -------------------------------------------------
    # OUTPUT
    # -------------------------------------------------

    print("\n" + "=" * 60)
    print("DEEPFAKE DETECTION RESULT")
    print("=" * 60)


    print(
        f"Video: {video_path.name}"
    )


    print(
        f"Valid faces found: {len(all_valid_candidates)}"
    )


    print(
        f"Valid faces used for final prediction: "
        f"{len(selected_faces)}"
    )


    # -------------------------------------------------
    # ALL 8 SAMPLED POSITIONS
    # -------------------------------------------------

    print("\n" + "-" * 60)
    print("ALL 8 SAMPLED FRAME POSITIONS")
    print("-" * 60)


    for position, frame_index in zip(
        FRAME_POSITIONS,
        frame_indices
    ):

        percentage = position * 100


        if frame_index in probability_by_frame_index:

            probability = probability_by_frame_index[
                frame_index
            ]


            print(
                f"Position {percentage:5.1f}% "
                f"| Frame {frame_index:4d} "
                f"| Fake probability: "
                f"{probability:.4f} "
                f"({probability * 100:.2f}%)"
            )

        else:

            print(
                f"Position {percentage:5.1f}% "
                f"| Frame {frame_index:4d} "
                f"| NO VALID FACE"
            )


    # -------------------------------------------------
    # FINAL SELECTED FRAMES
    # -------------------------------------------------

    print("\n" + "-" * 60)
    print("FRAMES USED FOR FINAL VIDEO PREDICTION")
    print("-" * 60)


    for candidate in selected_faces:

        frame_index = candidate[
            "frame_index"
        ]


        probability = probability_by_frame_index[
            frame_index
        ]


        print(
            f"Frame {frame_index:4d} "
            f"| Fake probability: "
            f"{probability:.4f} "
            f"({probability * 100:.2f}%)"
        )


    # -------------------------------------------------
    # FINAL RESULT
    # -------------------------------------------------

    print("\n" + "-" * 60)


    print(
        f"Fake probability: "
        f"{fake_probability:.4f} "
        f"({fake_probability * 100:.2f}%)"
    )


    print(
        f"Decision threshold: "
        f"{DECISION_THRESHOLD:.4f} "
        f"({DECISION_THRESHOLD * 100:.2f}%)"
    )


    print(
        f"Research binary prediction: {prediction}"
    )
    print(f"Assessment: {assessment['assessment']}")
    print(assessment["explanation"])
    for warning in assessment["warnings"]:
        print("Review:", warning)


    print("=" * 60)


    return {
        **assessment,
        "video": video_path.name,

        "prediction": prediction,

        "fake_probability": fake_probability,

        "threshold": DECISION_THRESHOLD,

        "faces_found": len(
            all_valid_candidates
        ),

        "faces_used": len(
            selected_faces
        ),

        "frame_indices": [
            candidate["frame_index"]
            for candidate in selected_faces
        ],

        "all_sampled_frame_indices": frame_indices,

        "all_frame_probabilities":
            probability_by_frame_index
    }


# -------------------------------------------------
# COMMAND LINE
# -------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Lightweight deepfake video detector"
        )
    )


    parser.add_argument(
        "video",
        help="Path to the video file"
    )


    args = parser.parse_args()


    try:

        predict_video(
            args.video
        )


    except Exception as error:

        print("\nERROR:")
        print(error)
