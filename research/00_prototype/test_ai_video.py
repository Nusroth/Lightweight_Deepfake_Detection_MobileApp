
# -*- coding: utf-8 -*-

"""
TEST AI-GENERATED VIDEO
Capstone C - Deepfake Detector

This script tests one video with the existing trained model.

It prints:
1. Valid face count
2. Selected frame indices
3. Individual frame logits
4. Individual frame fake probabilities
5. Final video fake probability
6. Final REAL / DEEPFAKE prediction

IMPORTANT:
- Does not modify the trained model.
- Does not change the decision threshold.
- Does not change the original aggregation method.
- Does not change the Android app.
"""

from pathlib import Path

import torch

from predict_video import (
    DEVICE,
    DECISION_THRESHOLD,
    load_model,
    create_face_detector,
    extract_face_crops,
    crop_to_tensor,
)


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

VIDEO_PATH = BASE_DIR / "fake_01.mp4"


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    print("=" * 70)
    print("TESTING AI-GENERATED VIDEO")
    print("=" * 70)

    # --------------------------------------------------------
    # CHECK VIDEO
    # --------------------------------------------------------

    if not VIDEO_PATH.exists():

        raise FileNotFoundError(
            f"Video not found:\n{VIDEO_PATH}"
        )

    print()
    print(f"Video: {VIDEO_PATH.name}")
    print(f"Video path: {VIDEO_PATH}")
    print(f"Device: {DEVICE}")

    print(
        f"Decision threshold: "
        f"{DECISION_THRESHOLD:.10f}"
    )

    print()

    # --------------------------------------------------------
    # LOAD EXISTING MODEL
    # --------------------------------------------------------

    print("Loading trained model...")

    model, checkpoint = load_model()

    model.eval()

    print("Model loaded successfully.")

    # --------------------------------------------------------
    # LOAD FACE DETECTOR
    # --------------------------------------------------------

    print()
    print("Loading YuNet face detector...")

    detector = create_face_detector()

    print("Face detector loaded successfully.")

    # --------------------------------------------------------
    # EXTRACT FACES
    # --------------------------------------------------------

    print()
    print("Extracting face crops...")

    (
        selected_faces,
        valid_candidates,
        selected_indices,
        frame_indices,
    ) = extract_face_crops(
        VIDEO_PATH,
        detector,
    )

    print()
    print("=" * 70)
    print("FACE EXTRACTION RESULTS")
    print("=" * 70)

    print(
        f"Valid faces found: "
        f"{len(valid_candidates)}"
    )

    print(
        f"Faces selected: "
        f"{len(selected_faces)}"
    )

    if not selected_faces:

        print()
        print("No usable face crops found.")
        print("Cannot classify this video.")

        return

    print()
    print("Selected frame indices:")

    for face in selected_faces:

        print(
            f"  Frame {int(face['frame_index'])}"
        )

    # --------------------------------------------------------
    # PREPARE INPUT TENSORS
    # --------------------------------------------------------

    print()
    print("Preparing face tensors...")

    tensors = [
        crop_to_tensor(face["crop"])
        for face in selected_faces
    ]

    frames = torch.stack(
        tensors
    ).to(DEVICE)

    # --------------------------------------------------------
    # RUN CLASSIFICATION
    # --------------------------------------------------------

    print()
    print("Running classification...")

    with torch.no_grad():

        # Original model outputs for each selected face.
        frame_logits = (
            model.backbone(frames)
            .reshape(-1)
        )

        # Same float32-style probabilities used
        # by the existing inference workflow.
        frame_probabilities = torch.sigmoid(
            frame_logits
        )

        # Keep the original aggregation:
        # average frame logits, then sigmoid.
        mean_logit = frame_logits.mean()

        video_probability = torch.sigmoid(
            mean_logit
        ).item()

        # Diagnostic calculations in float64.
        #
        # These do not change the classification.
        # They can display extremely small scores
        # more precisely when float32 rounds to zero.
        diagnostic_logits = frame_logits.double()

        diagnostic_probabilities = torch.sigmoid(
            diagnostic_logits
        )

        diagnostic_video_probability = (
            torch.sigmoid(
                mean_logit.double()
            ).item()
        )

    # --------------------------------------------------------
    # INDIVIDUAL FRAME RESULTS
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("INDIVIDUAL SELECTED-FRAME RESULTS")
    print("=" * 70)

    for (
        face,
        logit,
        probability,
        diagnostic_probability,
    ) in zip(
        selected_faces,
        frame_logits,
        frame_probabilities,
        diagnostic_probabilities,
    ):

        frame_index = int(
            face["frame_index"]
        )

        logit_value = logit.item()

        probability_value = probability.item()

        diagnostic_value = (
            diagnostic_probability.item()
        )

        print()
        print(f"Frame index: {frame_index}")

        print(
            f"  Raw logit: "
            f"{logit_value:.10f}"
        )

        print(
            f"  Fake probability: "
            f"{probability_value * 100:.10f}%"
        )

        print(
            f"  Fake probability (scientific): "
            f"{diagnostic_value:.12e}"
        )

        print(
            f"  Diagnostic fake probability: "
            f"{diagnostic_value * 100:.12f}%"
        )

        print("-" * 70)

    # --------------------------------------------------------
    # FINAL VIDEO PREDICTION
    # --------------------------------------------------------

    prediction = (
        "DEEPFAKE"
        if video_probability >= DECISION_THRESHOLD
        else "REAL"
    )

    print()
    print("=" * 70)
    print("FINAL VIDEO PREDICTION")
    print("=" * 70)

    print()
    print(
        f"Mean logit: "
        f"{mean_logit.item():.10f}"
    )

    print()
    print(
        f"Fake probability: "
        f"{video_probability * 100:.10f}%"
    )

    print(
        f"Fake probability (scientific): "
        f"{diagnostic_video_probability:.12e}"
    )

    print(
        f"Diagnostic fake probability: "
        f"{diagnostic_video_probability * 100:.12f}%"
    )

    print()
    print(
        f"Threshold: "
        f"{DECISION_THRESHOLD * 100:.2f}%"
    )

    print(
        f"Prediction: {prediction}"
    )

    print()
    print("=" * 70)

    # --------------------------------------------------------
    # KNOWN GROUND TRUTH
    # --------------------------------------------------------

    # fake_01.mp4 is the synthetic video
    # you generated for the capstone experiment.

    expected_label = "DEEPFAKE"

    print("GROUND-TRUTH COMPARISON")
    print("=" * 70)

    print(
        f"Expected label: {expected_label}"
    )

    print(
        f"Predicted label: {prediction}"
    )

    if prediction == expected_label:

        print("Classification correct: YES")

    else:

        print("Classification correct: NO")

    print()
    print("=" * 70)
    print("TEST COMPLETED")
    print("=" * 70)


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    main()
