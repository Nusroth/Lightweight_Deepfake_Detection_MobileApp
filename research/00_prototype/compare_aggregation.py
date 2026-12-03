
# -*- coding: utf-8 -*-

"""
compare_aggregation.py

Compares four video-level aggregation methods using the same
trained model and selected face crops.

For real_3.mp4 and fake_3.mp4, this script also:
    1. Prints individual selected-frame fake probabilities.
    2. Saves the selected face crops for visual inspection.
    3. Saves all aggregation results to a CSV file.

This script does NOT modify:
    - predict_video.py
    - The trained model
    - The ONNX model
    - The Android application

The existing threshold is used only for the original
mean-logit aggregation method.
"""

from pathlib import Path
import csv
import json

import cv2
import torch

from predict_video import (
    MODEL_PATH,
    DECISION_THRESHOLD,
    DEVICE,
    load_model,
    create_face_detector,
    extract_face_crops,
    crop_to_tensor,
)


# -------------------------------------------------
# CONFIGURATION
# -------------------------------------------------

# Supports running as a Python script or in a notebook.
try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:
    BASE_DIR = Path.cwd()

TEST_DIR = BASE_DIR / "test_videos" / "aggregation_test"

OUTPUT_CSV = TEST_DIR / "aggregation_comparison_results.csv"

# Folder for saving selected face crops.
DIAGNOSTIC_DIR = TEST_DIR / "diagnostic_crops"

SUPPORTED_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".webm",
}

# Only these videos will have their crops saved
# and individual frame probabilities printed.
DEBUG_VIDEOS = {
    "real_3",
    "fake_3",
}


# -------------------------------------------------
# HELPER FUNCTIONS
# -------------------------------------------------

def get_ground_truth(video_path):
    """Read the expected label from the filename."""

    name = video_path.stem.lower()

    if name.startswith("fake"):
        return "DEEPFAKE"

    if name.startswith("real"):
        return "REAL"

    raise ValueError(
        f"Cannot determine the label from filename: "
        f"{video_path.name}\n"
        "Fake filenames must start with 'fake'; "
        "real filenames must start with 'real'."
    )


def percentage(value):
    """Format a probability as a percentage."""

    return f"{value * 100:.2f}%"


def save_diagnostic_crops(video_path, selected_faces):
    """
    Save the selected face crops for visual inspection.

    Files are saved inside:
        diagnostic_crops/real_3/
        diagnostic_crops/fake_3/
    """

    video_name = video_path.stem.lower()

    if video_name not in DEBUG_VIDEOS:
        return

    crop_dir = DIAGNOSTIC_DIR / video_name

    crop_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print()
    print(f"Saving diagnostic crops to: {crop_dir}")

    for face in selected_faces:

        frame_index = int(face["frame_index"])

        crop_path = crop_dir / f"frame_{frame_index}.jpg"

        crop = face["crop"]

        success = cv2.imwrite(
            str(crop_path),
            crop,
        )

        if success:
            print(f"  Saved: {crop_path.name}")
        else:
            print(f"  ERROR: Could not save {crop_path.name}")


# -------------------------------------------------
# VIDEO PREDICTION AND AGGREGATION
# -------------------------------------------------

def predict_with_aggregation(model, detector, video_path):
    """
    Compute four aggregation scores from the same selected
    face crops and retain individual frame probabilities.
    """

    (
        selected_faces,
        all_valid_candidates,
        selected_indices,
        frame_indices,
    ) = extract_face_crops(
        video_path,
        detector,
    )

    if not selected_faces:
        raise RuntimeError(
            f"No usable face crops were selected from "
            f"{video_path.name}. Check the face detector "
            f"and video."
        )

    # Save diagnostic images without changing the selected faces.
    save_diagnostic_crops(
        video_path,
        selected_faces,
    )

    # Convert selected face crops into tensors.
    tensors = [
        crop_to_tensor(face["crop"])
        for face in selected_faces
    ]

    frames = torch.stack(tensors).to(DEVICE)

    with torch.no_grad():

        # Individual frame logits from the existing model.
        frame_logits = model.backbone(frames).reshape(-1)

        # Individual frame fake probabilities.
        frame_probabilities = torch.sigmoid(frame_logits)

        # METHOD 1: CURRENT METHOD
        # Average logits first, then apply sigmoid.
        mean_logit_score = torch.sigmoid(
            frame_logits.mean()
        ).item()

        # METHOD 2: MAXIMUM FRAME PROBABILITY
        max_probability_score = (
            frame_probabilities.max().item()
        )

        # METHOD 3: MEAN FRAME PROBABILITY
        mean_probability_score = (
            frame_probabilities.mean().item()
        )

        # METHOD 4: AVERAGE OF THE TWO HIGHEST PROBABILITIES
        top_k = min(2, len(frame_probabilities))

        top2_average_score = torch.topk(
            frame_probabilities,
            k=top_k,
        ).values.mean().item()

        # Store the individual scores for each selected frame.
        frame_scores = []

        for face, logit, probability in zip(
            selected_faces,
            frame_logits,
            frame_probabilities,
        ):
            frame_scores.append({
                "frame_index": int(face["frame_index"]),
                "logit": float(logit.item()),
                "probability": float(probability.item()),
            })

    # Keep the existing threshold and classification method.
    current_prediction = (
        "DEEPFAKE"
        if mean_logit_score >= DECISION_THRESHOLD
        else "REAL"
    )

    ground_truth = get_ground_truth(video_path)

    return {
        "video": video_path.name,
        "ground_truth": ground_truth,
        "current_prediction": current_prediction,
        "correct": current_prediction == ground_truth,
        "valid_faces_found": len(all_valid_candidates),
        "faces_used": len(selected_faces),
        "selected_frames": ",".join(
            str(face["frame_index"])
            for face in selected_faces
        ),
        "frame_scores": frame_scores,
        "mean_logit": mean_logit_score,
        "max_probability": max_probability_score,
        "mean_probability": mean_probability_score,
        "top2_average": top2_average_score,
    }


# -------------------------------------------------
# MAIN EXPERIMENT
# -------------------------------------------------

def main():

    print("=" * 76)
    print("VIDEO AGGREGATION COMPARISON EXPERIMENT")
    print("=" * 76)

    print(f"Model checkpoint: {MODEL_PATH}")
    print(f"Test folder: {TEST_DIR}")
    print(f"Device: {DEVICE}")
    print(f"Current threshold: {DECISION_THRESHOLD:.4f}")
    print()

    if not TEST_DIR.exists():
        raise FileNotFoundError(
            f"Test folder does not exist:\n{TEST_DIR}"
        )

    # Find supported video files in the test folder.
    video_paths = sorted(
        path
        for path in TEST_DIR.iterdir()
        if (
            path.is_file()
            and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )
    )

    if not video_paths:
        raise RuntimeError(
            f"No video files found in:\n{TEST_DIR}"
        )

    # Validate filenames before starting inference.
    for path in video_paths:
        get_ground_truth(path)

    fake_count = sum(
        get_ground_truth(path) == "DEEPFAKE"
        for path in video_paths
    )

    real_count = sum(
        get_ground_truth(path) == "REAL"
        for path in video_paths
    )

    if fake_count != 3 or real_count != 5:
        print(
            "WARNING: Expected 3 fake videos and 5 real videos."
        )
        print(
            f"Found {fake_count} fake and {real_count} real videos."
        )
        print(
            "The experiment will continue with the files found."
        )
        print()

    print(f"Videos found: {len(video_paths)}")
    print(f"Fake videos: {fake_count}")
    print(f"Real videos: {real_count}")
    print()

    # Load the same checkpoint and detector as predict_video.py.
    model, checkpoint = load_model()
    detector = create_face_detector()

    print(
        "Loaded model seed:",
        checkpoint.get("seed", "unknown"),
    )
    print()

    results = []

    # -------------------------------------------------
    # PROCESS VIDEOS
    # -------------------------------------------------

    for index, video_path in enumerate(video_paths, start=1):

        print("-" * 76)
        print(f"[{index}/{len(video_paths)}] {video_path.name}")
        print("-" * 76)

        result = predict_with_aggregation(
            model,
            detector,
            video_path,
        )

        results.append(result)

        print(f"Expected label: {result['ground_truth']}")

        print(
            f"Valid faces found: {result['valid_faces_found']}"
        )

        print(
            f"Faces used for final comparison: "
            f"{result['faces_used']}"
        )

        print(
            f"Selected frame indices: "
            f"{result['selected_frames']}"
        )

        # ---------------------------------------------
        # INDIVIDUAL FRAME PROBABILITIES
        # For real_3.mp4 and fake_3.mp4 only.
        # ---------------------------------------------

        if video_path.stem.lower() in DEBUG_VIDEOS:

            print()
            print("Individual selected-frame probabilities:")
            print(
                "These are per-frame scores, not "
                "video-level predictions."
            )

            for score in result["frame_scores"]:

                print(
                    f"  Frame {score['frame_index']:>4}: "
                    f"Fake probability = "
                    f"{percentage(score['probability'])} "
                    f"(logit = {score['logit']:.4f})"
                )

        # ---------------------------------------------
        # AGGREGATION SCORES
        # ---------------------------------------------

        print()
        print("Aggregation scores:")

        print(
            "  1. Mean logit (current): "
            f"{percentage(result['mean_logit'])}"
        )

        print(
            "  2. Maximum probability:  "
            f"{percentage(result['max_probability'])}"
        )

        print(
            "  3. Mean probability:     "
            f"{percentage(result['mean_probability'])}"
        )

        print(
            "  4. Top-2 average:        "
            f"{percentage(result['top2_average'])}"
        )

        print()
        print(
            f"Current prediction: {result['current_prediction']}"
        )

        print(
            "Current method correct: "
            f"{'YES' if result['correct'] else 'NO'}"
        )

        print()

    # -------------------------------------------------
    # SUMMARY FOR THE ORIGINAL METHOD
    # -------------------------------------------------

    total = len(results)

    correct_count = sum(
        result["correct"]
        for result in results
    )

    fake_results = [
        result
        for result in results
        if result["ground_truth"] == "DEEPFAKE"
    ]

    real_results = [
        result
        for result in results
        if result["ground_truth"] == "REAL"
    ]

    detected_fake_count = sum(
        result["current_prediction"] == "DEEPFAKE"
        for result in fake_results
    )

    correctly_real_count = sum(
        result["current_prediction"] == "REAL"
        for result in real_results
    )

    print("=" * 76)
    print("SUMMARY: CURRENT MEAN-LOGIT METHOD")
    print("=" * 76)

    print(f"Correct overall: {correct_count}/{total}")

    print(
        f"Fake videos detected: "
        f"{detected_fake_count}/{len(fake_results)}"
    )

    print(
        f"Real videos correctly classified: "
        f"{correctly_real_count}/{len(real_results)}"
    )

    if total:
        print(
            f"Overall accuracy: "
            f"{correct_count / total * 100:.2f}%"
        )

    print()
    print(
        "IMPORTANT: Alternative aggregation scores are "
        "diagnostic only."
    )
    print(
        "The existing threshold has not been validated "
        "for the alternative methods."
    )

    # -------------------------------------------------
    # SAVE RESULTS TO CSV
    # -------------------------------------------------

    fieldnames = [
        "video",
        "ground_truth",
        "current_prediction",
        "correct",
        "valid_faces_found",
        "faces_used",
        "selected_frames",
        "mean_logit",
        "max_probability",
        "mean_probability",
        "top2_average",
        "frame_scores",
    ]

    with open(
        OUTPUT_CSV,
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for result in results:

            # Store individual frame scores as JSON text in CSV.
            csv_result = result.copy()

            csv_result["frame_scores"] = json.dumps(
                result["frame_scores"]
            )

            writer.writerow(csv_result)

    print()
    print(f"Detailed results saved to:\n{OUTPUT_CSV}")

    print()
    print("Diagnostic face crops saved under:")

    for video_name in sorted(DEBUG_VIDEOS):
        print(f"  {DIAGNOSTIC_DIR / video_name}")

    print("=" * 76)


# -------------------------------------------------
# RUN THE EXPERIMENT
# -------------------------------------------------

if __name__ == "__main__":

    try:
        main()

    except Exception as error:
        print("\nERROR:")
        print(error)
        raise
