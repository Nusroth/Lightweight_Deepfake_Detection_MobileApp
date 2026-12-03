"""Interpret research scores without claiming that a low score proves authenticity."""
import math

DECISION_THRESHOLD = 0.8007274222957093


class InsufficientFacesError(RuntimeError):
    """Video decoded, but there is too little facial evidence to assess it."""


def checked_probability(value):
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("Model returned an invalid probability; no decision was made.")
    return value


def assess_score(score, frame_scores, faces_used, multiple_faces=False):
    score = checked_probability(score)
    frame_scores = [checked_probability(p) for p in frame_scores]
    if faces_used < 2:
        raise InsufficientFacesError("At least two distinct face frames are required.")
    warnings = []
    if faces_used < 4:
        warnings.append("Fewer than four usable face frames were available; coverage is limited.")
    if multiple_faces:
        warnings.append("Multiple faces were found. Only the largest face in each frame was analyzed; other faces may be missed.")
    conflict = score < DECISION_THRESHOLD and any(p >= DECISION_THRESHOLD for p in frame_scores)
    if conflict:
        warnings.append("At least one sampled face has a high score although the video average is low. This is a review signal, not a calibrated video decision.")
    binary = "DEEPFAKE" if score >= DECISION_THRESHOLD else "REAL"
    if binary == "DEEPFAKE":
        assessment = "SUSPECTED_DEEPFAKE"
        explanation = "The video score meets the Celeb-DF validation threshold. Facial manipulation is suspected, but this is not proof."
    elif warnings:
        assessment = "REVIEW_REQUIRED"
        explanation = "The video score is below the threshold, but coverage or frame evidence requires review. Authenticity is undetermined."
    else:
        assessment = "NO_DEEPFAKE_EVIDENCE"
        explanation = "This model did not detect sufficient facial manipulation evidence. A low score does not establish that the video is real or exclude AI generation."
    return dict(assessment=assessment, explanation=explanation, warnings=warnings,
                binary_prediction=binary, frame_conflict=conflict)
