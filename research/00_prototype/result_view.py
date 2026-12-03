"""Presentation of the detector's evidence, separate from inference."""
import json
import streamlit as st


def render_result(result, processing_time):
    st.divider()
    st.subheader("Analysis result")
    assessment = result["assessment"]
    if assessment == "SUSPECTED_DEEPFAKE":
        st.error("Possible facial manipulation detected")
    elif assessment == "REVIEW_REQUIRED":
        st.warning("Inconclusive — review required")
    else:
        st.info("No strong manipulation evidence detected — authenticity undetermined")
    st.write(result["explanation"])
    for warning in result["warnings"]:
        st.warning(warning)

    score_col, threshold_col = st.columns(2)
    score_col.metric("Model fake score", f"{result['fake_probability']:.6g}")
    threshold_col.metric("Video decision threshold", f"{result['threshold']:.6g}")
    st.caption(
        "Scores range from 0 to 1. They are model outputs, not calibrated probabilities "
        "that arbitrary uploaded videos are fake. Values near zero, including numerical "
        "zeros from the runtime, do not establish authenticity."
    )
    faces_col, time_col = st.columns(2)
    faces_col.metric("Faces used for video score", result["faces_used"])
    time_col.metric("Processing time", f"{processing_time:.2f} sec")

    st.subheader("Frame evidence")
    st.dataframe(result["frame_diagnostics"], hide_index=True)
    st.caption(
        "Up to eight positions are sampled. Up to four usable faces contribute to the "
        "video score by averaging logits before sigmoid. Other frame scores are diagnostics. "
        "A high individual frame score is a review signal, not a validated video verdict."
    )
    missed = sorted(set(result["sampled_frame_indices"]) - {
        row["frame_index"] for row in result["frame_diagnostics"]
    })
    if missed:
        st.write("Sampled frames without a usable face: " + ", ".join(map(str, missed)))

    st.subheader("Model scope")
    st.write("MobileNetV3-Large · Celeb-DF · seed 42 · 224 × 224 face crops · ONNX Runtime")
    st.write(
        "This model checks the largest face in sampled frames. It does not verify the "
        "whole video's authenticity, audio, or every face. The saved local validation "
        "missed 3/3 HyperSwap and 3/3 fully generated videos at the original threshold."
    )
    st.download_button(
        "Download diagnostic report",
        data=json.dumps(result, indent=2, allow_nan=False),
        file_name="deepfake_diagnostics.json",
        mime="application/json",
    )
