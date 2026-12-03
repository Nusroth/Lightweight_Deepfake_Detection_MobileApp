import os
import tempfile
import time

import streamlit as st

from detection_assessment import InsufficientFacesError
from predict_video_onnx import predict_video_onnx
from result_view import render_result

st.set_page_config(page_title="Deepfake Video Detector", page_icon="🎥", layout="centered")
st.title("🎥 Deepfake Video Detector")
st.write("Upload a facial video to check sampled faces for manipulation evidence.")
st.info(
    "This Celeb-DF model can miss newer face swaps and fully AI-generated videos. "
    "A low score cannot confirm that a video is real."
)

uploaded_video = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
if uploaded_video is None:
    st.info("Upload a video above to start the analysis.")
else:
    st.subheader("Uploaded video")
    st.text(uploaded_video.name)
    st.video(uploaded_video)
    if st.button("Analyze video", type="primary", width="stretch"):
        temp_path = None
        try:
            suffix = os.path.splitext(uploaded_video.name)[1]
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
                temp_file.write(uploaded_video.getbuffer())
                temp_path = temp_file.name
            start = time.perf_counter()
            with st.spinner("Analyzing sampled faces..."):
                result = predict_video_onnx(temp_path)
            result["video"] = uploaded_video.name
            render_result(result, time.perf_counter() - start)
        except InsufficientFacesError as error:
            st.warning(f"Inconclusive: {error}")
            st.write("There is insufficient facial evidence. This video has not been classified as real.")
        except Exception as error:
            st.error(f"Analysis failed: {error}")
        finally:
            if temp_path is not None and os.path.exists(temp_path):
                os.remove(temp_path)
