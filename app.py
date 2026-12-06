from pathlib import Path
import json
import tempfile
import streamlit as st
import torch
from PIL import Image
from src.utils import load_checkpoint
from src.inference import predict_pil, predict_video

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Deepfake Detection", page_icon="🛡️", layout="wide")
st.title("🛡️ Deepfake Image & Video Detection")
st.caption("Academic research prototype • REAL / FAKE screening")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_files = {
    "EfficientNet-B0": ROOT / "models" / "best_efficientnet_b0.pt",
    "MobileNetV3-Small": ROOT / "models" / "best_mobilenet_v3_small.pt",
}
available = {k: v for k, v in model_files.items() if v.exists()}
if not available:
    st.error("No model checkpoint found. Add your trained .pt files to the models/ folder.")
    st.info("This source-only ZIP does not include model weights or the raw dataset. See README.md.")
    st.stop()

choice = st.sidebar.selectbox("Select trained model", list(available))
metric_names = {
    "EfficientNet-B0": "efficientnet_b0_metrics.json",
    "MobileNetV3-Small": "mobilenet_v3_small_metrics.json",
}
metric_path = ROOT / "outputs" / metric_names[choice]
saved_metrics = {}
if metric_path.exists():
    try:
        saved_metrics = json.loads(metric_path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        saved_metrics = {}
default_threshold = float(saved_metrics.get("threshold", 0.5))
threshold = st.sidebar.slider(
    "Fake classification threshold", 0.05, 0.95,
    min(0.95, max(0.05, default_threshold)), 0.01,
    help="Use a threshold selected on validation data. Do not tune it against the test set."
)

@st.cache_resource
def get_model(path, device_name):
    return load_checkpoint(path, torch.device(device_name))

model, image_size, model_name = get_model(str(available[choice]), str(device))
st.sidebar.write(f"**Device:** {device}")
st.sidebar.write(f"**Checkpoint:** {model_name}")
st.sidebar.caption(f"Image and video predictions use the same selected threshold: {threshold:.2f}")

mode = st.radio("Choose media type", ["Image", "Video"], horizontal=True)
if mode == "Image":
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])
    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded image", width=360)
        if st.button("Analyze image", type="primary"):
            result = predict_pil(model, image, image_size, device, threshold)
            a, b = st.columns(2)
            a.metric("Prediction", result["label"])
            b.metric("Fake score", f"{result['fake_probability'] * 100:.2f}%")
            st.progress(result["fake_probability"])
            st.caption(f"Decision threshold: {threshold:.2f}")
            st.warning("This model was trained on video-derived frames. Image predictions are not independently validated as general AI-image detection.")
else:
    uploaded = st.file_uploader("Upload a video", type=["mp4", "mov", "avi", "mkv", "webm"])
    every = st.slider("Analyze every Nth frame", 5, 90, 30, 5)
    max_frames = st.slider("Maximum frames", 4, 48, 24, 4)
    if uploaded and st.button("Analyze video", type="primary"):
        suffix = Path(uploaded.name).suffix or ".mp4"
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded.getbuffer())
                temp_path = Path(tmp.name)
            with st.spinner("Extracting and analyzing frames..."):
                result = predict_video(
                    model, temp_path, image_size, device, every, max_frames, threshold
                )
            c1, c2, c3 = st.columns(3)
            c1.metric("Video prediction", result["label"])
            c2.metric("Mean fake score", f"{result['fake_probability'] * 100:.2f}%")
            c3.metric("Frames analyzed", result["frames_analyzed"])
            st.progress(result["fake_probability"])
            st.subheader("Frame-level results")
            st.line_chart([r["fake_probability"] for r in result["frame_results"]])
            st.dataframe(
                [{"Frame": i + 1, "Prediction": r["label"],
                  "Fake score": round(r["fake_probability"], 4)}
                 for i, r in enumerate(result["frame_results"])],
                use_container_width=True
            )
            st.info("The video score is the mean of sampled-frame scores; this is not temporal deepfake analysis.")
        except Exception as exc:
            st.error(f"Could not analyze this video: {exc}")
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

st.divider()
st.warning("Research prototype only. Predictions can be wrong and are not forensic proof of authenticity.")
st.caption("Analyze only media you have permission to use. Human review may still be required.")
