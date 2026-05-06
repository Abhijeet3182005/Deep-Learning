# ============================================================
# app.py — Streamlit Web App for CIFAR-10 Image Classification
# ============================================================
# Run with:  streamlit run app.py
# ============================================================

import os
import streamlit as st
import numpy as np
from PIL import Image

# Import our inference helpers
from predict_onnx import load_session, predict, CLASSES

# ── Page Config ──────────────────────────────────────────────
st.set_page_config(
    page_title="CIFAR-10 Classifier",
    page_icon="🔍",
    layout="centered",
)

# ── Custom CSS for a clean look ──────────────────────────────
st.markdown("""
<style>
    .main-title  { font-size: 2.2rem; font-weight: 700; text-align: center; }
    .sub-title   { text-align: center; color: #888; margin-bottom: 1.5rem; }
    .result-box  {
        background: #1e1e2e;
        border-radius: 12px;
        padding: 1.5rem 2rem;
        margin-top: 1rem;
    }
    .label-text  { font-size: 1.6rem; font-weight: 700; color: #a6e3a1; }
    .conf-text   { font-size: 1.1rem; color: #cdd6f4; }
    .note        { font-size: 0.8rem; color: #888; margin-top: 0.5rem; }
</style>
""", unsafe_allow_html=True)

# ── Title ────────────────────────────────────────────────────
st.markdown('<p class="main-title">🔍 CIFAR-10 Image Classifier</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-title">Upload an image — the model will predict which of the '
    '10 CIFAR-10 categories it belongs to.</p>',
    unsafe_allow_html=True
)

# ── CIFAR-10 label legend ────────────────────────────────────
with st.expander("📋 Supported classes"):
    cols = st.columns(5)
    icons = ["✈️","🚗","🐦","🐱","🦌","🐶","🐸","🐴","🚢","🚚"]
    for i, (cls, icon) in enumerate(zip(CLASSES, icons)):
        cols[i % 5].markdown(f"{icon} **{cls}**")

st.divider()

# ── Load ONNX model (cached so it loads only once) ───────────
ONNX_PATH = "model.onnx"

@st.cache_resource(show_spinner="Loading ONNX model …")
def get_session():
    if not os.path.exists(ONNX_PATH):
        return None
    return load_session(ONNX_PATH)

session = get_session()

if session is None:
    st.error(
        f"⚠️  **model.onnx not found.**\n\n"
        "Please run the following commands first:\n"
        "```\n"
        "python train.py\n"
        "python convert_to_onnx.py\n"
        "```"
    )
    st.stop()

# ── File Uploader ────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Choose an image (JPG / PNG / WEBP):",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded_file is not None:

    # ── Display uploaded image ────────────────────────────────
    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown("**📷 Uploaded Image**")
        # Show a larger display version (original size)
        display_img = image.copy()
        display_img.thumbnail((300, 300))          # cap display size
        st.image(display_img, use_container_width=False)
        st.markdown(
            f'<p class="note">Original size: {image.width}×{image.height} px → '
            f'resized to 32×32 for inference</p>',
            unsafe_allow_html=True
        )

    with col2:
        st.markdown("**🔎 Prediction**")
        with st.spinner("Running inference …"):
            label, confidence, all_probs = predict(image, session)

        # Main result box
        st.markdown(f"""
        <div class="result-box">
            <p class="label-text">🏷️ {label.upper()}</p>
            <p class="conf-text">Confidence: <strong>{confidence*100:.1f}%</strong></p>
        </div>
        """, unsafe_allow_html=True)

        # Confidence bar
        st.progress(float(confidence))

    st.divider()

    # ── All-class probability bar chart ──────────────────────
    st.markdown("**📊 All Class Probabilities**")
    prob_data = {cls: round(prob * 100, 2) for cls, prob in zip(CLASSES, all_probs)}

    # Highlight the top prediction
    bar_colors = ["#a6e3a1" if cls == label else "#89b4fa" for cls in CLASSES]

    # Use st.bar_chart via a dict (simple approach)
    import pandas as pd
    df = pd.DataFrame(
        {"Probability (%)": list(prob_data.values())},
        index=list(prob_data.keys())
    )
    st.bar_chart(df, color="#89b4fa")

    # Table view
    with st.expander("📋 Show raw probabilities"):
        for cls, prob in sorted(prob_data.items(), key=lambda x: -x[1]):
            bar_len = int(prob / 100 * 25)
            bar     = "█" * bar_len + "░" * (25 - bar_len)
            marker  = " ← predicted" if cls == label else ""
            st.code(f"{cls:<12} {prob:5.2f}%  {bar}{marker}", language=None)

else:
    # Placeholder hint
    st.info(
        "👆 Upload any image above to see the CIFAR-10 classification result.\n\n"
        "**Tip:** The model works best with clear photos of the 10 supported classes "
        "(airplane, car, bird, cat, deer, dog, frog, horse, ship, truck)."
    )

# ── Footer ────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<center><small>Built with PyTorch · ONNX Runtime · Streamlit</small></center>",
    unsafe_allow_html=True,
)
