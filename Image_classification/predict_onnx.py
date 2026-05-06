# ============================================================
# predict_onnx.py — Run inference with ONNX Runtime
# ============================================================
# Standalone inference module — also imported by app.py
# ============================================================

import numpy as np
import onnxruntime as ort
from PIL import Image

# ── Constants ────────────────────────────────────────────────
ONNX_MODEL_PATH = "model.onnx"

# Must match CIFAR-10 order used during training
CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# CIFAR-10 normalisation values (same as training transforms)
MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
STD  = np.array([0.2023, 0.1994, 0.2010], dtype=np.float32)


# ── 1. Load ONNX Session ─────────────────────────────────────
def load_session(model_path: str = ONNX_MODEL_PATH) -> ort.InferenceSession:
    """Create an ONNX Runtime inference session (CPU provider)."""
    session = ort.InferenceSession(
        model_path,
        providers=["CPUExecutionProvider"]
    )
    return session


# ── 2. Preprocess a PIL Image ────────────────────────────────
def preprocess(image: Image.Image) -> np.ndarray:
    """
    Convert a PIL image to the numpy tensor expected by the model.

    Steps:
      1. Resize to 32×32 (CIFAR-10 input size)
      2. Convert to RGB (handles grayscale / RGBA uploads)
      3. Scale pixel values to [0, 1]
      4. Normalize with CIFAR-10 mean & std
      5. Reshape to (1, 3, 32, 32)  — NCHW format
    """
    image = image.convert("RGB")
    image = image.resize((32, 32), Image.BILINEAR)

    # PIL → numpy float32 in [0, 1]
    img_array = np.array(image, dtype=np.float32) / 255.0  # (32,32,3)

    # Normalize
    img_array = (img_array - MEAN) / STD                   # (32,32,3)

    # HWC → CHW → NCHW
    img_array = img_array.transpose(2, 0, 1)               # (3,32,32)
    img_array = np.expand_dims(img_array, axis=0)           # (1,3,32,32)

    return img_array


# ── 3. Run Inference ─────────────────────────────────────────
def predict(image: Image.Image, session: ort.InferenceSession):
    """
    Returns:
        class_label  (str)   — e.g. "cat"
        confidence   (float) — probability 0–1, e.g. 0.87
        all_probs    (list)  — probability for each of 10 classes
    """
    input_tensor = preprocess(image)

    # Get the name of the first input node
    input_name = session.get_inputs()[0].name

    # Run forward pass
    outputs = session.run(None, {input_name: input_tensor})
    logits  = outputs[0][0]  # shape: (10,)

    # Softmax to convert logits → probabilities
    exp_logits = np.exp(logits - logits.max())   # numerically stable
    probs      = exp_logits / exp_logits.sum()

    predicted_idx = int(np.argmax(probs))
    class_label   = CLASSES[predicted_idx]
    confidence    = float(probs[predicted_idx])
    all_probs     = [float(p) for p in probs]

    return class_label, confidence, all_probs


# ── 4. Quick CLI test ────────────────────────────────────────
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python predict_onnx.py <image_path>")
        print("Example: python predict_onnx.py test_image.jpg")
        sys.exit(1)

    image_path = sys.argv[1]
    print(f"Loading image: {image_path}")

    try:
        img = Image.open(image_path)
    except FileNotFoundError:
        print(f"Error: File '{image_path}' not found.")
        sys.exit(1)

    print(f"Loading ONNX model: {ONNX_MODEL_PATH}")
    sess = load_session()

    label, conf, all_probs = predict(img, sess)

    print(f"\n{'─'*35}")
    print(f"  Predicted Class : {label.upper()}")
    print(f"  Confidence      : {conf*100:.2f}%")
    print(f"{'─'*35}")
    print("\nAll class probabilities:")
    for cls, prob in zip(CLASSES, all_probs):
        bar = "█" * int(prob * 30)
        print(f"  {cls:<12} {prob*100:5.2f}%  {bar}")
