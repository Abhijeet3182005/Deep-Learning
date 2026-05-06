# 🔍 CIFAR-10 Image Classifier
### PyTorch → ONNX Runtime → Streamlit

A beginner-friendly, end-to-end image classification project.
Train a CNN on CIFAR-10, export it to ONNX, and serve predictions via a Streamlit web app.

---

## 📁 Project Structure

```
project/
├── train.py             ← Step 1: Train the CNN
├── convert_to_onnx.py  ← Step 2: Export to ONNX
├── predict_onnx.py     ← Step 3: CLI inference / helper module
├── app.py              ← Step 4: Streamlit web app
├── requirements.txt    ← All pinned dependencies
├── model.pth           ← Created after Step 1
└── model.onnx          ← Created after Step 2
```

---

## ⚙️ Setup

### 1 — Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 2 — Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** `torch` is a large download (~200 MB). Be patient on slow connections.

---

## 🚀 Run Step-by-Step

### Step 1 — Train the CNN

```bash
python train.py
```

**What happens:**
- Downloads CIFAR-10 (~170 MB, one-time only, saved in `./data/`)
- Trains a simple CNN for 3 epochs (~5–15 min on CPU)
- Saves weights to `model.pth`

**Expected output:**
```
Downloading / loading CIFAR-10 dataset …
Training on cpu for 3 epoch(s) …
  Epoch [1/3]  Batch [200/782]  Loss: 1.7423  Acc: 35.48%
  ...
✔ Epoch 3 complete — Loss: 1.1234  Acc: 58.12%
Model saved → model.pth
```

> Accuracy of ~55–65% after 3 epochs is normal for a small CNN on CPU.

---

### Step 2 — Convert to ONNX

```bash
python convert_to_onnx.py
```

**What happens:**
- Loads `model.pth`
- Traces the model with a dummy input
- Exports to `model.onnx` (opset 11)
- Validates the ONNX graph

**Expected output:**
```
Loading weights from model.pth …
Model loaded ✔
Exporting to ONNX → model.onnx …
ONNX export complete ✔
ONNX model validation passed ✔
Done! Model saved at: model.onnx
```

---

### Step 3 — Test CLI inference (optional)

```bash
python predict_onnx.py path/to/any_image.jpg
```

**Expected output:**
```
───────────────────────────────────
  Predicted Class : CAT
  Confidence      : 72.45%
───────────────────────────────────

All class probabilities:
  airplane     2.11%  ██
  automobile   1.03%  █
  bird         4.22%  ████
  cat         72.45%  ██████████████████████
  ...
```

---

### Step 4 — Launch the Streamlit App

```bash
streamlit run app.py
```

Open your browser at: **http://localhost:8501**

**What you can do:**
1. Upload any image (JPG / PNG / WEBP)
2. See the predicted CIFAR-10 class + confidence
3. View a probability bar chart for all 10 classes

---

## 🐞 Common Errors & Fixes

| Error | Cause | Fix |
|-------|-------|-----|
| `ModuleNotFoundError: torch` | Dependencies not installed | Run `pip install -r requirements.txt` |
| `FileNotFoundError: model.pth` | Training not done yet | Run `python train.py` first |
| `FileNotFoundError: model.onnx` | Conversion not done yet | Run `python convert_to_onnx.py` |
| `RuntimeError: size mismatch` | Model architecture changed | Delete `model.pth` and retrain |
| `OSError: [Errno 28] No space left` | Disk full (CIFAR-10 download) | Free up ~500 MB disk space |
| `numpy` version conflict | Mixed numpy versions | Run `pip install numpy==1.26.4 --force-reinstall` |
| Streamlit port busy | Another process on 8501 | Run `streamlit run app.py --server.port 8502` |

---

## 🧠 CIFAR-10 Classes

| # | Class | # | Class |
|---|-------|---|-------|
| 0 | ✈️ airplane | 5 | 🐶 dog |
| 1 | 🚗 automobile | 6 | 🐸 frog |
| 2 | 🐦 bird | 7 | 🐴 horse |
| 3 | 🐱 cat | 8 | 🚢 ship |
| 4 | 🦌 deer | 9 | 🚚 truck |

---

## 📝 Notes

- **GPU**: Not required — everything runs on CPU.
- **Accuracy**: ~55–65% after 3 epochs. Add more epochs or augmentation for better results.
- **Image size**: Any uploaded image is automatically resized to 32×32 internally.
- **ONNX opset**: Set to 11 for maximum compatibility with `onnxruntime==1.18.0`.
