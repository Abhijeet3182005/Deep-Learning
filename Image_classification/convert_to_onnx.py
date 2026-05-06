# ============================================================
# convert_to_onnx.py — Convert trained PyTorch model → ONNX
# ============================================================
# Run AFTER train.py has produced model.pth
# ============================================================

import torch
import torch.nn as nn

PYTORCH_MODEL_PATH = "model.pth"
ONNX_MODEL_PATH    = "model.onnx"

# ── 1. Re-define the same architecture as in train.py ───────
#    (must match exactly so weights load correctly)
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 512),
            nn.ReLU(),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# ── 2. Load trained weights ──────────────────────────────────
print(f"Loading weights from {PYTORCH_MODEL_PATH} …")
model = SimpleCNN()
model.load_state_dict(torch.load(PYTORCH_MODEL_PATH, map_location="cpu"))
model.eval()   # IMPORTANT: set to eval mode before export
print("Model loaded ✔")

# ── 3. Create a dummy input matching CIFAR-10 shape ─────────
#    Shape: (batch=1, channels=3, height=32, width=32)
dummy_input = torch.randn(1, 3, 32, 32)

# ── 4. Export to ONNX ────────────────────────────────────────
print(f"\nExporting to ONNX → {ONNX_MODEL_PATH} …")
torch.onnx.export(
    model,
    dummy_input,
    ONNX_MODEL_PATH,

    export_params=True,          # store trained weights in the file
    opset_version=11,            # stable opset supported by onnxruntime
    do_constant_folding=True,    # optimize constant expressions

    input_names  = ["input"],    # name the input node
    output_names = ["output"],   # name the output node

    # Allow variable batch size at inference time
    dynamic_axes={
        "input" : {0: "batch_size"},
        "output": {0: "batch_size"},
    },
)
print("ONNX export complete ✔")

# ── 5. Quick validation with the onnx package ────────────────
try:
    import onnx
    onnx_model = onnx.load(ONNX_MODEL_PATH)
    onnx.checker.check_model(onnx_model)
    print("ONNX model validation passed ✔")
except ImportError:
    print("(onnx package not found — skipping validation; install it for extra safety)")
except Exception as e:
    print(f"ONNX validation warning: {e}")

print(f"\nDone! Model saved at: {ONNX_MODEL_PATH}")
