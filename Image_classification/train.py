# ============================================================
# train.py — Train a simple CNN on CIFAR-10 using PyTorch
# ============================================================

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

# ── 1. Hyperparameters ──────────────────────────────────────
BATCH_SIZE  = 64
EPOCHS      = 3          # keep short for fast execution
LEARNING_RATE = 0.001
MODEL_SAVE_PATH = "model.pth"

# CIFAR-10 class names (order matters — used in inference too)
CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# ── 2. Data Loading ─────────────────────────────────────────
# Normalize with CIFAR-10 mean/std for faster convergence
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.4914, 0.4822, 0.4465),
        std =(0.2023, 0.1994, 0.2010)
    )
])

print("Downloading / loading CIFAR-10 dataset …")
train_dataset = torchvision.datasets.CIFAR10(
    root="./data", train=True, download=True, transform=transform
)
train_loader = torch.utils.data.DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
)

# ── 3. Model Definition ─────────────────────────────────────
class SimpleCNN(nn.Module):
    """
    Conv → ReLU → Pool → Conv → ReLU → Pool → Flatten → FC → FC
    Input : (B, 3, 32, 32)
    Output: (B, 10)  — 10 CIFAR-10 classes
    """
    def __init__(self):
        super(SimpleCNN, self).__init__()

        # Feature extractor
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),  # → (B,32,32,32)
            nn.ReLU(),
            nn.MaxPool2d(2, 2),                          # → (B,32,16,16)

            nn.Conv2d(32, 64, kernel_size=3, padding=1), # → (B,64,16,16)
            nn.ReLU(),
            nn.MaxPool2d(2, 2),                          # → (B,64,8,8)
        )

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Flatten(),                # → (B, 64*8*8) = (B, 4096)
            nn.Linear(64 * 8 * 8, 512),
            nn.ReLU(),
            nn.Linear(512, 10),          # → (B, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# ── 4. Training Loop ────────────────────────────────────────
def train():
    device = torch.device("cpu")          # CPU-only as required
    model  = SimpleCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print(f"\nTraining on {device} for {EPOCHS} epoch(s) …\n")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss    = 0.0
        correct = total = 0

        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss    = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted  = outputs.max(1)
            total   += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            # Print progress every 200 batches
            if (batch_idx + 1) % 200 == 0:
                print(
                    f"  Epoch [{epoch}/{EPOCHS}]  "
                    f"Batch [{batch_idx+1}/{len(train_loader)}]  "
                    f"Loss: {running_loss/(batch_idx+1):.4f}  "
                    f"Acc: {100.*correct/total:.2f}%"
                )

        epoch_loss = running_loss / len(train_loader)
        epoch_acc  = 100. * correct / total
        print(f"\n✔ Epoch {epoch} complete — Loss: {epoch_loss:.4f}  Acc: {epoch_acc:.2f}%\n")

    # ── 5. Save Model ────────────────────────────────────────
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"Model saved → {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    train()
