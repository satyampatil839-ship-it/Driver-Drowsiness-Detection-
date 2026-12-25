"""
Driver Drowsiness Detection - PyTorch Deep CNN Training
======================================================
Architecture: Custom Lightweight DrowsinessCNN
Dataset: UTA-RLDD (University of Texas at Arlington Real-Life Drowsiness Dataset)
Hardware Target: AMD Ryzen 7 5700U CPU (Optimized for multi-core inference & edge devices)

Categories:
    0: Active (Alert / Normal)
    1: Fatigue (Drowsy / Sleepy)
"""

from pathlib import Path
import time
import argparse

import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_fscore_support,
)

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

# -----------------------------------------------------------------------------
# Configuration & Hardware Tuning
# -----------------------------------------------------------------------------
DEFAULT_DATASET_DIR = Path.home() / "Downloads" / "archive (2)"
DEFAULT_IMAGE_SIZE = (64, 64)
BATCH_SIZE = 64
EPOCHS = 15
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

# Unleash 8 CPU cores for AMD Ryzen 7 5700U
NUM_CPU_THREADS = 8
try:
    torch.set_num_threads(NUM_CPU_THREADS)
except Exception:
    pass


# -----------------------------------------------------------------------------
# PyTorch Dataset Loader
# -----------------------------------------------------------------------------
class RLDDDataset(Dataset):
    """
    Dataset loader for UTA-RLDD image files specified in train.txt / val.txt manifests.
    """
    def __init__(self, manifest_file: Path, dataset_dir: Path, transform=None):
        self.image_paths = []
        self.labels = []
        self.transform = transform

        if not manifest_file.is_file():
            raise FileNotFoundError(f"Manifest file not found: {manifest_file}")

        with manifest_file.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                parts = line.strip().split()
                if len(parts) != 2:
                    continue
                rel_path, label_str = parts
                full_path = dataset_dir / rel_path

                if full_path.is_file():
                    self.image_paths.append(full_path)
                    self.labels.append(int(label_str))

        if len(self.image_paths) == 0:
            raise ValueError(f"No valid images found in {manifest_file}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]

        # Read image with OpenCV (BGR -> RGB)
        image = cv2.imread(str(img_path))
        if image is None:
            raise ValueError(f"Could not load image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform is not None:
            image = self.transform(image)
        else:
            # Fallback basic transform
            image = cv2.resize(image, DEFAULT_IMAGE_SIZE)
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0

        return image, torch.tensor(label, dtype=torch.long)


# -----------------------------------------------------------------------------
# PyTorch CNN Model Architecture
# -----------------------------------------------------------------------------
class DrowsinessCNN(nn.Module):
    """
    Lightweight 4-stage Convolutional Neural Network designed for low-latency
    inference on edge devices and CPUs while maintaining high feature extraction capability.
    """
    def __init__(self, num_classes=2, dropout_rate=0.4):
        super().__init__()
        
        # Feature Extractor
        self.features = nn.Sequential(
            # Stage 1: (3, 64, 64) -> (32, 32, 32)
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Stage 2: (32, 32, 32) -> (64, 16, 16)
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Stage 3: (64, 16, 16) -> (128, 8, 8)
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Stage 4: (128, 8, 8) -> (128, 4, 4)
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )

        # Decision Classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate * 0.75),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        features = self.features(x)
        logits = self.classifier(features)
        return logits


# -----------------------------------------------------------------------------
# Training & Evaluation Routines
# -----------------------------------------------------------------------------
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == targets).sum().item()
        total += targets.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)

            outputs = model(images)
            loss = criterion(outputs, targets)

            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)

            running_loss += loss.item() * images.size(0)
            correct += (preds == targets).sum().item()
            total += targets.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    val_loss = running_loss / total
    val_acc = correct / total
    return val_loss, val_acc, np.array(all_preds), np.array(all_targets), np.array(all_probs)


# -----------------------------------------------------------------------------
# Plotting Utilities
# -----------------------------------------------------------------------------
def plot_metrics(history, output_dir: Path):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss curve
    ax1.plot(epochs, history["train_loss"], "b-o", label="Training Loss")
    ax1.plot(epochs, history["val_loss"], "r--s", label="Validation Loss")
    ax1.set_title("Cross-Entropy Loss across Epochs", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Accuracy curve
    ax2.plot(epochs, [a * 100 for a in history["train_acc"]], "b-o", label="Training Accuracy (%)")
    ax2.plot(epochs, [a * 100 for a in history["val_acc"]], "g--^", label="Validation Accuracy (%)")
    ax2.set_title("Classification Accuracy (%)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plot_path = output_dir / "training_curves.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f"[+] Learning curves saved to: {plot_path}")


def plot_confusion(y_true, y_pred, class_names, output_dir: Path):
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(cmap="Blues", values_format="d", ax=ax)
    plt.title("Confusion Matrix - PyTorch CNN", fontsize=12, fontweight="bold")
    plt.tight_layout()
    cm_path = output_dir / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=200)
    plt.close()
    print(f"[+] Confusion matrix saved to: {cm_path}")


# -----------------------------------------------------------------------------
# Main Training Pipeline
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train PyTorch CNN for Driver Drowsiness Detection")
    parser.add_argument("--data_dir", type=str, default=str(DEFAULT_DATASET_DIR), help="Path to UTA-RLDD dataset")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE, help="Batch size")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Learning rate")
    args = parser.parse_args()

    dataset_dir = Path(args.data_dir)
    train_manifest = dataset_dir / "train.txt"
    val_manifest = dataset_dir / "val.txt"
    output_dir = Path(__file__).resolve().parent

    print("=" * 65)
    print(" DRIVER DROWSINESS DETECTION - PYTORCH DEEP CNN (STEP 1)")
    print("=" * 65)
    print(f"Dataset directory : {dataset_dir}")
    print(f"Output directory  : {output_dir}")

    # Verify device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Execution Device  : {device} (AMD Ryzen 7 5700U 8-Core CPU Optimization Active)")

    # Data Transforms: Augmentation for training, strict normalization for validation
    train_transform = T.Compose([
        T.ToPILImage(),
        T.Resize(DEFAULT_IMAGE_SIZE),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomRotation(degrees=10),
        T.ColorJitter(brightness=0.2, contrast=0.2),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    val_transform = T.Compose([
        T.ToPILImage(),
        T.Resize(DEFAULT_IMAGE_SIZE),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    print("\n[1/4] Loading training & validation datasets...")
    train_dataset = RLDDDataset(train_manifest, dataset_dir, transform=train_transform)
    val_dataset = RLDDDataset(val_manifest, dataset_dir, transform=val_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,  # Windows-friendly safe threading
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )

    class_counts_train = np.bincount(train_dataset.labels)
    class_counts_val = np.bincount(val_dataset.labels)
    print(f"  Training samples   : {len(train_dataset)} {dict(enumerate(class_counts_train))}")
    print(f"  Validation samples : {len(val_dataset)} {dict(enumerate(class_counts_val))}")

    # Build Model
    print("\n[2/4] Initializing DrowsinessCNN architecture...")
    model = DrowsinessCNN(num_classes=2, dropout_rate=0.4).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total trainable parameters: {total_params:,}")

    # Loss function with class weighting if slight imbalance exists
    weights = torch.tensor([1.0, 1.0], dtype=torch.float32).to(device)
    if len(class_counts_train) == 2 and class_counts_train[0] > 0 and class_counts_train[1] > 0:
        total_samples = len(train_dataset)
        w0 = total_samples / (2.0 * class_counts_train[0])
        w1 = total_samples / (2.0 * class_counts_train[1])
        weights = torch.tensor([w0, w1], dtype=torch.float32).to(device)
        print(f"  Class weights (Active/Fatigue): [{w0:.3f}, {w1:.3f}]")

    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    # Training Loop
    print("\n[3/4] Starting training loop...")
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    best_checkpoint_path = output_dir / "drowsiness_cnn_best.pth"

    start_total_time = time.time()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _, _ = validate(model, val_loader, criterion, device)
        scheduler.step(val_acc)
        elapsed = time.time() - t0

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        saved_flag = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            # Save checkpoint
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "input_size": DEFAULT_IMAGE_SIZE,
                "class_names": ["Active (0)", "Fatigue (1)"],
            }, best_checkpoint_path)
            saved_flag = "  ★ [BEST MODEL SAVED]"

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] "
            f"Train Loss: {train_loss:.4f} | Acc: {train_acc*100:6.2f}%  ||  "
            f"Val Loss: {val_loss:.4f} | Acc: {val_acc*100:6.2f}%  ||  "
            f"Time: {elapsed:4.1f}s | lr: {current_lr:.1e}{saved_flag}"
        )

    total_time = time.time() - start_total_time
    print(f"\n[+] Training finished in {total_time/60:.2f} minutes.")
    print(f"[+] Peak validation accuracy: {best_val_acc * 100:.2f}%")

    # Final Evaluation using best model checkpoint
    print("\n[4/4] Evaluating best model checkpoint on full validation set...")
    checkpoint = torch.load(best_checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    val_loss, val_acc, y_pred, y_true, y_probs = validate(model, val_loader, criterion, device)

    class_names = ["Active (0)", "Fatigue (1)"]
    print("\n" + "=" * 55)
    print(" FINAL CLASSIFICATION REPORT (PyTorch CNN)")
    print("=" * 55)
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    # Generate visual artifacts
    plot_metrics(history, output_dir)
    plot_confusion(y_true, y_pred, class_names, output_dir)

    print("\n" + "=" * 65)
    print(f"STEP 1 COMPLETE!")
    print(f"Model saved to: {best_checkpoint_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()
