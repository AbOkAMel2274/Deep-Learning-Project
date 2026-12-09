"""End-to-end Severstal binary metal-defect classification pipeline.

Expected project layout:
    Deep_Learning/
      metal_full.py
      severstal-steel-defect-detection/
        train.csv
        train_images/
        test_images/                 # not used: Kaggle test labels are unavailable

Run:
    python3 metal_full.py

This script creates a stratified 70/15/15 split from the labeled train_images,
trains MetalCNN, saves the best validation checkpoint, and evaluates once on
our held-out test split. It does NOT train on Kaggle's unlabeled test_images.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# ============================================================================
# 1. CONFIGURATION
# ============================================================================
ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "severstal-steel-defect-detection"
IMAGE_DIR = DATASET_DIR / "train_images"
ANNOTATIONS_CSV = DATASET_DIR / "train.csv"
OUTPUT_DIR = ROOT / "outputs"
CHECKPOINT_PATH = OUTPUT_DIR / "best_metal_cnn.pth"
HISTORY_PATH = OUTPUT_DIR / "training_history.json"

IMAGE_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
DROPOUT = 0.3
NUM_WORKERS = 0  # safe default for macOS; increase only if needed
SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
CLASS_NAMES = ["no_defect", "defect"]  # 0, 1

# Initial normalization. Can be replaced later with mean/std calculated from train only.
MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)


# ============================================================================
# 2. REPRODUCIBILITY AND DEVICE
# ============================================================================
def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    # Apple Silicon acceleration when available; otherwise CUDA or CPU.
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ============================================================================
# 3. DATASET LABEL CREATION AND STRATIFIED SPLITTING
# ============================================================================
def build_binary_labels() -> pd.DataFrame:
    """Create one row per labeled training image.

    In Severstal train.csv, each non-empty EncodedPixels entry represents a
    defect annotation. An image is binary label 1 if ANY defect row exists;
    otherwise it is label 0. The original ClassId annotations remain in train.csv.
    """
    if not ANNOTATIONS_CSV.is_file():
        raise FileNotFoundError(f"Cannot find annotation CSV: {ANNOTATIONS_CSV}")
    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(f"Cannot find training image folder: {IMAGE_DIR}")

    annotations = pd.read_csv(ANNOTATIONS_CSV)
    required = {"ImageId", "EncodedPixels"}
    missing = required - set(annotations.columns)
    if missing:
        raise ValueError(f"train.csv is missing required columns: {sorted(missing)}")

    has_defect = annotations["EncodedPixels"].notna() & annotations["EncodedPixels"].astype(str).str.strip().ne("")
    defective_names = set(annotations.loc[has_defect, "ImageId"].astype(str))

    image_paths = sorted(
        p for p in IMAGE_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    )
    if not image_paths:
        raise RuntimeError(f"No images found in {IMAGE_DIR}")

    rows = []
    missing_annotated_files = []
    for path in image_paths:
        rows.append({
            "image_path": path.relative_to(ROOT).as_posix(),
            "label": int(path.name in defective_names),
        })

    available_names = {p.name for p in image_paths}
    missing_annotated_files = sorted(defective_names - available_names)
    if missing_annotated_files:
        raise RuntimeError(
            f"{len(missing_annotated_files)} annotated image names are absent from train_images. "
            f"Example: {missing_annotated_files[:5]}"
        )

    df = pd.DataFrame(rows)
    counts = df["label"].value_counts().to_dict()
    if len(counts) < 2:
        raise ValueError(f"Need both classes for binary classification; found counts={counts}")

    print("\nDATASET SUMMARY")
    print("-" * 55)
    print(f"Labeled training images: {len(df):,}")
    print(f"No defect (0):          {(df.label == 0).sum():,}")
    print(f"Defect (1):             {(df.label == 1).sum():,}")
    print("Note: Kaggle test_images are intentionally not used.")
    return df


def make_splits(df: pd.DataFrame) -> pd.DataFrame:
    """Create stratified 70/15/15 splits without image leakage."""
    train_df, temporary_df = train_test_split(
        df, test_size=(VAL_RATIO + TEST_RATIO), random_state=SEED,
        stratify=df["label"]
    )
    relative_test = TEST_RATIO / (VAL_RATIO + TEST_RATIO)
    val_df, test_df = train_test_split(
        temporary_df, test_size=relative_test, random_state=SEED,
        stratify=temporary_df["label"]
    )
    train_df = train_df.assign(split="train")
    val_df = val_df.assign(split="val")
    test_df = test_df.assign(split="test")
    result = pd.concat([train_df, val_df, test_df], ignore_index=True)
    result = result.sample(frac=1, random_state=SEED).reset_index(drop=True)

    data_dir = ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(data_dir / "split.csv", index=False)
    print("\nSTRATIFIED SPLIT")
    print("-" * 55)
    for split in ("train", "val", "test"):
        part = result[result.split == split]
        print(f"{split:>5}: {len(part):>6,} | normal={(part.label == 0).sum():,} | defect={(part.label == 1).sum():,}")
    return result


# ============================================================================
# 4. TRANSFORMS AND PYTORCH DATASET / DATALOADERS
# ============================================================================
def make_transforms() -> Tuple[transforms.Compose, transforms.Compose]:
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    evaluation_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train_transform, evaluation_transform


class MetalDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform=None):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        image_path = ROOT / row["image_path"]
        with Image.open(image_path) as image_file:
            image = image_file.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, int(row["label"])


def create_loaders(split_df: pd.DataFrame):
    train_transform, eval_transform = make_transforms()
    train_df = split_df[split_df.split == "train"]
    val_df = split_df[split_df.split == "val"]
    test_df = split_df[split_df.split == "test"]

    pin_memory = torch.cuda.is_available()
    generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        MetalDataset(train_df, train_transform), batch_size=BATCH_SIZE,
        shuffle=True, num_workers=NUM_WORKERS, pin_memory=pin_memory,
        generator=generator,
    )
    val_loader = DataLoader(
        MetalDataset(val_df, eval_transform), batch_size=BATCH_SIZE,
        shuffle=False, num_workers=NUM_WORKERS, pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        MetalDataset(test_df, eval_transform), batch_size=BATCH_SIZE,
        shuffle=False, num_workers=NUM_WORKERS, pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader


# ============================================================================
# 5. YOUR CNN MODEL (integrated without changing its architecture)
# ============================================================================
class ConvBlock(nn.Module):
    """Convolution -> batch normalization -> ReLU -> max pooling."""
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class MetalCNN(nn.Module):
    """Three-block CNN that predicts normal vs defective metal images."""
    def __init__(self, num_classes: int = 2, dropout: float = 0.3) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1)")

        self.features = nn.Sequential(
            ConvBlock(3, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
        )
        self.pool = nn.AdaptiveMaxPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected input shaped (N, 3, H, W), received {tuple(x.shape)}")
        if x.shape[1] != 3:
            raise ValueError(f"Expected 3 RGB channels, received {x.shape[1]} channels")
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ============================================================================
# 6. TRAINING AND VALIDATION
# ============================================================================
def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    all_predictions = []
    all_targets = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device, dtype=torch.long)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * images.size(0)
        predictions = logits.argmax(dim=1)
        all_predictions.extend(predictions.detach().cpu().tolist())
        all_targets.extend(labels.detach().cpu().tolist())

    average_loss = total_loss / len(loader.dataset)
    accuracy = accuracy_score(all_targets, all_predictions)
    return average_loss, accuracy


def train_model(model, train_loader, val_loader, device):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    best_val_loss = float("inf")
    history: Dict[str, list] = {"train_loss": [], "train_accuracy": [], "val_loss": [], "val_accuracy": []}
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch [{epoch:02d}/{EPOCHS}] "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} lr={current_lr:.2e}",
            flush=True,
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_loss": best_val_loss,
                "image_size": IMAGE_SIZE,
                "class_names": CLASS_NAMES,
            }, CHECKPOINT_PATH)
            print(f"  Saved best checkpoint: {CHECKPOINT_PATH}")

    HISTORY_PATH.write_text(json.dumps(history, indent=2), encoding="utf-8")
    return history


# ============================================================================
# 7. FINAL HELD-OUT TEST EVALUATION
# ============================================================================
def evaluate_model(model, test_loader, device):
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Best checkpoint not found: {CHECKPOINT_PATH}")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    targets, predictions = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            logits = model(images.to(device))
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
            targets.extend(labels.tolist())

    print("\nFINAL TEST RESULTS (held-out split)")
    print("-" * 55)
    print(f"Accuracy: {accuracy_score(targets, predictions):.4f}")
    print("\nClassification report:")
    print(classification_report(targets, predictions, target_names=CLASS_NAMES, digits=4, zero_division=0))
    print("Confusion matrix (rows=true, columns=predicted):")
    print(confusion_matrix(targets, predictions))


# ============================================================================
# 8. MAIN: RUN THE COMPLETE PIPELINE
# ============================================================================
def main():
    set_seed()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print("=" * 70)
    print("SEVERSTAL METAL DEFECT CLASSIFICATION — FULL PIPELINE")
    print("=" * 70)
    print(f"Project root: {ROOT}")
    print(f"Device: {device}")

    # Dataset labels and split are rebuilt from the original CSV each run.
    labeled_df = build_binary_labels()
    split_df = make_splits(labeled_df)
    train_loader, val_loader, test_loader = create_loaders(split_df)

    # Verify a real batch before training.
    sample_images, sample_labels = next(iter(train_loader))
    print("\nDATALOADER CHECK")
    print(f"Images batch shape: {tuple(sample_images.shape)}")
    print(f"Labels batch shape: {tuple(sample_labels.shape)}")

    model = MetalCNN(num_classes=2, dropout=DROPOUT).to(device)
    print(f"\nTrainable parameters: {count_parameters(model):,}")
    print(f"Model output shape: {tuple(model(sample_images.to(device)).shape)}")

    print("\nSTARTING TRAINING")
    train_model(model, train_loader, val_loader, device)
    evaluate_model(model, test_loader, device)

    print("\nPipeline completed.")
    print(f"Best model: {CHECKPOINT_PATH}")
    print(f"Training history: {HISTORY_PATH}")
    print(f"Split CSV: {ROOT / 'data' / 'split.csv'}")


if __name__ == "__main__":
    main()
