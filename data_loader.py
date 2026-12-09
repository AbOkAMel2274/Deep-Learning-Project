
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# ----------------------------------------------------------------------
# 1) Config (all constants in one place)
# ----------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
SPLIT_FILE = ROOT / "data" / "split.csv"
OUTPUT_DIR = ROOT / "outputs"

IMG_SIZE = 128
MEAN = [0.5, 0.5, 0.5]          # replace with compute_stats.py output if you want
STD = [0.5, 0.5, 0.5]
FLIP_PROB = 0.5
BRIGHTNESS = 0.2

BATCH_SIZE = 32
NUM_WORKERS = 2                 # use 0 if you get errors on Windows
SEED = 42

CLASS_NAMES = ["no_defect", "defect"]       # index = label
VALID_SPLITS = ("train", "val", "test")
CSV_COLUMNS = ("image_path", "label", "split")

# If some images listed in split.csv are not on this machine (e.g. a small sample of the
# dataset was shared), skip them with a warning instead of crashing. Set to False on the
# full dataset if you want a missing file to be a hard error.
ALLOW_MISSING_FILES = True
_WARNED = set()


# ----------------------------------------------------------------------
# 2) Transforms (augmentation ONLY in the train transform)
# ----------------------------------------------------------------------
def get_train_transform():
    """Resize + random flips + brightness jitter + tensor + normalize."""
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=FLIP_PROB),
        transforms.RandomVerticalFlip(p=FLIP_PROB),
        transforms.ColorJitter(brightness=BRIGHTNESS),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def get_eval_transform():
    """Deterministic. Used for val, test and inference (predict.py / app.py)."""
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def denormalize(tensor):
    """Undo Normalize so a tensor can be shown/saved as an image.
    Works on (C,H,W) or (B,C,H,W). Useful for the Grad-CAM overlay (Member 6)."""
    mean = torch.tensor(MEAN, dtype=tensor.dtype, device=tensor.device)
    std = torch.tensor(STD, dtype=tensor.dtype, device=tensor.device)
    shape = (1, -1, 1, 1) if tensor.dim() == 4 else (-1, 1, 1)
    return (tensor * std.view(shape) + mean.view(shape)).clamp(0, 1)


# ----------------------------------------------------------------------
# 3) Dataset
# ----------------------------------------------------------------------
class MetalDataset(Dataset):
    """One split ('train' / 'val' / 'test') of split.csv."""

    def __init__(self, split, transform, csv_path=SPLIT_FILE, root=ROOT):
        if split not in VALID_SPLITS:
            raise ValueError(f"Unknown split '{split}', expected one of {VALID_SPLITS}")
        csv_path = Path(csv_path)
        if not csv_path.is_file():
            raise FileNotFoundError(
                f"{csv_path} not found. Run prepare_data.py (Member 1) first.")

        df = pd.read_csv(csv_path)
        missing = set(CSV_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"split.csv is missing columns: {sorted(missing)}")

        df = df[df["split"] == split].reset_index(drop=True)
        if df.empty:
            raise ValueError(f"No rows for split '{split}' in {csv_path}")

        self.root = Path(root)
        exists = df["image_path"].map(lambda p: (self.root / p).is_file())
        n_missing = int((~exists).sum())
        if n_missing:
            if not ALLOW_MISSING_FILES:
                raise FileNotFoundError(
                    f"{n_missing}/{len(df)} images of split '{split}' are missing on disk.")
            if split not in _WARNED:     # warn once per split
                _WARNED.add(split)
                warnings.warn(f"[{split}] {n_missing}/{len(df)} images listed in split.csv are "
                              f"not on disk -> using the remaining {int(exists.sum())}.",
                              stacklevel=2)
            df = df[exists].reset_index(drop=True)
            if df.empty:
                raise ValueError(f"No images of split '{split}' found on disk.")

        self.df = df
        self.n_missing = n_missing
        self.split = split
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        # image_path is relative to the project root (posix style)
        image = Image.open(self.root / row["image_path"]).convert("RGB")
        return self.transform(image), int(row["label"])

    def labels(self):
        """List of all labels (no image loading)."""
        return self.df["label"].astype(int).tolist()

    def class_counts(self):
        """{'no_defect': n0, 'defect': n1}"""
        counts = self.df["label"].value_counts()
        return {name: int(counts.get(i, 0)) for i, name in enumerate(CLASS_NAMES)}

    def image_path(self, idx):
        return self.root / self.df.iloc[idx]["image_path"]


# ----------------------------------------------------------------------
# 4) DataLoaders
# ----------------------------------------------------------------------
def _seed_worker(worker_id):
    """Make augmentation reproducible inside DataLoader workers."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_datasets(csv_path=SPLIT_FILE):
    """Return (train_ds, val_ds, test_ds)."""
    return (MetalDataset("train", get_train_transform(), csv_path),
            MetalDataset("val", get_eval_transform(), csv_path),
            MetalDataset("test", get_eval_transform(), csv_path))


def get_loaders(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, csv_path=SPLIT_FILE,
                seed=SEED):
    """Return (train_loader, val_loader, test_loader). shuffle only for train."""
    train_ds, val_ds, test_ds = get_datasets(csv_path)
    pin = torch.cuda.is_available()
    generator = torch.Generator().manual_seed(seed)

    common = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=pin,
                  worker_init_fn=_seed_worker)
    train_loader = DataLoader(train_ds, shuffle=True, generator=generator, **common)
    val_loader = DataLoader(val_ds, shuffle=False, **common)
    test_loader = DataLoader(test_ds, shuffle=False, **common)
    return train_loader, val_loader, test_loader


def get_class_weights(csv_path=SPLIT_FILE):
    """Optional weights for CrossEntropyLoss(weight=...). The Severstal split is roughly
    balanced, so Member 4 doesn't need it by default."""
    counts = MetalDataset("train", get_eval_transform(), csv_path).class_counts()
    total = sum(counts.values())
    weights = [total / (len(CLASS_NAMES) * counts[name]) for name in CLASS_NAMES]
    return torch.tensor(weights, dtype=torch.float32)


if __name__ == "__main__":
    # Quick check: python data_loader.py
    train_loader, val_loader, test_loader = get_loaders(num_workers=0)
    for name, loader in [("train", train_loader), ("val", val_loader), ("test", test_loader)]:
        print(f"{name:<6} images={len(loader.dataset):<6} {loader.dataset.class_counts()}")
    images, labels = next(iter(train_loader))
    print("\nBatch images:", tuple(images.shape), images.dtype)
    print("Batch labels:", tuple(labels.shape), labels.dtype)
