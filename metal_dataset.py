"""Merged Severstal binary classification data pipeline. Run from any working directory."""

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
NUM_WORKERS = 0                 # use 0 if you get errors on Windows
SEED = 42

CLASS_NAMES = ["no_defect", "defect"]       # index = label
VALID_SPLITS = ("train", "val", "test")
CSV_COLUMNS = ("image_path", "label", "split")

# If some images listed in split.csv are not on this machine (e.g. a small sample of the
# dataset was shared), skip them with a warning instead of crashing. Set to False on the
# full dataset if you want a missing file to be a hard error.
ALLOW_MISSING_FILES = False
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





from pathlib import Path
import pandas as pd
import shutil

# Project paths
BASE_DIR = ROOT

SOURCE_DIR = BASE_DIR / "severstal" / "train_images"
CSV_PATH = BASE_DIR / "severstal" / "train.csv"

DEFECT_DIR = BASE_DIR / "data" / "raw" / "defect"
NORMAL_DIR = BASE_DIR / "data" / "raw" / "no_defect"

def import_dataset():
    # Create output directories
    DEFECT_DIR.mkdir(parents=True, exist_ok=True)
    NORMAL_DIR.mkdir(parents=True, exist_ok=True)

    # Read annotations
    df = pd.read_csv(CSV_PATH)

    # Select rows containing actual defects
    valid_annotations = df[
        df["EncodedPixels"].fillna("").str.strip().ne("")
    ]

    # Get unique defective image names
    defect_images = set(valid_annotations["ImageId"])

    # Get all training images
    all_images = sorted(
        p for p in SOURCE_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in
        {".jpg", ".jpeg", ".png", ".bmp"}
    )

    if not all_images:
        raise RuntimeError("No training images found.")

    # Check that annotated images exist
    missing = defect_images - {p.name for p in all_images}

    if missing:
        raise RuntimeError(
            f"{len(missing)} annotated images are missing."
        )

    defect_count = 0
    normal_count = 0

    print("=" * 50)
    print("METAL DEFECT DATASET IMPORT")
    print("=" * 50)

    # Separate images
    for index, image in enumerate(all_images, start=1):

        if image.name in defect_images:
            destination = DEFECT_DIR / image.name
            opposite = NORMAL_DIR / image.name
            defect_count += 1

        else:
            destination = NORMAL_DIR / image.name
            opposite = DEFECT_DIR / image.name
            normal_count += 1

        if opposite.exists():
            raise RuntimeError(
                f"Conflicting destination: {opposite}"
            )

        shutil.copy2(image, destination)

        if index % 500 == 0 or index == len(all_images):
            print(f"Processed: {index}/{len(all_images)}")

    # Final report
    total = defect_count + normal_count

    print("\n" + "=" * 50)
    print("DATASET IMPORT COMPLETED")
    print("=" * 50)

    print(f"Annotation records : {len(df)}")
    print(f"Total images       : {total}")
    print(f"Defect images      : {defect_count}")
    print(f"No defect images   : {normal_count}")

    print(f"Defect ratio       : {defect_count / total:.2%}")
    print(f"No defect ratio    : {normal_count / total:.2%}")

    print("=" * 50)



from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import json
import random
import warnings

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / 'data' / 'raw'
SPLIT_FILE = ROOT / 'data' / 'split.csv'
REPORT_FILE = ROOT / 'data' / 'preparation_report.json'
SEED = 42
CLASS_TO_LABEL = {'no_defect': 0, 'defect': 1}
SPLIT_RATIOS = {'train': 70, 'val': 15, 'test': 15}
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def is_valid_image(path):
    """Return True only if Pillow can verify and fully decode the image."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('error', Image.DecompressionBombWarning)
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                image.load()
        return True
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError,
            Image.DecompressionBombWarning):
        return False


def image_fingerprint(path):
    """Hash decoded RGB pixels and dimensions to find exact visual copies."""
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert('RGB')
        digest = hashlib.sha256()
        digest.update(f'{image.width}x{image.height}:'.encode('ascii'))
        digest.update(image.tobytes())
    return digest.hexdigest()


def relative_path(path):
    return path.relative_to(ROOT).as_posix()


def scan_images():
    """Inspect both folders, without modifying any source image."""
    by_hash = defaultdict(list)
    report = {'seed': SEED, 'class_to_label': CLASS_TO_LABEL,
              'target_percentages': SPLIT_RATIOS, 'raw_candidates': {},
              'invalid_images': [], 'ignored_files': [],
              'duplicates': [], 'label_conflicts': []}
    for name, label in CLASS_TO_LABEL.items():
        folder = RAW_DIR / name
        if not folder.is_dir():
            raise ValueError(f'Missing class folder: {folder}')
        count = 0
        for path in sorted(folder.rglob('*')):
            if not path.is_file():
                continue
            rel = relative_path(path)
            if path.suffix.lower() not in EXTENSIONS:
                report['ignored_files'].append(rel)
                continue
            count += 1
            if not is_valid_image(path):
                report['invalid_images'].append(rel)
                continue
            try:
                fingerprint = image_fingerprint(path)
            except (OSError, ValueError, SyntaxError) as exc:
                report['invalid_images'].append(rel)
                continue
            by_hash[fingerprint].append({'image_path': rel, 'label': label})
        report['raw_candidates'][name] = count

    records = []
    for group in by_hash.values():
        if len({row['label'] for row in group}) > 1:
            # Conflicting copies are quarantined logically; no label is guessed.
            report['label_conflicts'].append(group)
            continue
        records.append(group[0])
        for copy in group[1:]:
            report['duplicates'].append({'kept': group[0]['image_path'],
                                         'excluded': copy['image_path']})
    return records, report


def split_counts(n):
    """Calculate 70/15/15 distribution."""

    if n < 3:
        raise ValueError(
            "Each class must contain at least 3 valid images."
        )

    names = list(SPLIT_RATIOS)

    counts = {
        name: n * SPLIT_RATIOS[name] // 100
        for name in names
    }

    order = sorted(
        names,
        key=lambda name: -(n * SPLIT_RATIOS[name] % 100)
    )

    for name in order[:n - sum(counts.values())]:
        counts[name] += 1

    for name in names:
        if counts[name] == 0:
            donor = max(names, key=lambda key: counts[key])
            counts[donor] -= 1
            counts[name] += 1

    return counts


def stratified_split(records, seed=SEED):
    """Split each class independently."""

    rng = random.Random(seed)
    output = []

    for name, label in CLASS_TO_LABEL.items():

        rows = sorted(
            (row for row in records if row["label"] == label),
            key=lambda row: row["image_path"]
        )

        rng.shuffle(rows)

        counts = split_counts(len(rows))

        offset = 0

        for split, count in counts.items():

            for row in rows[offset:offset + count]:

                output.append({
                    **row,
                    "split": split
                })

            offset += count

    return output


def write_report(report):

    REPORT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_FILE.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )


def prepare_dataset():

    print("=" * 60)
    print("METAL DEFECT DATA PREPARATION")
    print("=" * 60)

    print("\nScanning and validating images...", flush=True)

    records, report = scan_images()

    print("Image scanning completed.")

    report["unique_valid_per_class"] = {
        name: sum(
            row["label"] == label
            for row in records
        )
        for name, label in CLASS_TO_LABEL.items()
    }

    print("Applying stratified splitting...")

    try:
        rows = stratified_split(records)

    except ValueError as exc:

        report["status"] = "failed"
        report["error"] = str(exc)
        write_report(report)

        raise

    counts = Counter(
        (row["split"], row["label"])
        for row in rows
    )

    report["split_counts"] = {
        split: {
            name: counts[split, label]
            for name, label in CLASS_TO_LABEL.items()
        }
        for split in SPLIT_RATIOS
    }

    report["total_retained"] = len(rows)
    report["status"] = "success"

    SPLIT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    tmp = SPLIT_FILE.with_suffix(".csv.tmp")

    with tmp.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "image_path",
                "label",
                "split"
            ]
        )

        writer.writeheader()
        writer.writerows(rows)

    tmp.replace(SPLIT_FILE)

    write_report(report)

    print("\n" + "=" * 60)
    print("DATA PREPARATION REPORT")
    print("=" * 60)

    print(f"Valid unique images: {len(rows)}")
    print(f"Invalid images: {len(report['invalid_images'])}")
    print(f"Duplicate copies: {len(report['duplicates'])}")
    print(f"Label conflicts: {len(report['label_conflicts'])}")
    print(f"Ignored files: {len(report['ignored_files'])}")

    print()

    print(
        f'{"Split":<12}'
        f'{"No defect":>12}'
        f'{"Defect":>12}'
        f'{"Total":>12}'
    )

    print("-" * 48)

    for split in SPLIT_RATIOS:

        normal = counts[split, 0]
        defect = counts[split, 1]

        print(
            f"{split:<12}"
            f"{normal:>12}"
            f"{defect:>12}"
            f"{normal + defect:>12}"
        )

    print("\nCSV saved to:", SPLIT_FILE)
    print("Report saved to:", REPORT_FILE)

    print("\nDATA PREPARATION COMPLETED SUCCESSFULLY")




def validate_dataset():
    df = pd.read_csv(ROOT / "data" / "split.csv")

    print("=" * 60)
    print("FINAL DATASET VALIDATION")
    print("=" * 60)

    # Test 1: Total number of images
    assert len(df) > 0, "Empty dataset"
    if len(df) != 12568:
        print(f"Note: retained {len(df)} images; original expected count is 12568.")
    print("[PASS] Total image count:", len(df))

    # Test 2: Missing values
    assert not df.isnull().any().any(), "Missing values"
    print("[PASS] No missing values")

    # Test 3: Duplicate paths
    assert df["image_path"].is_unique, "Duplicate paths"
    print("[PASS] No duplicate image paths")

    # Test 4: Validate labels
    assert set(df["label"]) == {0, 1}, "Invalid labels"
    print("[PASS] Class labels are correct")

    # Test 5: Validate split names
    assert set(df["split"]) == {
        "train", "val", "test"
    }, "Invalid split names"
    print("[PASS] Split names are correct")

    # Test 6: Check data overlap
    train = set(
        df[df["split"] == "train"]["image_path"]
    )

    val = set(
        df[df["split"] == "val"]["image_path"]
    )

    test = set(
        df[df["split"] == "test"]["image_path"]
    )

    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)

    print("[PASS] No overlap between dataset splits")

    # Test 7: Verify image files exist
    missing = [
        path for path in df["image_path"]
        if not (ROOT / path).is_file()
    ]

    assert not missing, "Missing image files"
    print("[PASS] All image files exist")

    # Test 8: Check labels against folders
    for row in df.itertuples(index=False):

        folder = Path(row.image_path).relative_to("data/raw").parts[0]

        expected = {
            "defect": 1,
            "no_defect": 0
        }[folder]

        assert row.label == expected

    print("[PASS] Labels match class folders")

    if (ROOT / "severstal" / "train.csv").is_file():
        # Test 9: Check original annotations
        annotations = pd.read_csv(
            ROOT / "severstal" / "train.csv"
        )

        defective = set(
            annotations.loc[
                annotations["EncodedPixels"]
                .fillna("").str.strip().ne(""),
                "ImageId"
            ]
        )

        for row in df.itertuples(index=False):

            filename = Path(row.image_path).name
            expected = int(filename in defective)

            assert row.label == expected

        print("[PASS] Labels match original annotations")

    # Test 10: Validate split ratios
    expected_ratios = {
        "train": 0.70,
        "val": 0.15,
        "test": 0.15
    }

    for split, ratio in expected_ratios.items():

        actual = (df["split"] == split).mean()

        assert abs(actual - ratio) < max(0.001, 2 / len(df))

    print("[PASS] Dataset split ratios are correct")

    # Final statistics
    print("\nCLASS DISTRIBUTION:")

    print(pd.crosstab(
        df["split"],
        df["label"],
        margins=True
    ))

    print("\nSPLIT PERCENTAGES:")

    print(
        df["split"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

    print("\n" + "=" * 60)
    print("ALL VALIDATION TESTS PASSED")
    print("=" * 60)



import torch
from torch.utils.data import DataLoader
from torchvision import transforms



def compute_stats():
    tf = transforms.Compose([transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor()])
    ds = MetalDataset("train", tf, SPLIT_FILE)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)

    n_pixels = 0
    channel_sum = torch.zeros(3)
    channel_sq_sum = torch.zeros(3)
    for images, _ in loader:
        n_pixels += images.size(0) * images.size(2) * images.size(3)
        channel_sum += images.sum(dim=(0, 2, 3))
        channel_sq_sum += (images ** 2).sum(dim=(0, 2, 3))

    mean = channel_sum / n_pixels
    std = (channel_sq_sum / n_pixels - mean ** 2).clamp_min(0).sqrt()
    print(f"Train images : {len(ds)}")
    print(f"MEAN = {[round(v, 4) for v in mean.tolist()]}")
    print(f"STD  = {[round(v, 4) for v in std.tolist()]}")



    return mean.tolist(), std.tolist()



import torch
from PIL import Image
from torchvision.utils import save_image


N_IMAGES = 6
N_AUGMENTED = 4


def visualize_augmentations():
    torch.manual_seed(SEED)
    ds = MetalDataset("train", None, SPLIT_FILE)
    eval_tf, train_tf = get_eval_transform(), get_train_transform()

    defect_idx = ds.df.index[ds.df["label"] == 1][: N_IMAGES - N_IMAGES // 2].tolist()
    normal_idx = ds.df.index[ds.df["label"] == 0][: N_IMAGES // 2].tolist()

    tiles = []
    for idx in defect_idx + normal_idx:
        image = Image.open(ds.image_path(idx)).convert("RGB")
        tiles.append(denormalize(eval_tf(image)))
        tiles.extend(denormalize(train_tf(image)) for _ in range(N_AUGMENTED))
        print(f"row: {ds.image_path(idx).name} ({CLASS_NAMES[int(ds.df.iloc[idx]['label'])]})")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUT_DIR / "augmentation_samples.png"
    save_image(torch.stack(tiles), out, nrow=1 + N_AUGMENTED, padding=4, pad_value=1.0)
    print("Saved:", out)





import torch
from torch.utils.data import RandomSampler, SequentialSampler



def test_split_sizes_match_csv():
    train_ds, val_ds, test_ds = get_datasets()
    if any(d.n_missing for d in (train_ds, val_ds, test_ds)):
        print("   (skipped ratio check: only a sample of the images is on disk)")
        return
    total = len(train_ds) + len(val_ds) + len(test_ds)
    assert abs(len(train_ds) / total - 0.70) < 0.01
    assert abs(len(val_ds) / total - 0.15) < 0.01
    assert abs(len(test_ds) / total - 0.15) < 0.01


def test_no_path_overlap_between_splits():
    train_ds, val_ds, test_ds = get_datasets()
    t, v, s = (set(d.df["image_path"]) for d in (train_ds, val_ds, test_ds))
    assert t.isdisjoint(v) and t.isdisjoint(s) and v.isdisjoint(s)


def test_labels_are_binary():
    for ds in get_datasets():
        assert set(ds.labels()) <= {0, 1}


def test_batch_shape_and_dtype():
    train_loader, _, _ = get_loaders(batch_size=BATCH_SIZE, num_workers=0)
    images, labels = next(iter(train_loader))
    assert images.shape[1:] == (3, IMG_SIZE, IMG_SIZE)
    assert images.dtype == torch.float32
    assert labels.dtype == torch.int64


def test_samplers_shuffle_only_train():
    train_loader, val_loader, test_loader = get_loaders(num_workers=0)
    assert isinstance(train_loader.sampler, RandomSampler)
    assert isinstance(val_loader.sampler, SequentialSampler)
    assert isinstance(test_loader.sampler, SequentialSampler)


def test_eval_is_deterministic():
    _, val_ds, _ = get_datasets()
    a, _ = val_ds[0]
    b, _ = val_ds[0]
    assert torch.equal(a, b), "val/test must NOT be augmented"


def test_train_is_augmented():
    train_ds, _, _ = get_datasets()
    assert any(not torch.equal(train_ds[i][0], train_ds[i][0])
               for i in range(min(10, len(train_ds))) for _ in range(5)), \
        "train samples never changed -> augmentation is not working"





# 8. Run the complete pipeline (or reuse a previously successful split).
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Metal defect data pipeline")
    parser.add_argument("--reuse-split", action="store_true")
    parser.add_argument("--raw-only", action="store_true", help="Use existing data/raw class folders")
    parser.add_argument("--dataset-normalization", action="store_true")
    args = parser.parse_args()
    global MEAN, STD
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if not args.reuse_split:
        if not args.raw_only:
            import_dataset()
        prepare_dataset()
    else:
        if not REPORT_FILE.is_file() or json.loads(REPORT_FILE.read_text()).get("status") != "success":
            raise RuntimeError("No successful preparation report. Run without --reuse-split first.")
    validate_dataset()
    mean, std = compute_stats()
    if args.dataset_normalization:
        MEAN, STD = mean, [max(v, 1e-8) for v in std]
    for name, test in sorted(globals().items()):
        if name.startswith("test_") and callable(test):
            test()
            print("[PASS]", name)
    visualize_augmentations()
    for name, loader in zip(VALID_SPLITS, get_loaders()):
        print(name, len(loader.dataset), loader.dataset.class_counts())
    images, labels = next(iter(get_loaders()[0]))
    print("Batch shapes:", images.shape, labels.shape)

if __name__ == "__main__":
    main()


