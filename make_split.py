"""يبني data/split.csv من مجلد train_images + train.csv (70/15/15، seed=42)."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
CSV = ROOT / "train.csv"
IMG_DIR = ROOT / "train_images"
OUT = ROOT / "data" / "split.csv"

SEED = 42
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def main():
    df = pd.read_csv(CSV)
    defect_ids = set(df.loc[df["EncodedPixels"].notna(), "ImageId"])

    files = sorted(p.name for p in IMG_DIR.iterdir() if p.suffix.lower() in EXTS)
    print(f"Images in train_images: {len(files)}")
    print(f"Images with defects in train.csv: {len(defect_ids)}")

    labels = pd.DataFrame({
        "image_path": [f"train_images/{name}" for name in files],
        "label": [1 if name in defect_ids else 0 for name in files],
    })
    print(labels["label"].value_counts().to_string())

    train_df, temp_df = train_test_split(
        labels, test_size=0.30, stratify=labels["label"], random_state=SEED
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["label"], random_state=SEED
    )

    train_df = train_df.assign(split="train")
    val_df = val_df.assign(split="val")
    test_df = test_df.assign(split="test")

    out = pd.concat([train_df, val_df, test_df], ignore_index=True)
    out = out[["image_path", "label", "split"]].sample(frac=1, random_state=SEED)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)

    print(f"\nSaved: {OUT}")
    print(out["split"].value_counts().to_string())
    print(out.groupby(["split", "label"]).size().to_string())


if __name__ == "__main__":
    main()
