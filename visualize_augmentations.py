
import torch
from PIL import Image
from torchvision.utils import save_image

from data_loader import (CLASS_NAMES, OUTPUT_DIR, SEED, SPLIT_FILE, MetalDataset,
                         denormalize, get_eval_transform, get_train_transform)

N_IMAGES = 6
N_AUGMENTED = 4


def main():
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


if __name__ == "__main__":
    main()
