
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from data_loader import IMG_SIZE, SPLIT_FILE, MetalDataset


def main():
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
    std = (channel_sq_sum / n_pixels - mean ** 2).sqrt()
    print(f"Train images : {len(ds)}")
    print(f"MEAN = {[round(v, 4) for v in mean.tolist()]}")
    print(f"STD  = {[round(v, 4) for v in std.tolist()]}")


if __name__ == "__main__":
    main()
