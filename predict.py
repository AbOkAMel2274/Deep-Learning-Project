"""
Member 6 - Inference + Grad-CAM for the Severstal steel-defect classifier.

Usage:
    python predict.py --image path/to/image.jpg
    python predict.py --image a.jpg b.jpg --weights outputs/metal_cnn.pt

What it does:
  1. Loads the trained MetalCNN from outputs/metal_cnn.pt (best validation weights).
  2. Applies the SAME eval transform used in validation (no augmentation).
  3. Runs Softmax and prints the predicted class with its confidence.
  4. Builds a Grad-CAM heat map on the last conv block and saves an overlay PNG
     in outputs/ (original on the left, heat map on the right).

This script does NOT need split.csv - it only needs one image file.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from data_loader import CLASS_NAMES, IMG_SIZE, denormalize, get_eval_transform
from model import MetalCNN

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
DEFAULT_WEIGHTS = OUTPUT_DIR / "metal_cnn.pt"


# --------------------------------------------------------------------------
# 1) Load the trained weights
# --------------------------------------------------------------------------
def load_model(weights_path: Path, device: torch.device) -> MetalCNN:
    """Rebuild MetalCNN and load the state_dict saved by Member 4 (train.py)."""
    if not weights_path.is_file():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    model = MetalCNN(num_classes=len(CLASS_NAMES)).to(device)

    # weights_only=True keeps torch.load safe (no arbitrary pickle execution).
    checkpoint = torch.load(weights_path, map_location=device, weights_only=True)

    state = checkpoint
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if isinstance(checkpoint.get(key), dict):
                state = checkpoint[key]
                break

    # Tolerate weights saved from DataParallel (they carry a "module." prefix).
    state = {k.replace("module.", "", 1): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()
    return model


# --------------------------------------------------------------------------
# 2) Grad-CAM
# --------------------------------------------------------------------------
class GradCAM:
    """Grad-CAM on the feature map produced by the last ConvBlock.

    model.features ends with ConvBlock(64, 128), so its output has shape
    (N, 128, H/8, W/8) - exactly the spatial map we want to explain.
    """

    def __init__(self, model: MetalCNN):
        self.model = model
        self.activations = None
        self.gradients = None
        # Hook on the whole 'features' stack: it works no matter how the
        # ConvBlocks are nested, unlike scanning for the last nn.Conv2d.
        model.features.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inputs, output):
        output.register_hook(self._save_gradient)
        self.activations = output

    def _save_gradient(self, grad):
        self.gradients = grad

    def __call__(self, image_tensor: torch.Tensor, class_idx: int | None = None):
        """Return (cam [H, W] in 0..1, logits)."""
        self.model.zero_grad(set_to_none=True)
        logits = self.model(image_tensor)

        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        # Backprop only the score of the class we are explaining.
        logits[0, class_idx].backward()

        activations = self.activations.detach()[0]          # (C, h, w)
        gradients = self.gradients.detach()[0]              # (C, h, w)

        # Global-average-pool the gradients -> one weight per channel.
        weights = gradients.mean(dim=(1, 2), keepdim=True)  # (C, 1, 1)
        cam = torch.relu((weights * activations).sum(dim=0))  # (h, w)

        # Normalize to 0..1 and stretch back to the input resolution.
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        cam = F.interpolate(cam[None, None], size=(IMG_SIZE, IMG_SIZE),
                            mode="bilinear", align_corners=False)[0, 0]
        return cam.cpu().numpy(), logits.detach()


# --------------------------------------------------------------------------
# 3) Heat map + overlay (no matplotlib needed)
# --------------------------------------------------------------------------
def jet_colormap(cam: np.ndarray) -> np.ndarray:
    """Blue -> green -> red colour map for a [0, 1] array."""
    cam = np.clip(cam, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * cam - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * cam - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * cam - 1.0), 0.0, 1.0)
    return np.stack([r, g, b], axis=-1)


def save_overlay(image_tensor: torch.Tensor, cam: np.ndarray, out_path: Path,
                 alpha: float = 0.45) -> Path:
    """Save original | overlay side by side."""
    base = denormalize(image_tensor.detach()[0]).cpu().numpy()   # (3, H, W)
    base = np.transpose(base, (1, 2, 0))                          # (H, W, 3)
    heat = jet_colormap(cam)
    overlay = np.clip((1.0 - alpha) * base + alpha * heat, 0.0, 1.0)
    side_by_side = np.concatenate([base, overlay], axis=1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((side_by_side * 255).astype(np.uint8)).save(out_path)
    return out_path


# --------------------------------------------------------------------------
# 4) One image -> prediction + explanation
# --------------------------------------------------------------------------
def predict_image(model, gradcam, image_path: Path, transform, device,
                  save_dir: Path, with_gradcam: bool = True) -> dict:
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)     # (1, 3, 128, 128)

    with torch.enable_grad():
        cam, logits = gradcam(tensor)

    probs = F.softmax(logits, dim=1)[0].cpu().numpy()
    idx = int(probs.argmax())

    print(f"\n{image_path.name}")
    print(f"  predicted : {CLASS_NAMES[idx]}  ({probs[idx] * 100:.2f}%)")
    for i, name in enumerate(CLASS_NAMES):
        print(f"  {name:<10}: {probs[i] * 100:6.2f}%")

    out_path = None
    if with_gradcam:
        out_path = save_dir / f"gradcam_{image_path.stem}.png"
        save_overlay(tensor, cam, out_path)
        print(f"  Grad-CAM  : {out_path}")

    return {"image": str(image_path), "predicted": CLASS_NAMES[idx],
            "confidence": float(probs[idx]),
            "probabilities": {n: float(p) for n, p in zip(CLASS_NAMES, probs)},
            "gradcam": str(out_path) if out_path else None}


# --------------------------------------------------------------------------
# 5) CLI
# --------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="Predict steel defects and show Grad-CAM.")
    parser.add_argument("--image", nargs="+", required=True,
                        help="One or more image files.")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS,
                        help="Path to metal_cnn.pt (default: outputs/metal_cnn.pt)")
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_DIR,
                        help="Where to save the Grad-CAM overlays.")
    parser.add_argument("--no-gradcam", action="store_true",
                        help="Only print probabilities, skip the heat map.")
    parser.add_argument("--device", default=None,
                        help="'cpu' or 'cuda' (default: auto).")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = load_model(args.weights, device)
    gradcam = GradCAM(model)
    transform = get_eval_transform()

    print(f"device : {device}")
    print(f"weights: {args.weights}")

    for image_path in args.image:
        path = Path(image_path)
        if not path.is_file():
            print(f"\n[skip] not found: {path}")
            continue
        predict_image(model, gradcam, path, transform, device,
                      args.out_dir, with_gradcam=not args.no_gradcam)


if __name__ == "__main__":
    main()
