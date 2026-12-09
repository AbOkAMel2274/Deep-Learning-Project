"""Streamlit interface for the metal surface defect classifier (team model)."""
from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st
import torch
from PIL import Image, ImageDraw, ImageFilter

import data_loader
from data_loader import CLASS_NAMES
from predict import DEFAULT_WEIGHTS, ROOT, GradCAM, load_model, predict_image

st.set_page_config(page_title="Metal Defect Classifier", page_icon="🔍", layout="centered")


def build_transform():
    for name in dir(data_loader):
        if "transform" not in name.lower():
            continue
        factory = getattr(data_loader, name)
        if not callable(factory):
            continue
        try:
            built = factory()
        except Exception:
            continue
        if built is not None:
            return built

    from torchvision import transforms

    size = getattr(data_loader, "IMG_SIZE", 128)
    return transforms.Compose([
        transforms.Resize(size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


@st.cache_resource
def get_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = DEFAULT_WEIGHTS
    if not Path(weights).is_file():
        alt = Path(ROOT) / "metal_cnn.pt"
        if alt.is_file():
            weights = alt
        else:
            raise FileNotFoundError(f"Weights not found: {weights}")
    model = load_model(weights, device)
    return model, GradCAM(model), build_transform(), device


def make_test_image():
    """Draw a synthetic steel plate with a clear crack and a hole."""
    size = 256
    image = Image.new("RGB", (size, size), (170, 170, 172))
    draw = ImageDraw.Draw(image)
    for y in range(size):
        shade = 165 + (y % 7)
        draw.line([(0, y), (size, y)], fill=(shade, shade + 1, shade + 2))
    draw.line([(24, 48), (80, 76), (120, 68), (156, 96)], fill=(16, 16, 18), width=6)
    draw.ellipse([150, 160, 210, 210], fill=(10, 10, 12))
    draw.line([(36, 216), (168, 188)], fill=(205, 205, 207), width=2)
    return image.filter(ImageFilter.GaussianBlur(0.6))


def show_result(image, filename):
    with st.spinner("Running the model..."):
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                img_path = tmp_dir / filename
                image.save(img_path)
                result = predict_image(model, gradcam, img_path, transform, device, tmp_dir, with_gradcam=True)

                st.success(f"Prediction: {result['predicted']} ({result['confidence'] * 100:.2f}%)")

                st.subheader("Class probabilities")
                probs = sorted(result["probabilities"].items(), key=lambda kv: kv[1], reverse=True)
                st.bar_chart({name: value for name, value in probs})

                if result.get("gradcam"):
                    st.subheader("Grad-CAM")
                    st.image(result["gradcam"], caption="Where the model looked")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")


st.title("Metal Surface Defect Classifier")
st.caption("Upload a metal surface image and the model will predict its class, with Grad-CAM.")

try:
    model, gradcam, transform, device = get_model()
except Exception as exc:
    st.error(f"Could not load the model: {exc}")
    st.stop()

uploaded = st.file_uploader("Choose a metal surface image", type=["png", "jpg", "jpeg", "bmp"])

if uploaded is not None:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded image")
    if st.button("Analyze", type="primary"):
        show_result(image, uploaded.name)
else:
    if st.button("Try a sample image"):
        sample = make_test_image()
        st.image(sample, caption="Sample metal plate with a crack and a hole")
        show_result(sample, "sample_metal.jpg")