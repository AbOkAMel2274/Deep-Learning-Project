import torch
from torch import nn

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
            raise ValueError(
                f"Expected input shaped (N, 3, H, W), received {tuple(x.shape)}"
            )
        if x.shape[1] != 3:
            raise ValueError(
                f"Expected 3 RGB channels, received {x.shape[1]} channels"
            )

        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    """Return the number of trainable parameters."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


if __name__ == "__main__":
    model = MetalCNN(num_classes=2, dropout=0.3)
    dummy_images = torch.randn(4, 3, 128, 128)
    logits = model(dummy_images)

    print(model)
    print(f"Input shape:  {tuple(dummy_images.shape)}")
    print(f"Output shape: {tuple(logits.shape)}")
    print(f"Trainable parameters: {count_parameters(model):,}")
    assert logits.shape == (4, 2), "Unexpected model output shape"
    print("Model shape test passed.")
