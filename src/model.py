"""Small convolutional detector for standardized, native-duration log-mels."""

from torch import Tensor, nn


class AudioDeepfakeCNN(nn.Module):
    """Map (B, 1, 64, T) float32 features to (B,) unbounded logits.

    T must be at least eight frames for three pooling operations. Different
    durations can be passed separately; no temporal padding or masking is added.
    Initialization uses PyTorch defaults and the caller's random seed.
    """

    def __init__(self) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        for inputs, outputs in ((1, 48), (48, 96), (96, 192)):
            layers.extend([
                nn.Conv2d(inputs, outputs, kernel_size=3, stride=1, padding=1, bias=True),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2),
            ])
        self.blocks = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(192, 1, bias=True)

    def forward(self, features: Tensor) -> Tensor:
        if (features.ndim != 4 or features.shape[0] < 1
                or features.shape[1] != 1 or features.shape[2] != 64
                or features.shape[3] < 8):
            raise ValueError("Expected features shaped (B, 1, 64, T), B >= 1 and T >= 8.")
        pooled = self.pool(self.blocks(features)).flatten(1)
        return self.classifier(pooled).squeeze(1)
