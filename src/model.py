"""Models.

`SmallCNN`: a 4-block CNN (~0.4M parameters), fast enough for a CPU.
`resnet18`: torchvision ResNet-18 trained from scratch, adapted to 1-channel
input. It is the backbone used in the MedMNIST v2 benchmark paper, so our
test numbers can be compared with theirs.
"""

import torch.nn as nn
from torchvision.models import resnet18


def conv_block(c_in, c_out):
    # conv -> batchnorm -> ReLU, twice, then halve the resolution
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    def __init__(self, num_classes=2, width=32, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, width),
            conv_block(width, width * 2),
            conv_block(width * 2, width * 4),
            conv_block(width * 4, width * 4),
        )
        # Global average pooling makes the head independent of input size
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(width * 4, num_classes))

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


def build_model(name: str, num_classes: int = 2) -> nn.Module:
    if name == "smallcnn":
        return SmallCNN(num_classes)
    if name == "resnet18":
        m = resnet18(weights=None, num_classes=num_classes)
        # X-rays have one channel, not three
        m.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        return m
    raise ValueError(f"unknown model {name}")
