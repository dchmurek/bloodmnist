"""Modele trenowane OD ZERA (bez pretrained wag, nic nie jest pobierane z internetu)."""
import torch.nn as nn
from torchvision.models import resnet18


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.MaxPool2d(2))


class SmallCNN(nn.Module):
    """Wlasna architektura (baseline): 5 blokow conv + GAP + dropout + FC."""
    def __init__(self, n=8):
        super().__init__()
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256), block(256, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, n))

    def forward(self, x):
        return self.head(self.features(x))


def build(name="resnet18", n=8):
    if name == "smallcnn":
        return SmallCNN(n)
    return resnet18(weights=None, num_classes=n)  # weights=None => from scratch
