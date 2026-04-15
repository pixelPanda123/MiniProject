import torch
import torch.nn as nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

# =====================
# SE BLOCK
# =====================
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = x.mean((2, 3))
        y = self.fc(y).view(b, c, 1, 1)
        return x * y

# =====================
# MULTI-SCALE BLOCK
# =====================
class MultiScaleBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 1)
        self.conv3 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.conv5 = nn.Conv2d(in_channels, out_channels, 5, padding=2)

    def forward(self, x):
        return torch.cat([
            self.conv1(x),
            self.conv3(x),
            self.conv5(x)
        ], dim=1)

# =====================
# MODEL
# =====================
class LiteRaiNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        backbone = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
        self.features = backbone.features

        self.multi = MultiScaleBlock(576, 64)   # 192 channels
        self.se = SEBlock(192)

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.fc = nn.Sequential(
            nn.Linear(192, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        residual = x

        x = self.multi(x)
        x = self.se(x)

        residual = nn.functional.interpolate(residual, size=x.shape[2:])
        residual = residual.repeat(1, 3, 1, 1)[:, :192, :, :]

        x = x + residual

        x = self.pool(x).view(x.size(0), -1)
        return self.fc(x)