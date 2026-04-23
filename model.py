import torch
import torch.nn as nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

# ============================================================
# Squeeze-and-Excitation (Channel Attention)
# ============================================================
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=8):
        super(SEBlock, self).__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


# ============================================================
# Inception-style Multi-Scale Feature Extraction
# ============================================================
class MultiScaleBlock(nn.Module):
    """
    Extracts multi-scale features using 1x1, 3x3, and 5x5 convolutions.
    """
    def __init__(self, in_channels, out_channels):
        super(MultiScaleBlock, self).__init__()

        self.branch1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.branch5 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.out_channels = out_channels * 3

    def forward(self, x):
        x1 = self.branch1(x)
        x3 = self.branch3(x)
        x5 = self.branch5(x)
        return torch.cat([x1, x3, x5], dim=1)


# ============================================================
# Attention Residual Block (CNN Adaptation)
# ============================================================
class AttentionResidual(nn.Module):
    """
    Implements depth-wise attention over multiple feature maps.
    Inspired by the Attention Residuals (AttnRes) concept.
    """
    def __init__(self, channels, num_sources=2):
        super(AttentionResidual, self).__init__()
        self.query = nn.Parameter(torch.randn(channels))
        self.norm = nn.LayerNorm(channels)
        self.num_sources = num_sources

    def forward(self, feature_list):
        """
        Args:
            feature_list: list of tensors with shape [B, C, H, W]
        Returns:
            Aggregated tensor of shape [B, C, H, W]
        """
        B, C, H, W = feature_list[0].shape

        # Global descriptors for each source
        pooled = [f.mean(dim=(2, 3)) for f in feature_list]  # [B, C]
        V = torch.stack(pooled, dim=1)  # [B, L, C]

        # Normalize keys
        K = self.norm(V)

        # Compute attention weights
        q = self.query.view(1, 1, C)  # [1, 1, C]
        attn_scores = (q * K).sum(dim=-1)  # [B, L]
        attn_weights = torch.softmax(attn_scores, dim=1)

        # Weighted aggregation
        aggregated = torch.sum(attn_weights.unsqueeze(-1) * V, dim=1)  # [B, C]

        # Expand back to spatial dimensions
        aggregated = aggregated.view(B, C, 1, 1).expand(-1, -1, H, W)
        return aggregated


# ============================================================
# Lite Attn-RAI-Net Model
# ============================================================
class LiteAttnRAINet(nn.Module):
    def __init__(
        self,
        num_classes,
        backbone_weights=MobileNet_V3_Small_Weights.DEFAULT
    ):
        super(LiteAttnRAINet, self).__init__()

        # Backbone: MobileNetV3-Small
        backbone = mobilenet_v3_small(weights=backbone_weights)
        self.features = backbone.features  # Output channels: 576

        # Multi-scale inception module
        self.multi_scale = MultiScaleBlock(in_channels=576, out_channels=64)  # -> 192 channels

        # Channel attention
        self.se_block = SEBlock(channels=192)

        # Residual projection to match dimensions
        self.residual_proj = nn.Sequential(
            nn.Conv2d(576, 192, kernel_size=1, bias=False),
            nn.BatchNorm2d(192)
        )

        # Attention Residual aggregation
        self.attn_residual = AttentionResidual(channels=192, num_sources=2)

        # Global pooling and classifier
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Linear(192, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        # Backbone feature extraction
        backbone_features = self.features(x)  # [B, 576, H, W]

        # Multi-scale feature extraction
        multi_scale_features = self.multi_scale(backbone_features)

        # Channel attention
        attended_features = self.se_block(multi_scale_features)

        # Residual connection with projection
        residual = self.residual_proj(backbone_features)
        residual = nn.functional.interpolate(
            residual,
            size=attended_features.shape[2:],
            mode="bilinear",
            align_corners=False
        )

        # Standard residual fusion
        fused = attended_features + residual

        # Attention Residual aggregation
        attn_res = self.attn_residual([attended_features, residual])
        fused = fused + attn_res

        # Classification head
        x = self.pool(fused).view(fused.size(0), -1)
        output = self.classifier(x)

        return output


# ============================================================
# Utility Function
# ============================================================
def get_model(
    num_classes,
    backbone_weights=MobileNet_V3_Small_Weights.DEFAULT
):
    """
    Returns the LiteAttnRAINet model.
    """
    return LiteAttnRAINet(
        num_classes=num_classes,
        backbone_weights=backbone_weights
    )


# ============================================================
# Model Summary (for testing)
# ============================================================
if __name__ == "__main__":
    model = get_model(num_classes=10, backbone_weights=None)
    x = torch.randn(1, 3, 128, 128)
    y = model(x)
    print(model)
    print("Output shape:", y.shape)
