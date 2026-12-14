"""GLPDepth with a MiT-B2 encoder and half-resolution depth output."""

import torch
from segmentation_models_pytorch.encoders import get_encoder
from torch import nn
from torch.nn import functional as F

from .attention import SkipAttention
from .data import MAX_DEPTH_M


class SelectiveFeatureFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.weights = nn.Sequential(
            nn.Conv2d(2 * channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 2, 2, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, local, global_features):
        global_features = F.interpolate(
            global_features, size=local.shape[-2:], mode="bilinear", align_corners=False
        )
        local_weight, global_weight = self.weights(
            torch.cat((local, global_features), dim=1)
        ).split(1, dim=1)
        return local_weight * local + global_weight * global_features


class GLPDepth(nn.Module):
    def __init__(self, pretrained=True, *, attention_gates=False):
        super().__init__()
        self.encoder = get_encoder("mit_b2", weights="imagenet" if pretrained else None)
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False
        )

        channels = 64
        self.project32 = nn.Conv2d(512, channels, 1)
        self.project16 = nn.Conv2d(320, channels, 1)
        self.project8 = nn.Conv2d(128, channels, 1)
        self.fuse16 = SelectiveFeatureFusion(channels)
        self.fuse8 = SelectiveFeatureFusion(channels)
        self.fuse4 = SelectiveFeatureFusion(channels)
        self.head = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, 1, 3, padding=1),
        )
        self.attention = SkipAttention(((channels, channels),) * 3, attention_gates)

    def forward(self, rgb):
        normalized = (rgb - self.mean) / self.std
        # The encoder also returns the input and an empty stride-2 feature.
        _, _, quarter, eighth, sixteenth, lowest = self.encoder(normalized)
        decoded = self.project32(lowest)
        decoded = self.fuse16(self.attention(0, self.project16(sixteenth), decoded), decoded)
        decoded = self.fuse8(self.attention(1, self.project8(eighth), decoded), decoded)
        decoded = self.fuse4(self.attention(2, quarter, decoded), decoded)

        # Upsample only the depth logits to keep the last layers small.
        logits = self.head(decoded).float()
        height, width = rgb.shape[-2:]
        logits = F.interpolate(logits, size=(height // 2, width // 2), mode="bilinear", align_corners=False)
        return 0.001 + (MAX_DEPTH_M - 0.001) * logits.sigmoid()
