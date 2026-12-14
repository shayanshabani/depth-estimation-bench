"""FastDepth adapted to a MobileNetV2 encoder and half-resolution depth."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from .attention import SkipAttention
from .data import MAX_DEPTH_M


class UpsampleBlock(nn.Module):
    def __init__(self, channels_in, channels_out):
        super().__init__()
        self.project = nn.Sequential(
            nn.Conv2d(channels_in, channels_in, 5, padding=2, groups=channels_in, bias=False),
            nn.BatchNorm2d(channels_in),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels_in, channels_out, 1, bias=False),
            nn.BatchNorm2d(channels_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = self.project(x)
        return F.interpolate(x, size=skip.shape[-2:], mode="nearest") + skip


class FastDepth(nn.Module):
    def __init__(self, pretrained=True, *, attention_gates=False):
        super().__init__()
        weights = MobileNet_V2_Weights.IMAGENET1K_V2
        backbone = mobilenet_v2(weights=weights if pretrained else None)
        # End at the last inverted residual block, before the classifier expansion.
        self.encoder = backbone.features[:-1]
        normalize = weights.transforms()
        mean = torch.tensor(normalize.mean).view(1, 3, 1, 1)
        std = torch.tensor(normalize.std).view(1, 3, 1, 1)
        self.register_buffer("mean", mean, persistent=False)
        self.register_buffer("std", std, persistent=False)

        self.up16 = UpsampleBlock(320, 96)
        self.up8 = UpsampleBlock(96, 32)
        self.up4 = UpsampleBlock(32, 24)
        self.up2 = UpsampleBlock(24, 16)
        self.output = nn.Conv2d(16, 1, 1)
        self.attention = SkipAttention(((96, 320), (32, 96), (24, 32), (16, 24)), attention_gates)

    def forward(self, rgb):
        features = (rgb - self.mean) / self.std
        skips = []
        # These blocks end the 1/2, 1/4, 1/8, and 1/16 resolution stages.
        for index, layer in enumerate(self.encoder):
            features = layer(features)
            if index in (1, 3, 6, 13):
                skips.append(features)
        half, quarter, eighth, sixteenth = skips

        depth = self.up16(features, self.attention(0, sixteenth, features))
        depth = self.up8(depth, self.attention(1, eighth, depth))
        depth = self.up4(depth, self.attention(2, quarter, depth))
        depth = self.up2(depth, self.attention(3, half, depth))
        return 0.001 + (MAX_DEPTH_M - 0.001) * self.output(depth).float().sigmoid()
