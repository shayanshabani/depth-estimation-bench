"""DenseNet-169 with a small DenseDepth decoder."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import DenseNet169_Weights, densenet169

from .attention import SkipAttention
from .data import MAX_DEPTH_M


class UpBlock(nn.Module):
    def __init__(self, channels_in, skip_channels, channels_out):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(channels_in + skip_channels, channels_out, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels_out, channels_out, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat((x, skip), dim=1))


class DenseDepth(nn.Module):
    def __init__(self, pretrained=True, *, attention_gates=False):
        super().__init__()
        weights = DenseNet169_Weights.IMAGENET1K_V1
        self.encoder = densenet169(weights=weights if pretrained else None).features
        # Use the ImageNet color normalization while keeping the full NYU frame.
        normalize = weights.transforms()
        mean = torch.tensor(normalize.mean).view(1, 3, 1, 1)
        std = torch.tensor(normalize.std).view(1, 3, 1, 1)
        self.register_buffer("mean", mean, persistent=False)
        self.register_buffer("std", std, persistent=False)

        # A narrower decoder keeps the high-resolution layers small.
        self.bridge = nn.Conv2d(1664, 256, 1)
        self.up16 = UpBlock(256, 256, 128)
        self.up8 = UpBlock(128, 128, 64)
        self.up4 = UpBlock(64, 64, 32)
        self.up2 = UpBlock(32, 64, 16)
        self.output = nn.Conv2d(16, 1, 3, padding=1)
        self.attention = SkipAttention(((256, 256), (128, 128), (64, 64), (64, 32)), attention_gates)

    def forward(self, rgb):
        rgb = (rgb - self.mean) / self.std
        e = self.encoder
        half = e.relu0(e.norm0(e.conv0(rgb)))
        quarter = e.pool0(half)
        eighth = e.transition1(e.denseblock1(quarter))
        sixteenth = e.transition2(e.denseblock2(eighth))
        final = e.norm5(e.denseblock4(e.transition3(e.denseblock3(sixteenth))))

        decoded = self.bridge(F.relu(final))
        decoded = self.up16(decoded, self.attention(0, sixteenth, decoded))
        decoded = self.up8(decoded, self.attention(1, eighth, decoded))
        decoded = self.up4(decoded, self.attention(2, quarter, decoded))
        decoded = self.up2(decoded, self.attention(3, half, decoded))
        return 0.001 + (MAX_DEPTH_M - 0.001) * self.output(decoded).float().sigmoid()
