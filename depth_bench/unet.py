"""A small U-Net for single-image depth estimation."""

from torch import cat, nn
from torch.nn.functional import interpolate

from .attention import SkipAttention
from .data import MAX_DEPTH_M


def conv_block(in_channels, out_channels, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class SmallUNet(nn.Module):
    def __init__(self, *, attention_gates=False):
        super().__init__()
        # Start at half resolution to keep the activations small.
        self.enc1 = conv_block(3, 16, stride=2)
        self.enc2 = conv_block(16, 32)
        self.enc3 = conv_block(32, 64)
        self.center = conv_block(64, 128)
        self.pool = nn.MaxPool2d(2)
        self.dec3 = conv_block(128 + 64, 64)
        self.dec2 = conv_block(64 + 32, 32)
        self.dec1 = conv_block(32 + 16, 16)
        self.output = nn.Conv2d(16, 1, 1)
        self.attention = SkipAttention(((64, 128), (32, 64), (16, 32)), attention_gates)

    def forward(self, rgb):
        enc1 = self.enc1(rgb)
        enc2 = self.enc2(self.pool(enc1))
        enc3 = self.enc3(self.pool(enc2))
        center = self.center(self.pool(enc3))

        dec3 = self.dec3(self.join(center, self.attention(0, enc3, center)))
        dec2 = self.dec2(self.join(dec3, self.attention(1, enc2, dec3)))
        dec1 = self.dec1(self.join(dec2, self.attention(2, enc1, dec2)))
        # Keep predictions positive for the relative and log depth metrics.
        return 0.001 + (MAX_DEPTH_M - 0.001) * self.output(dec1).float().sigmoid()

    @staticmethod
    def join(features, skip):
        upsampled = interpolate(features, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return cat((upsampled, skip), dim=1)
