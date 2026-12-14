"""Optional additive attention gates for decoder skip connections."""

import torch
from torch import nn
from torch.nn import functional as F


class AttentionGate(nn.Module):
    def __init__(self, skip_channels, decoder_channels):
        super().__init__()
        hidden = max(8, min(skip_channels, decoder_channels) // 4)
        self.skip_projection = nn.Conv2d(skip_channels, hidden, 1, bias=False)
        self.decoder_projection = nn.Conv2d(decoder_channels, hidden, 1, bias=False)
        self.mask = nn.Conv2d(hidden, 1, 1)

    def forward(self, skip, decoder):
        # Compute the mask at the coarser decoder scale to limit memory use.
        coarse_skip = F.adaptive_avg_pool2d(skip, decoder.shape[-2:])
        joint = F.relu(self.skip_projection(coarse_skip) + self.decoder_projection(decoder))
        mask = self.mask(joint).sigmoid()
        mask = F.interpolate(mask, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return skip * mask


class SkipAttention(nn.Module):
    def __init__(self, channels, enabled):
        super().__init__()
        self.gates = nn.ModuleList()
        if enabled:
            # Gate initialization should not change the seeded training data order.
            with torch.random.fork_rng(devices=[]):
                self.gates.extend(AttentionGate(skip, decoder) for skip, decoder in channels)

    def forward(self, index, skip, decoder):
        if not self.gates:
            return skip
        return self.gates[index](skip, decoder)
