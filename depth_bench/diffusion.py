"""RGB-conditioned depth diffusion with DDIM sampling."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet50_Weights, resnet50

from .attention import SkipAttention
from .data import MAX_DEPTH_M
from .losses import masked_mean


DIFFUSION_STEPS = 1000


class DenoiseBlock(nn.Module):
    def __init__(self, channels_in, channels_out):
        super().__init__()
        self.conv_in = nn.Conv2d(channels_in, channels_out, 3, padding=1)
        self.norm_in = nn.GroupNorm(8, channels_out)
        self.time = nn.Linear(128, channels_out)
        self.conv_out = nn.Conv2d(channels_out, channels_out, 3, padding=1)
        self.norm_out = nn.GroupNorm(8, channels_out)
        self.skip = (
            nn.Identity() if channels_in == channels_out else nn.Conv2d(channels_in, channels_out, 1)
        )

    def forward(self, features, time):
        x = self.norm_in(self.conv_in(features))
        x = F.silu(x + self.time(time)[:, :, None, None])
        x = F.silu(self.norm_out(self.conv_out(x)))
        return x + self.skip(features)


def resize(features, size):
    return F.interpolate(features, size=size, mode="bilinear", align_corners=False)


class DiffusionDepth(nn.Module):
    def __init__(self, pretrained=True, *, attention_gates=False, predict_depth=False):
        super().__init__()
        weights = ResNet50_Weights.IMAGENET1K_V2
        backbone = resnet50(weights=weights if pretrained else None)
        self.encoder = nn.Sequential(
            nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool, backbone.layer1),
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
        )
        self.encoder.requires_grad_(False).eval()
        self.rgb_projections = nn.ModuleList([
            nn.Conv2d(256, 16, 1),
            nn.Conv2d(512, 32, 1),
            nn.Conv2d(2048, 64, 1),
        ])
        normalization = weights.transforms()
        self.register_buffer("mean", torch.tensor(normalization.mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(normalization.std).view(1, 3, 1, 1), persistent=False)

        frequencies = torch.exp(-math.log(10_000) * torch.arange(32).float() / 31)
        self.register_buffer("frequencies", frequencies, persistent=False)
        self.time_embedding = nn.Sequential(nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 128))
        betas = torch.linspace(1e-4, 0.02, DIFFUSION_STEPS)
        self.register_buffer("alpha_bar", (1 - betas).cumprod(dim=0))

        # Old checkpoints predict noise and have no target marker.
        self.predict_depth = predict_depth
        if predict_depth:
            self.register_buffer("depth_target", torch.tensor(True))

        self.enc1 = DenoiseBlock(1 + 16, 32)
        self.enc2 = DenoiseBlock(32 + 32, 64)
        self.middle = DenoiseBlock(64 + 64, 96)
        self.dec2 = DenoiseBlock(96 + 64, 64)
        self.dec1 = DenoiseBlock(64 + 32, 32)
        self.output = nn.Conv2d(32, 1, 3, padding=1)
        self.attention = SkipAttention(((64, 96), (32, 64)), attention_gates)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def condition(self, rgb, depth_size):
        with torch.no_grad():
            local = self.encoder[0]((rgb - self.mean) / self.std)
            middle = self.encoder[1](local)
            global_features = self.encoder[3](self.encoder[2](middle))

        height, width = depth_size
        sizes = (depth_size, (height // 2, width // 2), (height // 4, width // 4))
        return tuple(
            resize(project(features), size)
            for project, features, size in zip(self.rgb_projections, (local, middle, global_features), sizes)
        )

    def denoise(self, noisy_depth, timestep, condition):
        phase = timestep[:, None] * self.frequencies
        time = self.time_embedding(torch.cat((phase.sin(), phase.cos()), dim=1))
        local, middle, global_features = condition
        enc1 = self.enc1(torch.cat((noisy_depth.to(local.dtype), local), dim=1), time)
        enc2 = self.enc2(torch.cat((F.avg_pool2d(enc1, 2), middle), dim=1), time)
        bridge = self.middle(torch.cat((F.avg_pool2d(enc2, 2), global_features), dim=1), time)
        skip2 = self.attention(0, enc2, bridge)
        dec2 = self.dec2(torch.cat((resize(bridge, skip2.shape[-2:]), skip2), dim=1), time)
        skip1 = self.attention(1, enc1, dec2)
        dec1 = self.dec1(torch.cat((resize(dec2, skip1.shape[-2:]), skip1), dim=1), time)
        return self.output(dec1).float()

    @staticmethod
    def to_depth(normalized):
        return ((normalized + 1) * (MAX_DEPTH_M / 2)).clamp(0.001, MAX_DEPTH_M)

    @staticmethod
    def estimate_clean(noisy, noise, alpha):
        return ((noisy - (1 - alpha).sqrt() * noise) / alpha.sqrt()).clamp(-1, 1)

    def clean_prediction(self, noisy, prediction, alpha):
        if self.predict_depth:
            return prediction.clamp(-1, 1)
        return self.estimate_clean(noisy, prediction, alpha)

    def training_loss(self, rgb, depth, valid):
        depth = depth.float()
        # Fill missing inputs with the image's mean depth. Only valid pixels contribute to the loss.
        count = valid.sum(dim=(2, 3), keepdim=True)
        fill = (depth * valid).sum(dim=(2, 3), keepdim=True) / count.clamp_min(1)
        clean = torch.where(valid, depth, fill) * (2 / MAX_DEPTH_M) - 1
        steps = torch.randint(DIFFUSION_STEPS, (rgb.shape[0],), device=rgb.device)
        alpha = self.alpha_bar[steps].view(-1, 1, 1, 1)
        noise = torch.randn_like(clean)
        noisy = alpha.sqrt() * clean + (1 - alpha).sqrt() * noise

        prediction = self.denoise(noisy, steps, self.condition(rgb, depth.shape[-2:]))
        target = clean if self.predict_depth else noise
        loss = masked_mean((prediction - target).square(), valid)
        with torch.no_grad():
            estimate = self.to_depth(self.clean_prediction(noisy, prediction, alpha))
        return estimate, loss

    @torch.inference_mode()
    def forward(self, rgb, *, steps=10, generator=None):
        if not 1 <= steps <= DIFFUSION_STEPS:
            raise ValueError(f"DDIM needs between 1 and {DIFFUSION_STEPS} steps.")
        size = (rgb.shape[-2] // 2, rgb.shape[-1] // 2)
        condition = self.condition(rgb, size)
        noisy = torch.randn((rgb.shape[0], 1, *size), device=rgb.device, dtype=torch.float32, generator=generator)
        times = torch.linspace(DIFFUSION_STEPS - 1, 0, steps, device="cpu").round().long().tolist()

        for index, time in enumerate(times):
            timestep = torch.full((rgb.shape[0],), time, device=rgb.device, dtype=torch.long)
            alpha = self.alpha_bar[time]
            prediction = self.denoise(noisy, timestep, condition)
            clean = self.clean_prediction(noisy, prediction, alpha)
            if index + 1 < len(times):
                next_alpha = self.alpha_bar[times[index + 1]]
                # Match the noise to the clipped estimate before the deterministic DDIM update.
                noise = (noisy - alpha.sqrt() * clean) / (1 - alpha).sqrt()
                noisy = next_alpha.sqrt() * clean + (1 - next_alpha).sqrt() * noise

        return self.to_depth(clean)
