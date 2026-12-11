"""Read the RGB and depth PNGs written by the NYU prep scripts."""

import csv
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch.utils.data import Dataset


DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "data" / "nyu_depth_v2"
MAX_DEPTH_M = 10.0


class NYUDepthDataset(Dataset):
    def __init__(self, manifest, *, augment=False):
        manifest = Path(manifest)
        self.folder = manifest.parent
        self.augment = augment
        with manifest.open(newline="", encoding="utf-8") as source:
            self.rows = list(csv.DictReader(source))
        if not self.rows:
            raise ValueError(f"No image pairs in {manifest}.")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.folder / row["rgb"]) as source:
            rgb = source.convert("RGB")
        with Image.open(self.folder / row["depth"]) as source:
            depth = np.array(source, dtype=np.float32) / 1000

        if self.augment:
            if random.random() < 0.5:
                rgb = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                depth = np.flip(depth, axis=1).copy()
            rgb = ImageEnhance.Brightness(rgb).enhance(random.uniform(0.8, 1.2))
            rgb = ImageEnhance.Contrast(rgb).enhance(random.uniform(0.8, 1.2))
            rgb = ImageEnhance.Color(rgb).enhance(random.uniform(0.8, 1.2))

        rgb = torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float() / 255
        depth = torch.from_numpy(depth).unsqueeze(0)
        valid = (depth > 0) & (depth <= MAX_DEPTH_M)
        return {"rgb": rgb, "depth": depth, "valid": valid}
