"""Rearrange the saved preview strips into the example figures of the report."""
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / 'runs'
FOLDERS = ['unet-50k-seed42/examples', 'followup/densedepth-50k-seed42/examples', 'fastdepth-50k-seed42/examples',
           'glpdepth-50k-seed42/examples', 'diffusion-50k-seed42/examples_ddim10',
           'colab/main/runs/diffusion-50k-seed42-x0/examples_ddim10']
WIDTH, HEIGHT, GAP = 160, 120, 4
SAVED_MAX, SHOWN_MAX = 10, 6    # meters

# The previews use this color map from 0 to 10 m. Read the depth back and show 0 to 6 m.
STOPS = [0, .25, .5, .75, 1]
COLORS = np.array([[15, 12, 45], [95, 24, 125], [185, 55, 85], [245, 140, 40], [252, 245, 165]], float)


def color(x):
    return np.stack([np.interp(x, STOPS, COLORS[:, c]) for c in range(3)], -1)


LEVELS = np.linspace(0, 1, 1001)
TABLE = color(LEVELS)


def rescale(panel):
    pixels, inverse = np.unique(panel.reshape(-1, 3), axis=0, return_inverse=True)
    nearest = ((pixels[:, None].astype(float) - TABLE) ** 2).sum(-1).argmin(1)
    shown = color(np.clip(LEVELS[nearest] * SAVED_MAX / SHOWN_MAX, 0, 1))
    return shown[inverse.ravel()].reshape(panel.shape).round().astype(np.uint8)


def figure(name, frames):
    # Two rows per image: RGB and predictions, then true depth and errors.
    rows = []
    for frame in frames:
        strips = [np.asarray(Image.open(RUNS / f / f'{frame}_preview.png').convert('RGB')) for f in FOLDERS]
        parts = [[s[:, i * WIDTH:(i + 1) * WIDTH] for i in range(4)] for s in strips]
        rows += [[parts[0][0]] + [rescale(p[2]) for p in parts], [rescale(parts[0][1])] + [p[3] for p in parts]]
    canvas = np.full((len(rows) * (HEIGHT + GAP) - GAP + 8 * (len(frames) - 1), 7 * (WIDTH + GAP) - GAP, 3), 255, np.uint8)
    for r, row in enumerate(rows):
        top = r * (HEIGHT + GAP) + 8 * (r // 2)
        for c, panel in enumerate(row):
            canvas[top:top + HEIGHT, c * (WIDTH + GAP):c * (WIDTH + GAP) + WIDTH] = panel
    image = Image.fromarray(canvas)
    image.resize((2 * image.width, 2 * image.height), Image.Resampling.NEAREST).save(HERE / 'figures' / f'{name}.png')


figure('examples-main', (769, 1449))
figure('examples-more', (413, 1149))
bar = np.repeat(color(np.linspace(0, 1, 512))[None], 16, 0).round().astype(np.uint8)
Image.fromarray(bar).save(HERE / 'figures/colorbar.png')
