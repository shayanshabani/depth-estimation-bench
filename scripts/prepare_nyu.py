"""Download and prepare the labeled NYU Depth V2 dataset."""

import argparse
import csv
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import h5py
import numpy as np
from PIL import Image
from scipy.io import loadmat


DOWNLOADS = {
    "splits.mat": "https://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat",
    "nyu_depth_v2_labeled.mat": (
        "https://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat"
    ),
}
DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "data" / "nyu_depth_v2"
RGB_SIZE = (320, 240)
DEPTH_SIZE = (160, 120)
NUM_IMAGES = 1449
MAX_DEPTH_M = 10.0


def download(url, destination):
    if destination.is_file():
        print(f"Using {destination.name}", flush=True)
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {destination.name}...", flush=True)
    with TemporaryDirectory(dir=destination.parent) as temp_dir:
        partial = Path(temp_dir) / destination.name
        with urlopen(url, timeout=60) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output, length=1024 * 1024)
        expected_size = response.headers.get("Content-Length")
        if expected_size is not None and partial.stat().st_size != int(expected_size):
            raise ValueError(f"Download ended early for {destination.name}. Run the command again.")
        partial.replace(destination)


def official_split(path):
    split = loadmat(path)
    # MATLAB indices start at 1.
    train = sorted(int(index) - 1 for index in split["trainNdxs"].ravel())
    test = sorted(int(index) - 1 for index in split["testNdxs"].ravel())
    if (len(train), len(test)) != (795, 654) or sorted(train + test) != list(range(NUM_IMAGES)):
        raise ValueError("splits.mat must contain the official 795 train and 654 test indices.")
    return train, test


def scene_names(dataset):
    references = dataset["scenes"][:].ravel()
    return [
        "".join(chr(int(char)) for char in dataset[reference][:].ravel())
        for reference in references
    ]


def hold_out_scenes(train, scenes):
    by_scene = {}
    for index in train:
        by_scene.setdefault(scenes[index], []).append(index)

    names = sorted(by_scene)
    if len(names) < 2:
        raise ValueError("At least two training scenes are needed for validation.")
    random.Random(42).shuffle(names)
    target = round(0.10 * len(train))
    counts = np.cumsum([len(by_scene[name]) for name in names])
    # Pick the prefix of shuffled scenes closest to 10%, leaving at least one for training.
    scene_count = int(np.argmin(np.abs(counts[:-1] - target))) + 1
    val_scenes = set(names[:scene_count])
    return (
        [index for index in train if scenes[index] not in val_scenes],
        [index for index in train if scenes[index] in val_scenes],
    )


def save_pair(rgb, depth, rgb_path, depth_path):
    rgb.resize(RGB_SIZE, Image.Resampling.BILINEAR).save(rgb_path)

    # Keep depth edges and missing pixels when shrinking the depth map.
    depth = np.asarray(
        Image.fromarray(depth.astype(np.float32, copy=False)).resize(DEPTH_SIZE, Image.Resampling.NEAREST)
    )
    valid = np.isfinite(depth) & (depth > 0) & (depth <= MAX_DEPTH_M)
    millimeters = np.zeros(depth.shape, dtype=np.uint16)
    millimeters[valid] = np.maximum(1, np.rint(depth[valid] * 1000)).astype(np.uint16)
    Image.fromarray(millimeters).save(depth_path)


def write_split(output, name, indices, scenes, images, depths):
    (output / name / "rgb").mkdir(parents=True)
    (output / name / "depth").mkdir()
    with (output / f"{name}.csv").open("w", newline="", encoding="utf-8") as manifest:
        writer = csv.writer(manifest)
        writer.writerow(["id", "scene", "rgb", "depth"])
        for index in indices:
            # Use the original, 1-based frame ID in file names and manifests.
            filename = f"{index + 1:04d}.png"
            rgb_path = f"{name}/rgb/{filename}"
            depth_path = f"{name}/depth/{filename}"
            # h5py reads the MATLAB axes in reverse order.
            rgb = Image.fromarray(images[index].transpose(2, 1, 0))
            save_pair(rgb, depths[index].T, output / rgb_path, output / depth_path)
            writer.writerow([index + 1, scenes[index], rgb_path, depth_path])
    print(f"{name}: {len(indices)} pairs", flush=True)


def prepare(root):
    raw = root / "raw"
    output = root / "prepared"
    if output.exists():
        raise ValueError(f"{output} already exists. Move it aside to prepare the data again.")

    train, test = official_split(raw / "splits.mat")
    with h5py.File(raw / "nyu_depth_v2_labeled.mat", "r") as dataset:
        images, depths = dataset["images"], dataset["depths"]
        scenes = scene_names(dataset)
        if (
            images.shape != (NUM_IMAGES, 3, 640, 480)
            or depths.shape != (NUM_IMAGES, 640, 480)
            or len(scenes) != NUM_IMAGES
        ):
            raise ValueError("Unexpected layout in nyu_depth_v2_labeled.mat.")
        train, val = hold_out_scenes(train, scenes)

        # Publish the prepared directory only once every pair has been written.
        with TemporaryDirectory(dir=root) as temp_dir:
            staging = Path(temp_dir) / "prepared"
            for name, indices in (("train", train), ("val", val), ("test", test)):
                write_split(staging, name, indices, scenes, images, depths)
            staging.rename(output)
    print(f"Prepared data is in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Dataset directory")
    parser.add_argument("--skip-download", action="store_true", help="Use the .mat files in root/raw")
    args = parser.parse_args()

    try:
        if not args.skip_download:
            for filename, url in DOWNLOADS.items():
                download(url, args.root / "raw" / filename)
        prepare(args.root)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Could not prepare NYU Depth V2: {error}\n")


if __name__ == "__main__":
    main()
