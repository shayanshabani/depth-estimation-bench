"""Prepare the DenseDepth NYU Depth V2 training frames from a local ZIP."""

import argparse
from collections import Counter
import csv
from io import TextIOWrapper
from pathlib import Path, PurePosixPath
import re
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import numpy as np
from PIL import Image

from prepare_nyu import DEFAULT_ROOT, MAX_DEPTH_M, save_pair


TRAIN_MANIFEST = "data/nyu2_train.csv"
TRAIN_FOLDER = ("data", "nyu2_train")


def scene_name(folder):
    # Multiple recordings of a room have suffixes like _0001a and _0001b.
    return re.sub(r"(?<=\d)[a-z]$", "", folder.removesuffix("_out"))


def labeled_scenes(root):
    split_by_scene = {}
    for split in ("train", "val", "test"):
        manifest = root / "prepared" / f"{split}.csv"
        if not manifest.is_file():
            raise ValueError(f"Missing {manifest}. Run scripts/prepare_nyu.py first with the same --root.")
        with manifest.open(newline="", encoding="utf-8") as source:
            scenes = {scene_name(row["scene"]) for row in csv.DictReader(source)}
        if not scenes or "" in scenes:
            raise ValueError(f"No valid scene list in {manifest}.")
        if scenes.intersection(split_by_scene):
            raise ValueError(f"A scene in {manifest} also appears in another labeled split.")
        split_by_scene.update(dict.fromkeys(scenes, split))
    return split_by_scene


def archive_pairs(archive):
    manifests = [
        name for name in archive.namelist()
        if name == TRAIN_MANIFEST or name.endswith("/" + TRAIN_MANIFEST)
    ]
    if len(manifests) != 1:
        raise ValueError(f"Expected one {TRAIN_MANIFEST} in the ZIP.")
    manifest = manifests[0]
    prefix = manifest.removesuffix(TRAIN_MANIFEST)
    with TextIOWrapper(archive.open(manifest), encoding="utf-8-sig", newline="") as source:
        for row_id, row in enumerate(csv.reader(source), start=1):
            if not row:
                continue
            if len(row) != 2:
                raise ValueError(f"Expected an RGB and depth path on manifest row {row_id}.")
            rgb, depth = (PurePosixPath(path.strip()) for path in row)
            if (
                len(rgb.parts) != 4
                or rgb.parts[:2] != TRAIN_FOLDER
                or ".." in rgb.parts
                or depth.parent != rgb.parent
                or rgb.stem != depth.stem
                or rgb.suffix.lower() not in {".jpg", ".jpeg"}
                or depth.suffix.lower() != ".png"
            ):
                raise ValueError(f"Unexpected pair paths on manifest row {row_id}: {row}")
            yield row_id, scene_name(rgb.parent.name), prefix + str(rgb), prefix + str(depth)


def prepare(root, archive_path):
    output = root / "prepared_50k"
    if output.exists():
        raise ValueError(f"{output} already exists. Move it aside to prepare the data again.")
    split_by_scene = labeled_scenes(root)

    counts = Counter()
    with ZipFile(archive_path) as archive, TemporaryDirectory(dir=root) as temp_dir:
        staging = Path(temp_dir) / "prepared_50k"
        (staging / "train" / "rgb").mkdir(parents=True)
        (staging / "train" / "depth").mkdir()
        with (staging / "train.csv").open("w", newline="", encoding="utf-8") as manifest:
            writer = csv.writer(manifest)
            writer.writerow(["id", "scene", "rgb", "depth"])
            for row_id, scene, rgb_member, depth_member in archive_pairs(archive):
                split = split_by_scene.get(scene, "unknown")
                counts[split] += 1
                if split != "train":
                    continue

                rgb_path = f"train/rgb/{row_id:05d}.png"
                depth_path = f"train/depth/{row_id:05d}.png"
                with archive.open(rgb_member) as rgb_file, archive.open(depth_member) as depth_file:
                    with Image.open(rgb_file) as rgb, Image.open(depth_file) as depth:
                        if depth.mode != "L":
                            raise ValueError(f"Expected an 8-bit depth image in {depth_member}.")
                        # DenseDepth encodes 0 to 10 meters as 0 to 255.
                        depth_m = np.asarray(depth, dtype=np.float32) * (MAX_DEPTH_M / 255)
                        save_pair(rgb.convert("RGB"), depth_m, staging / rgb_path, staging / depth_path)
                writer.writerow([row_id, scene, rgb_path, depth_path])
                if counts["train"] % 5000 == 0:
                    print(f"Prepared {counts['train']} training pairs...", flush=True)

        if not counts["train"]:
            raise ValueError("No archive frames matched the labeled training scenes.")
        staging.rename(output)

    print(f"Prepared {counts['train']} training pairs in {output}")
    print(f"Skipped {counts['val']} validation, {counts['test']} test, and {counts['unknown']} unknown pairs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Same dataset directory as labeled prep")
    parser.add_argument("--archive", type=Path, help="Path to the downloaded ZIP")
    args = parser.parse_args()
    archive = args.archive or args.root / "raw" / "nyu_data.zip"

    try:
        if not archive.is_file():
            raise ValueError(f"Missing {archive}. Download the 50K ZIP listed in the README.")
        prepare(args.root, archive)
    except (OSError, ValueError, KeyError, BadZipFile) as error:
        parser.exit(1, f"Could not prepare the NYU Depth V2 training frames: {error}\n")


if __name__ == "__main__":
    main()
