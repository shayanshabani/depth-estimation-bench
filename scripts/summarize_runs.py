"""Check histories and test scores before averaging across the three training seeds."""

import argparse
import csv
import math
from pathlib import Path
import re
from statistics import mean, stdev
import sys

RUNS = Path(__file__).resolve().parents[1] / "runs"
METRICS = ("mae", "abs_rel", "rmse", "log10", "delta1", "delta2", "delta3")
COLUMNS = (*METRICS, "fps", "params")
SEEDS = (42, 43, 44)
EPOCHS = 15


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def check_history(folder):
    rows = read_rows(folder / "history.csv")
    if len(rows) != EPOCHS:
        raise ValueError(f"{folder}: expected {EPOCHS} epochs, found {len(rows)}")
    for epoch, row in enumerate(rows, 1):
        if int(row["epoch"]) != epoch:
            raise ValueError(f"{folder}: expected epoch {epoch}")
        required = ["train_mae", *("val_" + k for k in METRICS)]
        if folder.name.startswith(("densedepth-", "glpdepth-", "diffusion-")):
            required.append("train_loss")
        for column in required:
            if not row.get(column):
                raise ValueError(f"{folder}: missing {column} at epoch {epoch}")
        for key, value in row.items():
            if not value or not math.isfinite(float(value)):
                raise ValueError(f"{folder}: invalid {key} at epoch {epoch}")
    return min(rows, key=lambda r: float(r["val_mae"]))


def check_test(folder, suffix=""):
    score, = read_rows(folder / f"test_metrics{suffix}.csv")
    images = read_rows(folder / f"test_per_image{suffix}.csv")
    if len(images) != 654 or len({r["id"] for r in images}) != 654:
        raise ValueError(f"{folder}: expected 654 distinct test images")
    counts = [int(r["valid_pixels"]) for r in images]
    if min(counts) <= 0 or not all(float(score[k]) > 0 for k in ("fps", "params")):
        raise ValueError(f"{folder}: invalid pixel count, FPS or model size")
    if suffix and (suffix != "_ddim" + score["ddim_steps"] or score["sample_seed"] != "42"):
        raise ValueError(f"{folder}: inconsistent DDIM settings")
    for key in COLUMNS:
        value = float(score[key])
        if not math.isfinite(value):
            raise ValueError(f"{folder}: invalid {key}")
        if key in METRICS:
            power = 2 if key == "rmse" else 1
            total = sum(n * float(r[key]) ** power for n, r in zip(counts, images))
            expected = (total / sum(counts)) ** (1 / power)
            if not math.isclose(value, expected, rel_tol=1e-5, abs_tol=1e-7):
                raise ValueError(f"{folder}: {key} disagrees with per-image scores")
    return score, images


def collect(root, *, retries=None):
    groups = {}
    problems = []
    reference = None
    for folder in sorted(root.glob("*-seed*")):
        match = re.fullmatch(r"(.+)-seed(42|43|44)(-scratch|-gated)?", folder.name)
        if not match:
            continue
        if retries is not None and match[1] == "densedepth-50k" and not match[3]:
            folder = retries / folder.name
        try:
            check_history(folder)
            suffixes = ("_ddim5", "_ddim10", "_ddim20", "_ddim50") if match[1].startswith("diffusion-") else ("",)
            for suffix in suffixes:
                score, images = check_test(folder, suffix)
                ids = [(r["id"], r["scene"], r["valid_pixels"]) for r in images]
                if reference is None:
                    reference = ids
                if ids != reference:
                    raise ValueError(f"{folder}: test images or order differ")
                name = match[1] + (match[3] or "") + suffix
                groups.setdefault(name, {})[int(match[2])] = score
        except (OSError, ValueError, KeyError, TypeError) as error:
            problems.append(str(error))
    for name, group in list(groups.items()):
        if set(group) != set(SEEDS):
            problems.append(f"{name}: missing valid seeds {sorted(set(SEEDS) - group.keys())}")
            del groups[name]
    return groups, problems


def summarize(root, output):
    groups, problems = collect(root)
    for issue in problems:
        print(issue, file=sys.stderr)
    if not groups:
        raise ValueError(f"No complete three-seed results in {root}")
    write_summary(groups, output)
    return not problems


def write_summary(groups, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["run", "seeds", *(f"{c}_{stat}" for c in COLUMNS for stat in ("mean", "std"))])
        for name, group in groups.items():
            values = [[float(row[c]) for row in group.values()] for c in COLUMNS]
            writer.writerow([name, len(group), *(x for v in values for x in (mean(v), stdev(v)))])
    print(f"Saved {len(groups)} complete comparisons to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=RUNS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not summarize(args.root, args.output or args.root / "checked_summary.csv"):
        sys.exit("Excluded incomplete results. See the warnings above.")
