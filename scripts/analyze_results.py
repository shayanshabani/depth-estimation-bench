"""Paired AbsRel differences for the original runs and the DenseDepth retries."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

from summarize_runs import RUNS, SEEDS, collect, read_rows, write_summary


def comparisons():
    for split in ("labeled", "50k"):
        for model in ("unet", "densedepth", "fastdepth", "diffusion"):
            suffix = "_ddim10" if model == "diffusion" else ""
            yield f"glpdepth-{split}", f"{model}-{split}{suffix}"
        for steps in (5, 20, 50):
            yield f"diffusion-{split}_ddim{steps}", f"diffusion-{split}_ddim10"
    for model in ("densedepth", "fastdepth", "glpdepth"):
        yield f"{model}-labeled", f"{model}-labeled-scratch"
    for model in ("densedepth", "glpdepth"):
        yield f"{model}-labeled-gated", f"{model}-labeled"
    for model in ("unet", "densedepth", "fastdepth", "glpdepth", "diffusion"):
        suffix = "_ddim10" if model == "diffusion" else ""
        yield f"{model}-50k{suffix}", f"{model}-labeled{suffix}"


def abs_rel(name, retries):
    base, _, steps = name.partition("_ddim")
    model, split, *variant = base.split("-")
    root = retries if retries and base == "densedepth-50k" else RUNS
    filename = f"test_per_image_ddim{steps}.csv" if steps else "test_per_image.csv"
    scores = []
    for seed in SEEDS:
        folder = "-".join([model, split, f"seed{seed}", *variant])
        scores.append([float(row["abs_rel"]) for row in read_rows(root / folder / filename)])
    return np.array(scores)


def paired_statistics(differences, scenes, weights):
    # Keep all frames from a room together. Training seeds stay fixed.
    rng = np.random.default_rng(42)
    scene_sums = np.bincount(scenes, weights=weights * differences.mean(axis=0))
    sizes = np.bincount(scenes, weights=weights)
    n = len(sizes)
    observed = scene_sums.sum()
    extreme = 0
    estimates = []
    for _ in range(20):
        sample = rng.integers(n, size=(500, n))
        estimates.extend(scene_sums[sample].sum(axis=1) / sizes[sample].sum(axis=1))
        signs = rng.integers(2, size=(500, n), dtype=np.int8) * 2 - 1
        permuted = (signs * scene_sums).sum(axis=1)
        extreme += np.count_nonzero(np.abs(permuted) >= abs(observed))
    low, high = np.quantile(estimates, (0.025, 0.975))
    return [observed / sizes.sum(), low, high, (extreme + 1) / 10001,
            *np.average(differences, axis=1, weights=weights)]


def main(retries, output):
    groups, issues = collect(RUNS, retries=retries)
    for issue in issues:
        print(issue, file=sys.stderr)
    expected = {name for pair in comparisons() for name in pair}
    if retries is None:
        expected.remove("densedepth-50k")
    if set(groups) != expected:
        sys.exit(f"Unexpected or missing groups: {sorted(set(groups) ^ expected)}")
    rows = read_rows(RUNS / "unet-labeled-seed42/test_per_image.csv")
    _, scenes = np.unique([row["scene"] for row in rows], return_inverse=True)
    weights = np.array([int(row["valid_pixels"]) for row in rows])
    values = {name: abs_rel(name, retries) for name in groups}
    results = []
    for a, b in comparisons():
        if a in values and b in values:
            results.append([a, b, *paired_statistics(values[a] - values[b], scenes, weights)])
    # Holm adjustment across all comparisons in this table.
    previous = 0
    for index, row in enumerate(sorted(results, key=lambda r: r[5])):
        previous = max(previous, min(1, row[5] * (len(results) - index)))
        row.append(previous)
    write_summary(groups, output / "summary.csv")
    with (output / "paired_abs_rel.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["a", "b", "a_minus_b", "ci_low", "ci_high", "p_two_sided",
                         "seed42", "seed43", "seed44", "p_holm"])
        writer.writerows(results)
    print(f"{len(results)} pairs across {len(set(scenes))} scenes. Saved {output / 'paired_abs_rel.csv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retries", type=Path, help="Folder containing the three new DenseDepth runs")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    default = RUNS / ("analysis" if args.retries else "analysis_original")
    main(args.retries, args.output or default)
