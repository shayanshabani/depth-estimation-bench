"""Rebuild the accuracy tables from the two unpacked Colab exports."""

import csv
import hashlib
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1] / "runs" / "colab"
MAIN = ROOT / "main"
SHORT = ROOT / "short"
METRICS = ("mae", "abs_rel", "rmse", "log10", "delta1", "delta2", "delta3")


def read(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify(folder):
    for item in read(folder / "file_index.csv"):
        path = folder / item["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"File differs from the Colab export: {path}")


def collect():
    rows = []
    fields = ("run", "seed", *METRICS)
    for row in read(MAIN / "analysis/evaluations.csv"):
        rows.append({key: row[key] for key in fields} | {"source": "main"})

    controls = set()
    for row in read(SHORT / "test/test_per_seed.csv"):
        seed, steps = row["training_seed"], int(row["ddim_steps"])
        if steps == 5:
            # The second notebook evaluated the same checkpoints again.
            path = Path(f"diffusion-50k-seed{seed}-x0/test_per_image_ddim5.csv")
            if (MAIN / "runs" / path).read_bytes() != (SHORT / "test" / path).read_bytes():
                raise ValueError(f"Five-step control changed for seed {seed}")
            controls.add(seed)
        elif 1 <= steps <= 4:
            rows.append({"run": f"diffusion-50k-x0_ddim{steps}", "seed": seed,
                         **{key: row[key] for key in METRICS}, "source": "short"})
        else:
            raise ValueError(f"Unexpected step count: {steps}")
    if controls != {"42", "43", "44"} or len(rows) != 99:
        raise ValueError("Expected three controls and 99 evaluations")
    return sorted(rows, key=lambda row: (row["run"], row["seed"]))


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["run"]].append(row)
    summary = []
    for name, group in groups.items():
        if sorted(row["seed"] for row in group) != ["42", "43", "44"]:
            raise ValueError(f"Missing or duplicate seed in {name}")
        result = {"run": name, "seeds": len(group)}
        for metric in METRICS:
            values = [float(row[metric]) for row in group]
            result[metric + "_mean"] = mean(values)
            result[metric + "_std"] = stdev(values)
        summary.append(result)
    return summary


if __name__ == "__main__":
    verify(MAIN)
    verify(SHORT)
    evaluations = collect()
    summary = summarize(evaluations)
    write(ROOT / "evaluations.csv", evaluations)
    write(ROOT / "summary.csv", summary)
    print(f"{len(evaluations)} evaluations in {len(summary)} groups")
