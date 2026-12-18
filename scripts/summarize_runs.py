"""Average the test metrics under runs/ over seeds and write runs/summary.csv."""

import csv
from pathlib import Path
import re
from statistics import mean, stdev

RUNS = Path(__file__).resolve().parents[1] / "runs"
COLUMNS = ("mae", "abs_rel", "rmse", "log10", "delta1", "delta2", "delta3", "fps", "params")


def main():
    groups = {}
    for path in sorted(RUNS.glob("*-seed*/test_metrics*.csv")):
        match = re.fullmatch(r"(.+)-seed\d+(-scratch|-gated)?", path.parent.name)
        if not match:  # smoke and interrupted runs
            continue
        name = match[1] + (match[2] or "") + path.stem.removeprefix("test_metrics")
        with path.open(newline="", encoding="utf-8") as source:
            groups.setdefault(name, []).append(next(csv.DictReader(source)))

    with (RUNS / "summary.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["run", "seeds", *(f"{c}_{stat}" for c in COLUMNS for stat in ("mean", "std"))])
        for name, rows in groups.items():
            values = {c: [float(row[c]) for row in rows] for c in COLUMNS}
            spread = {c: stdev(v) if len(v) > 1 else float("nan") for c, v in values.items()}
            writer.writerow([name, len(rows), *(x for c in COLUMNS for x in (mean(values[c]), spread[c]))])
            print(f"{name:34} n={len(rows)} " + "  ".join(
                f"{c} {mean(values[c]):.3f}±{spread[c]:.3f}" for c in ("abs_rel", "rmse", "delta1", "fps")))


if __name__ == "__main__":
    main()
