"""Run the DenseDepth retries and one diffusion pilot on two GPUs."""

import argparse
from concurrent.futures import as_completed, ThreadPoolExecutor
from dataclasses import dataclass
import fcntl
import os
from pathlib import Path
import platform
import subprocess
import sys
from threading import Event
import time

from summarize_runs import EPOCHS, RUNS, SEEDS, check_history, check_test, read_rows, summarize

REPO = RUNS.parent
DATA = REPO / "data/nyu_depth_v2"


@dataclass(frozen=True)
class Job:
    model: str
    split: str
    seed: int
    variant: str = ""

    @property
    def name(self):
        return f"{self.model}-{self.split}-seed{self.seed}{self.variant}"

    def training_args(self):
        flags = {"-scratch": ["--from-scratch"], "-gated": ["--attention-gates"],
                 "-x0": ["--predict-depth"], "": []}
        extra = flags[self.variant]
        if self.model == "densedepth" and self.split == "50k":
            extra = ["--no-amp"]
        return ["--train-set", self.split, "--seed", str(self.seed), "--epochs", str(EPOCHS), *extra]


def jobs(full):
    if not full:
        return [
            Job("densedepth", "50k", 43), Job("diffusion", "labeled", 42, "-x0"),
            Job("densedepth", "50k", 42), Job("densedepth", "50k", 44),
        ]
    models = ("unet", "densedepth", "fastdepth", "glpdepth", "diffusion")
    standard = [Job(m, split, s) for split in ("labeled", "50k") for s in SEEDS for m in models]
    scratch = [Job(m, "labeled", s, "-scratch") for s in SEEDS for m in models[1:4]]
    gates = [Job(m, "labeled", s, "-gated") for s in SEEDS for m in ("densedepth", "glpdepth")]
    return standard + scratch + gates


def preflight(root):
    import torch
    import torchvision

    if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        raise ValueError("Expected two visible CUDA GPUs. Check nvidia-smi and the PyTorch installation.")
    info = [f"Python {platform.python_version()}, torch {torch.__version__}, "
            f"torchvision {torchvision.__version__}, CUDA {torch.version.cuda}"]
    for index in (0, 1):
        info.append(f"GPU {index}: {torch.cuda.get_device_name(index)}")
    info.append(subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv"], text=True
    ).strip())
    info.append("Commit " + subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    for folder, split, count in (("prepared", "train", 714), ("prepared", "val", 81),
                                 ("prepared", "test", 654), ("prepared_50k", "train", 43471)):
        path = DATA / folder / f"{split}.csv"
        rows = read_rows(path)
        if len(rows) != count:
            raise ValueError(f"{path}: expected {count} pairs, got {len(rows)}")
        if split == "test":
            baseline = read_rows(RUNS / "unet-labeled-seed42/test_per_image.csv")
            if [(r["id"], r["scene"]) for r in rows] != [(r["id"], r["scene"]) for r in baseline]:
                raise ValueError("Test images differ from the original benchmark.")
        info.append(f"{folder}/{split}: {count}")
    print(*info, sep="\n", flush=True)
    with (root / "environment.txt").open("a") as stream:
        print(time.ctime(), *info, sep="\n", file=stream)


def launch(job, gpu, log, args):
    # Use repo-relative paths in the shared logs.
    args = [arg.relative_to(REPO) if isinstance(arg, Path) and arg.is_relative_to(REPO) else arg for arg in args]
    command = [f"train_{job.model}.py", "--device", "cuda", *map(str, args)]
    print(f"GPU {gpu} | {job.name} | {log}", flush=True)
    with log.open("a") as stream:
        print(time.ctime(), f"GPU {gpu}", *command, file=stream, flush=True)
        result = subprocess.run([sys.executable, "-u", *command],
                                env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)},
                                stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{job.name} failed. See {log}")


def train(job, gpu, root):
    folder = root / job.name
    log = root / f"{job.name}.log"
    if folder.exists():
        try:
            check_history(folder)
            if (folder / "trained").is_file() and (folder / "best.pt").stat().st_size > 0:
                print(f"Keeping completed training for {job.name}", flush=True)
                return
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(error, flush=True)
        archive = root / "incomplete" / f"{job.name}-{time.time_ns()}"
        archive.parent.mkdir(exist_ok=True)
        folder.rename(archive)
        if log.exists():
            log.rename(archive / "training.log")
    launch(job, gpu, log, [*job.training_args(), "--output", folder])
    best = check_history(folder)
    if not (folder / "best.pt").stat().st_size:
        raise ValueError(f"{folder}: empty checkpoint")
    (folder / "trained").write_text(f"Best validation epoch {best['epoch']}\n")


def evaluate(job, root):
    folder = root / job.name
    if job.variant == "-x0":
        # Choose the next experiment using validation only.
        original = check_history(RUNS / "diffusion-labeled-seed42")
        pilot = check_history(folder)
        with (root / "pilot.txt").open("w") as stream:
            for label, row in (("Noise", original), ("Clean depth", pilot)):
                line = f"{label}: val MAE {float(row['val_mae']):.5f} m at epoch {row['epoch']}"
                print(line)
                print(line, file=stream)
        return
    for steps in ((5, 10, 20, 50) if job.model == "diffusion" else (None,)):
        suffix = f"_ddim{steps}" if steps else ""
        done = folder / f"evaluated{suffix}"
        if done.exists():
            try:
                check_test(folder, suffix)
                continue
            except (OSError, ValueError, KeyError, TypeError) as error:
                print(error, flush=True)
        extra = ["--ddim-steps", steps, "--sample-seed", 42] if steps else []
        launch(job, 1, root / f"{job.name}.log", ["--evaluate", folder / "best.pt", *extra])
        check_test(folder, suffix)
        done.touch()


def main(full):
    os.chdir(REPO)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    root = RUNS / ("reproduction" if full else "followup")
    root.mkdir(parents=True, exist_ok=True)
    plan = jobs(full)
    with (RUNS / ".gpu-jobs.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("An experiment is already running.")
        preflight(root)
        # Let a running job finish if the other card fails, but don't start more.
        stopped = Event()

        def worker(gpu):
            for job in plan[gpu::2]:
                if stopped.is_set():
                    break
                train(job, gpu, root)

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(worker, gpu) for gpu in (0, 1)]
            for future in as_completed(futures):
                if future.exception():
                    stopped.set()
                    print(f"{future.exception()} Waiting for any active job to finish.", flush=True)
                    future.result()
        for job in plan:
            evaluate(job, root)
        if not summarize(root, root / "checked_summary.csv"):
            sys.exit("Some results failed the checks.")
        if not full:
            print("Results checked. Ready to push runs/followup/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Repeat all 45 training runs in runs/reproduction")
    args = parser.parse_args()
    try:
        main(args.full)
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
