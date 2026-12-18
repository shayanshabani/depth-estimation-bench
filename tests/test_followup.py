"""Small CPU checks. Run with python -m unittest discover -s tests."""

from contextlib import redirect_stdout
from io import StringIO
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from depth_bench.diffusion import DiffusionDepth
from depth_bench.training import sums_to_scores, train_epoch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import analyze_results
import run_followup as runner
from summarize_runs import check_history, check_test, read_rows


class TrainingChecks(unittest.TestCase):
    def test_reject_invalid_metrics(self):
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            sums_to_scores(torch.tensor([float("nan"), 1, 1, 1, 1, 1, 1, 10]))

    def test_stop_before_bad_update(self):
        model = torch.nn.Conv2d(3, 1, 1)
        optimizer = torch.optim.Adam(model.parameters())
        batch = {"rgb": torch.ones(1, 3, 2, 2), "depth": torch.ones(1, 1, 2, 2),
                 "valid": torch.ones(1, 1, 2, 2, dtype=torch.bool)}
        with self.assertRaisesRegex(ValueError, "batch 1"):
            train_epoch(model, [batch], optimizer, torch.amp.GradScaler(enabled=False),
                        torch.device("cpu"), False, lambda p, *_: p.sum() * float("nan"))
        self.assertFalse(optimizer.state)

    def test_clean_depth_ddim(self):
        model = DiffusionDepth(pretrained=False, predict_depth=True).eval()
        self.assertIn("depth_target", model.state_dict())
        rgb = torch.zeros(1, 3, 32, 32)
        with patch.object(model, "condition", return_value=None), patch.object(
            model, "denoise", side_effect=lambda x, *args: torch.full_like(x, 0.2)
        ):
            result = model(rgb, steps=10)
        torch.testing.assert_close(result, torch.full_like(result, 6.0))


class RunnerChecks(unittest.TestCase):
    def test_bad_histories_even_with_valid_scores(self):
        for seed, epoch in ((43, 4), (44, 3)):
            folder = runner.RUNS / f"densedepth-50k-seed{seed}"
            check_test(folder)
            with self.assertRaisesRegex(ValueError, f"epoch {epoch}"):
                check_history(folder)

    def test_schedule_and_restart(self):
        checks = REPO / "data/checks"
        checks.mkdir(parents=True, exist_ok=True)
        original = runner.RUNS
        plan = runner.jobs(False)
        self.assertEqual(len(set(runner.jobs(True))), 45)
        calls = []

        def simulate(job, gpu, log, args):
            calls.append((job.name, gpu))
            log.touch()
            folder = log.parent / job.name
            sample = original / "densedepth-50k-seed42"
            if "--evaluate" in args:
                self.assertEqual(gpu, 1)
                self.assertNotIn("--no-amp", args)
                self.assertEqual(job.model, "densedepth")
                for path in sample.glob("test*.csv"):
                    shutil.copy(path, folder)
            else:
                folder.mkdir()
                if job.model == "densedepth":
                    self.assertIn("--no-amp", args)
                else:
                    self.assertIn("--predict-depth", args)
                shutil.copy(sample / "history.csv", folder)
                (folder / "best.pt").write_bytes(b"test")

        with tempfile.TemporaryDirectory(dir=checks) as temp:
            root = Path(temp)
            followup = root / "followup"
            followup.mkdir()
            (root / "diffusion-labeled-seed42").mkdir()
            shutil.copy(original / "diffusion-labeled-seed42/history.csv", root / "diffusion-labeled-seed42")
            interrupted = followup / plan[0].name
            interrupted.mkdir()
            shutil.copy(original / plan[0].name / "history.csv", interrupted)
            (interrupted / "trained").touch()
            (interrupted / "best.pt").write_bytes(b"old")
            with (
                redirect_stdout(StringIO()),
                patch.object(runner, "RUNS", root),
                patch.object(runner, "launch", simulate),
                patch.object(runner, "preflight", lambda path: (path / "environment.txt").touch()),
            ):
                runner.main(False)
                runner.main(False)
            self.assertEqual(len(calls), 7)
            self.assertCountEqual(calls[:4], [(job.name, i % 2) for i, job in enumerate(plan)])
            self.assertEqual(len(list((followup / "incomplete").iterdir())), 1)
            self.assertTrue((followup / "pilot.txt").is_file())
            self.assertFalse(list(followup.glob("*.zip")))
            row, = read_rows(followup / "checked_summary.csv")
            self.assertEqual(row["seeds"], "3")
            # Simulate pulling just the files Git would share, without staging anything.
            shared = {"environment.txt", "pilot.txt", "checked_summary.csv"}
            for job in plan:
                shared.update([job.name + ".log", job.name + "/history.csv"])
                if job.model == "densedepth":
                    shared.update(job.name + "/" + name for name in (
                        "test_metrics.csv", "test_per_image.csv", "examples/1_preview.png"
                    ))
                    examples = followup / job.name / "examples"
                    examples.mkdir()
                    (examples / "1_preview.png").touch()
                    (examples / "1_pred_mm.png").touch()
            files = {path.relative_to(followup).as_posix() for path in followup.rglob("*") if path.is_file()}
            paths = ["runs/followup/" + name for name in files]
            ignored = subprocess.check_output(
                ["git", "check-ignore", "--no-index", "--stdin"], cwd=REPO,
                input="\n".join(paths) + "\n", text=True,
            ).splitlines()
            visible = {path.removeprefix("runs/followup/") for path in set(paths) - set(ignored)}
            self.assertEqual(visible, shared)
            pulled = root / "pulled"
            for name in visible:
                (pulled / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(followup / name, pulled / name)
            output = root / "analysis"
            with redirect_stdout(StringIO()):
                analyze_results.main(pulled, output)
            summary = {r["run"]: r for r in read_rows(output / "summary.csv")}
            self.assertEqual(len(summary), 21)
            self.assertEqual(summary["densedepth-50k"], row)
            paired = read_rows(output / "paired_abs_rel.csv")
            self.assertEqual(len(paired), 24)
            for result in paired:
                difference = (float(summary[result["a"]]["abs_rel_mean"])
                              - float(summary[result["b"]]["abs_rel_mean"]))
                self.assertAlmostEqual(difference, float(result["a_minus_b"]), places=6)
                self.assertLessEqual(float(result["p_two_sided"]), float(result["p_holm"]))
