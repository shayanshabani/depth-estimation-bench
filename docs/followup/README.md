# Second round on the two RTX 2080s

These were our instructions for the second round. We finished the reruns on different hardware after finding a GPU fault. See the [experiment log](../experiment-log/README.md) for the results.

## 1. Update the existing checkout

From the repo folder on Ubuntu, run

```bash
git pull --ff-only
source .venv/bin/activate
nvidia-smi
```

If Git reports local changes that block the pull, keep them and send us the message. Both cards should be free before starting. The script uses the same packages and data as last time.

## 2. Start the four runs

```bash
python scripts/run_followup.py
```

Leave this terminal open. The script checks the two GPUs and the dataset splits, then runs one job per card.

| GPU | First run | Second run |
| --- | --- | --- |
| 0 | DenseDepth 50K, seed 43 | DenseDepth 50K, seed 42 |
| 1 | Diffusion on labeled data, seed 42 | DenseDepth 50K, seed 44 |

DenseDepth uses full precision for training and validation. After training finishes on both cards, the script tests the three DenseDepth checkpoints one at a time on GPU 1 using mixed precision. Please keep that card free for the FPS measurements.

For diffusion we only need validation results this time. The script compares the new model with the first seed 42 run in `pilot.txt`.

## 3. Check progress or restart

Each job has a log under `runs/followup/`. To watch the first DenseDepth run, open another terminal in the repo and run

```bash
tail -f runs/followup/densedepth-50k-seed43.log
```

If the machine restarts, activate the environment again and repeat step 2. Finished jobs are kept. An unfinished job moves to `runs/followup/incomplete/` and starts again from epoch 1.

If you see a non-finite value, a CUDA error or an out-of-memory message, send the job log and the terminal error before changing any settings. The other GPU may still be working.

## 4. Push the results to GitHub

Wait for `Results checked. Ready to push runs/followup/`. Then run these commands from the repo folder.

```bash
git add -- runs/followup/
git diff --cached --stat
```

Check that the staged changes only include the four logs and histories, DenseDepth test scores and previews, `checked_summary.csv`, `environment.txt` and `pilot.txt`. Keep the checkpoints on the machine. Git ignores them along with raw predictions, temporary files and incomplete runs.

If the list looks right, run

```bash
git commit -m "Add DenseDepth 50K retries and diffusion validation results"
git push
```

Let Shayan know when the push finishes so he can pull the results and run the analysis.
