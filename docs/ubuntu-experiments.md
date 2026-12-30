# Original Ubuntu experiments

These commands cover the first round and the DenseDepth reruns. The [combined results](../runs/colab/summary.csv) also include the later clean-depth experiments.

## Training and evaluation

Use the [Ubuntu setup](../README.md#setup-on-ubuntu) and prepare both [datasets](../README.md#dataset) first. From the repo folder, run

```bash
source .venv/bin/activate
nvidia-smi
bash scripts/run_experiments.sh
```

This runs 45 training jobs on two RTX 2080s, one job per card. The results go to `runs/reproduction/`. Repeating the command keeps finished jobs and restarts incomplete ones.

| Comparison | Training data | Models |
| --- | --- | --- |
| Standard models | Labeled and 50K | U-Net, DenseDepth, FastDepth, GLPDepth, diffusion |
| Random encoder weights | Labeled | DenseDepth, FastDepth, GLPDepth |
| Attention gates | Labeled | DenseDepth, GLPDepth |

We use seeds 42, 43 and 44 for every row. The full run uses the original noise target for diffusion. Since the first round, DenseDepth on 50K uses full precision for training and validation. The [experiment log](experiment-log/README.md) explains the change.

Once training finishes, GPU 1 tests the checkpoint with the lowest validation MAE from each run. Diffusion uses 5, 10, 20 and 50 DDIM steps with the same starting noise seed of 42. The 63 evaluations use mixed precision and batch size 4. FPS measures the forward pass, excluding data loading and file writes.

Each folder contains the training history, best weights, test metrics, per-image scores and example predictions. The three-seed averages and standard deviations are in `runs/reproduction/checked_summary.csv`.

## Analyzing the first round

To check the results already in Git, run

```bash
python scripts/analyze_results.py
```

This lists the two failed histories and leaves DenseDepth 50K out of `runs/analysis_original/`. The other 20 groups are complete.

## Adding the second round

To rebuild the 21 groups from the original models and the DenseDepth reruns, run

```bash
python scripts/analyze_results.py --retries runs/followup
```

The analysis uses all three new DenseDepth 50K seeds together with the other original runs. Check `runs/analysis/summary.csv` for the 21 groups and `runs/analysis/paired_abs_rel.csv` for the paired comparisons. The [Colab analysis](../runs/colab/main/analysis/) includes the later diffusion tests.
