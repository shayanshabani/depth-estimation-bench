# Clean-depth diffusion on Colab

The first four notebooks train clean-depth diffusion on the 50K split for seeds 42, 43 and 44, test it, measure speed on one L4 and prepare the files for review. The fifth tests the same models with 1 to 5 sampling steps. All helper code is inside the notebooks. They use the code from `depth-bench-0132ff4.zip`, so nothing has to be on GitHub.

## Run order

| Notebook | Runtime | What it does |
| --- | --- | --- |
| `01_prepare_nyu.ipynb` | CPU | Downloads, prepares and checks both datasets, then saves them on Drive |
| `02_train_diffusion_50k.ipynb` | L4 | Smoke test, then 15 epochs per seed |
| `03_evaluate_and_benchmark.ipynb` | L4 | 12 test evaluations and the speed tables |
| `04_validate_and_export.ipynb` | CPU | Checks all 87 evaluations, makes tables and plots, builds `results_for_review.zip` |
| `05_ddim_1_to_4.ipynb` | L4 | Tests 1, 2, 3 and 4 DDIM steps, with 5 as a fresh control |

1. In Google Drive, check that this exact file exists: `My Drive/depth-bench/input/depth-bench-0132ff4.zip`.
2. Upload the notebooks to Colab with File > Upload notebook.
3. Notebooks 1, 3 and 4: Runtime > Run all.
4. Notebook 2: run the cells down to the smoke test. Then choose the seeds, tick `START_FULL_TRAINING` and run that cell.
5. After each notebook, let the last cell finish. Then choose Runtime > Disconnect and delete runtime.
6. Send back `My Drive/depth-bench/results_for_review.zip`.

If Colab disconnects, open the same notebook and run it again from the top. Training continues after the last finished epoch. Do not train the same seed in two sessions at once.

## Short sampling (notebook 5)

Notebook 5 needs the code ZIP, `prepared_data/prepared.tar` and the three trained runs, all already on Drive. Choose Runtime > Run all. It does not train anything.

The step count is chosen on the validation set and saved before the test starts. All five step counts are then tested and reported. New files go only into `depth-bench/ddim_1_to_4/`. Send back `results_ddim_1_to_4.zip` from that folder.

## Drive space

The prepared images take roughly 4 to 6 GB (estimated from two real image pairs), and the three training runs about 1 GB. Notebook 1 prints the exact size before saving. Replaced checkpoints may go to the Drive trash and still count as used space, so empty the trash if Drive fills up.

Notebook 1 downloads the 4.4 GB Kaggle ZIP straight to Colab, so it does not need to be on Drive. If a download fails, put the file in `depth-bench/input/` under one of these names and run the notebook again:

- `nyu_data.zip` from [Kaggle](https://www.kaggle.com/datasets/soumikrakshit/nyu-depth-v2)
- `splits.mat` from [NYU](https://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat)
- `nyu_depth_v2_labeled.mat` from [NYU](https://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat)

## What ends up on Drive

```text
depth-bench/
  input/                 code ZIP, optional manual downloads, optional old_checkpoints/
  prepared_data/         prepared images
  runs/                  diffusion-50k-seed42-x0/ and seeds 43 and 44, with checkpoints
  benchmark/             L4 timing tables
  analysis/              summary and paired comparisons
  results_for_review/    the small folder to send, also saved as a ZIP
```

Old checkpoints are optional. For trained-weight timings of the older models, add `input/old_checkpoints/<run name>/best.pt`, for example `densedepth-50k-seed42`. Without them, the architecture-only table still covers every model.

## Differences from the repo command

- Data workers restart at every epoch, so that a run can resume with the same random numbers. Epoch 1 matches `train_diffusion.py`. Later epochs use a different random order.
- Colab's own PyTorch is kept. The versions are saved with the results.

## Reading the results

- FPS in the summary tables comes from different GPUs. Compare speed only with the tables in `benchmark/`.
- Noise diffusion and clean-depth diffusion were trained on different GPUs. When we repeated noise diffusion on a T4, seed 42 changed from 0.669 to 0.526 test AbsRel on the 50K split. See the [GPU check](../docs/followup/gpu-check.md).
- The original 24 paired comparisons keep their own table. The table with all 42 adjusts over more tests, so its adjusted p-values are larger.
