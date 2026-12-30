# Clean-depth diffusion on Colab

The first four notebooks train clean-depth diffusion on the 50K split for seeds 42, 43 and 44, test it, measure speed on one L4 and prepare the files for review. The fifth tests the same models with 1 to 5 sampling steps. The [main results](../runs/colab/main/) and [short DDIM results](../runs/colab/short/) are already in the repo.

## Input files

The notebooks check the exact ZIP we used. From the repo root, run

```bash
python3 scripts/prepare_colab_input.py
```

Upload `data/depth-bench-0132ff4.zip` to `My Drive/depth-bench/input/`. The script uses [the original file list](input_files.csv) to package the code and earlier scores and checks the ZIP before saving. Use a clean checkout with the original line endings.

## Run order

| Notebook | Runtime | What it does |
| --- | --- | --- |
| `01_prepare_nyu.ipynb` | CPU | Downloads, prepares and checks both datasets, then saves them on Drive |
| `02_train_diffusion_50k.ipynb` | L4 | Smoke test, then 15 epochs per seed |
| `03_evaluate_and_benchmark.ipynb` | L4 | 12 test evaluations and the speed tables |
| `04_validate_and_export.ipynb` | CPU | Checks all 87 evaluations, makes tables and plots, builds `results_for_review.zip` |
| `05_ddim_1_to_4.ipynb` | L4 | Tests 1, 2, 3 and 4 DDIM steps, with 5 as a fresh control |

Upload the notebooks to Colab and run them in order. Use **Runtime > Run all** for notebooks 1, 3 and 4. For notebook 2, run through the smoke test first. Then choose the seeds, tick `START_FULL_TRAINING` and run the training cell. Let each notebook finish saving to Drive before disconnecting.

If Colab disconnects, open the same notebook and run it again from the top. Training continues after the last finished epoch. Do not train the same seed in two sessions at once.

## Short sampling (notebook 5)

Notebook 5 uses the code ZIP, `prepared_data/prepared.tar` and the original three trained runs on Drive. It checks the [checkpoint hashes and best epochs](../runs/colab/short/checkpoint_hashes.csv). The weights are outside Git. A new training run can produce different files and will then fail this check. Choose Runtime > Run all. It does not train anything.

The step count is chosen on the validation set and saved before the test starts. All five step counts are then tested and reported. New files go only into `depth-bench/ddim_1_to_4/`. The export is `results_ddim_1_to_4.zip` in that folder.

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
  results_for_review/    main results, also saved as results_for_review.zip
  ddim_1_to_4/           short DDIM results and ZIP
```

Old checkpoints are optional. For trained-weight timings of the older models, add `input/old_checkpoints/<run name>/best.pt`, for example `densedepth-50k-seed42`. Without them, the architecture-only table still covers every model.

## Differences from the repo command

- Data workers restart at every epoch, so that a run can resume with the same random numbers. Epoch 1 matches `train_diffusion.py`. Later epochs use a different random order.
- Colab's own PyTorch is kept. The versions are saved with the results.

## Reading the results

- Use the [L4 benchmark](../runs/colab/main/l4_benchmark/) for speed across models and [short DDIM timings](../runs/colab/short/benchmark/l4_timing_summary.csv) for 1–5 steps. The original test files include FPS from several GPUs.
- Noise diffusion and clean-depth diffusion were trained on different GPUs. When we repeated noise diffusion on a T4, seed 42 changed from 0.669 to 0.526 test AbsRel on the 50K split. See the [GPU check](../docs/followup/gpu-check.md).
- The original 24 paired comparisons keep their own table. The table with all 42 adjusts over more tests, so the adjusted p-values can differ.
