# Running the experiments on Ubuntu

## 1. Set up the machine

Clone the repo from GitHub and open a terminal in `depth-estimation-bench`. Follow the [Ubuntu setup in the README](../README.md#setup-on-ubuntu), then check that PyTorch sees the GPU.

```bash
nvidia-smi
python -c "import torch; print(torch.cuda.get_device_name(0))"
```

The second command should print the RTX 2080. In a new terminal, run `source .venv/bin/activate` again from the repo folder.

## 2. Prepare the labeled split and check training

```bash
python scripts/prepare_nyu.py
```

The prepared split should have 714 training, 81 validation, and 654 test pairs. Run one epoch per model before starting the full experiments. These runs use their own folders so they won't overwrite experiment results.

```bash
python train_unet.py --device cuda --epochs 1 --output runs/smoke-unet
python train_densedepth.py --device cuda --epochs 1 --output runs/smoke-densedepth
python train_fastdepth.py --device cuda --epochs 1 --output runs/smoke-fastdepth
python train_glpdepth.py --device cuda --epochs 1 --output runs/smoke-glpdepth
python train_diffusion.py --device cuda --epochs 1 --output runs/smoke-diffusion
```

Each run should print finite training and validation errors and save a `best.pt`. If batch size 4 runs out of GPU memory, retry with `--batch-size 2` and a new output folder, such as `--output runs/smoke-glpdepth-bs2`. Use the same batch size in the runs you plan to compare.

## 3. Compare the models on labeled data

Use the five training commands in the [README](../README.md#models) for seed 42, which is the default. Once those runs finish, repeat with `--seed 43` and `--seed 44`. For example, these are the other two DenseDepth runs:

```bash
python train_densedepth.py --device cuda --seed 43
python train_densedepth.py --device cuda --seed 44
```

Test the best validation checkpoint from each run. The commands below score the five seed 42 checkpoints and save `test_metrics.csv`, `test_per_image.csv`, and `examples/` inside each run folder (`_ddim10` is added for diffusion).

```bash
python train_unet.py --device cuda --evaluate runs/unet-labeled-seed42/best.pt
python train_densedepth.py --device cuda --evaluate runs/densedepth-labeled-seed42/best.pt
python train_fastdepth.py --device cuda --evaluate runs/fastdepth-labeled-seed42/best.pt
python train_glpdepth.py --device cuda --evaluate runs/glpdepth-labeled-seed42/best.pt
python train_diffusion.py --device cuda --evaluate runs/diffusion-labeled-seed42/best.pt
```

For the other seeds, use the checkpoints in the `seed43` and `seed44` folders. If a training run is interrupted, use a fresh `--output` folder to start it again. The trainer saves the best weights for evaluation, but it does not resume training.

## 4. Compare with the larger training set

Download the [50K ZIP](https://www.kaggle.com/datasets/soumikrakshit/nyu-depth-v2) and leave about 20 GB free for the downloads and prepared data.

```bash
python scripts/prepare_nyu_50k.py --archive /path/to/nyu_depth_v2.zip
```

The script should keep 43,471 training pairs. Repeat the five models and three seeds from step 3 with `--train-set 50k`. The run folders use `50k` in place of `labeled`, and the test set is the same. Because these 15 runs take the bulk of the GPU time, you can run them all in one loop and leave the terminal open:

```bash
for seed in 42 43 44; do
  for model in unet densedepth fastdepth glpdepth diffusion; do
    python train_${model}.py --device cuda --train-set 50k --seed ${seed}
    python train_${model}.py --device cuda --evaluate runs/${model}-50k-seed${seed}/best.pt
  done
done
```

## 5. Compare encoder initialization and attention gates

Use the labeled split for these comparisons so the standard runs from step 3 can be reused. Start with the commands below for seed 42, then repeat for seeds 43 and 44.

```bash
python train_densedepth.py --device cuda --from-scratch
python train_fastdepth.py --device cuda --from-scratch
python train_glpdepth.py --device cuda --from-scratch

python train_densedepth.py --device cuda --attention-gates
python train_glpdepth.py --device cuda --attention-gates
```

The first three train with random encoder weights. The last two add the decoder gates from our proposal and keep the pretrained weights. The folders end in `-scratch` and `-gated`, respectively. Point the evaluation command at the corresponding checkpoint. For example:

```bash
python train_densedepth.py --device cuda --evaluate runs/densedepth-labeled-seed42-scratch/best.pt
python train_glpdepth.py --device cuda --evaluate runs/glpdepth-labeled-seed42-gated/best.pt
```

## 6. Compare DDIM sampling steps

The standard diffusion evaluations in steps 3 and 4 use 10 DDIM steps and save `test_metrics_ddim10.csv`. Evaluate those same checkpoints at 5, 20, and 50 steps so we can compare both accuracy and FPS across step counts. Keep the batch size and `--sample-seed 42` fixed so each evaluation starts from the same noise.

```bash
for split in labeled 50k; do
  for seed in 42 43 44; do
    for steps in 5 20 50; do
      python train_diffusion.py --device cuda \
        --evaluate runs/diffusion-${split}-seed${seed}/best.pt \
        --ddim-steps ${steps} --sample-seed 42
    done
  done
done
```

Each step count writes its own `test_metrics_ddim<steps>.csv`, `test_per_image_ddim<steps>.csv`, and `examples_ddim<steps>/` files without overwriting the 10-step results. If you used batch size 2 for the 10-step evaluation, add `--batch-size 2` here too.

## 7. Keep the results

Each folder under `runs/` now holds `best.pt`, `history.csv`, `test_metrics*.csv` (test errors, parameter counts, and FPS), `test_per_image*.csv` (all 654 per-image test scores for paired significance and effect-size checks), and `examples*/` (raw millimeter predictions alongside RGB, depth, and error previews). Once the runs finish, zip or tar `runs/` so we can plot the training curves and build the report tables and figures.
