# Depth Estimation Benchmark

This is our Neural Networks course project on monocular depth estimation. Given a single RGB image, each model predicts a depth map in meters. We use NYU Depth V2 to compare a small U-Net baseline with CNN, transformer, and diffusion models.

[Proposal](preliminary_report/preliminary_report.pdf) · [Experiment log](docs/experiment-log/README.md) · [Colab notebooks](colab/README.md) · [All results](runs/colab/summary.csv)

## Results

GLPDepth gave us the lowest average relative error on the larger training set. FastDepth was the fastest of the three models with pretrained CNN or transformer encoders in our [L4 speed test](runs/colab/main/l4_benchmark/l4_timing_architecture.csv).

We used the same 654 test images for both training sets. Each row shows the mean over seeds 42, 43 and 44. Lower AbsRel and RMSE are better. Higher δ1 means more pixels were within a factor of 1.25 of the true depth.

| Model | Labeled AbsRel | 50K AbsRel ± SD | 50K RMSE (m) | 50K δ1 |
| --- | ---: | ---: | ---: | ---: |
| Small U-Net | 0.3388 | 0.2459 ± 0.0037 | 0.8581 | 60.45% |
| DenseDepth | 0.1706 | 0.1364 ± 0.0051 | 0.5773 | 82.73% |
| FastDepth | 0.2760 | 0.1649 ± 0.0003 | 0.6680 | 76.40% |
| GLPDepth | 0.1654 | **0.1271 ± 0.0014** | **0.5542** | **84.61%** |
| Diffusion, noise target | 0.5345 | 0.6358 ± 0.0371 | 1.8933 | 23.65% |
| Diffusion, clean depth target | 0.2599 | 0.1874 ± 0.0063 | 0.7025 | 70.39% |

We kept 10 DDIM steps for both diffusion models in this comparison. We used the three full precision DenseDepth reruns for 50K after two original runs failed. We also found a fault on one of the original GPUs, so the size of the improvement from changing the diffusion target is uncertain. The [GPU checks](docs/followup/gpu-check.md) explain what we repeated.

[Example predictions on 50K](runs/colab/main/plots/predictions_50k_413.png) · [Scores for each seed](runs/colab/evaluations.csv) · [Paired comparisons](runs/colab/main/analysis/paired_abs_rel_all_42.csv)

### How many DDIM steps do we need?

Five steps gave the best clean-depth result in our first test of 5, 10, 20 and 50 steps. We then tried shorter runs with the same three 50K checkpoints. We picked **two steps** on the [validation set](runs/colab/short/validation/validation_summary.csv) before testing the new settings.

| Steps | Test AbsRel | Images/s on L4 |
| ---: | ---: | ---: |
| 1 | 0.18478 | 317.7 |
| 2 | **0.17978** | 228.5 |
| 3 | 0.18199 | 184.5 |
| 4 | 0.18390 | 157.2 |
| 5 | 0.18419 | 132.0 |

Two steps gave 2.4% lower AbsRel than five and processed 1.73 times as many images per second. We [timed the seed 42 checkpoint](runs/colab/short/benchmark/l4_timing_summary.csv) with batches of four and FP16. The earlier speed test across architectures used random weights. The FPS values in individual test files come from several GPUs.

[Speed and accuracy plot](runs/colab/short/plots/speed_and_accuracy.png) · [Same image at each step count](runs/colab/short/plots/example_seed42_413.png)

### Rebuild the tables

From the repo root, run this with Python 3.12. It needs no GPU, dataset or ZIP files.

```bash
python3 scripts/merge_colab_results.py
```

This checks both exports and rebuilds [summary.csv](runs/colab/summary.csv) and [evaluations.csv](runs/colab/evaluations.csv). The [main export](runs/colab/main/) has 87 evaluations. The [short DDIM experiment](runs/colab/short/) adds 12. The three five-step repeats matched exactly, so we count them once. That gives us 33 settings and 99 test evaluations. We kept the older summaries under `runs/` for reference.

## Setup on Ubuntu

We ran the first experiments on Ubuntu with Python 3.12 and CUDA 12.6. A single training job fits on an 8 GB RTX 2080. For the 50K clean-depth runs on an L4, see the [Colab guide](colab/README.md). Run these commands from the repo folder. [PyTorch installation guide](https://pytorch.org/get-started/previous-versions/)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install segmentation-models-pytorch==0.5.0
```

Install `segmentation-models-pytorch` after PyTorch so `pip` keeps the CUDA 12.6 build.

## Dataset

```bash
python scripts/prepare_nyu.py
```

This downloads the labeled NYU Depth V2 set, about 3 GB. We hold out entire scenes from the official training split, which gives us 714 training pairs, 81 validation pairs, and 654 test pairs. Each model gets a 320 × 240 RGB image and predicts a 160 × 120 depth map. [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html)

For the larger training set, download the 50K ZIP and save it as `data/nyu_depth_v2/raw/nyu_data.zip`. Scene filtering leaves 43,471 training pairs. Both training sets use the same labeled validation and test images. [50K archive](https://www.kaggle.com/datasets/soumikrakshit/nyu-depth-v2)

```bash
python scripts/prepare_nyu_50k.py --archive data/nyu_depth_v2/raw/nyu_data.zip
```

## Models

The commands below use the labeled training set and write to new folders under `runs/manual/`. By default, training runs for 15 epochs with Adam, a learning rate of 0.0001, batch size 4, and mixed precision on CUDA. The first run of each pretrained model downloads its encoder weights.

### Small U-Net

Our baseline is a small U-Net trained from scratch with L1 depth loss. [U-Net paper](https://arxiv.org/abs/1505.04597)

```bash
python train_unet.py --device cuda --output runs/manual/unet
```

### DenseDepth

We use an ImageNet-pretrained DenseNet-169 with a smaller decoder. The loss combines L1, depth gradients, and SSIM. [DenseDepth paper](https://arxiv.org/abs/1812.11941)

```bash
python train_densedepth.py --device cuda --output runs/manual/densedepth
```

### FastDepth

Our FastDepth variant uses an ImageNet-pretrained MobileNetV2 and a lightweight decoder with additive skip connections. [FastDepth paper](https://arxiv.org/abs/1903.03273)

```bash
python train_fastdepth.py --device cuda --output runs/manual/fastdepth
```

### GLPDepth

We use the smaller ImageNet-pretrained MiT-B2 encoder from our proposal, a selective fusion decoder, and SiLog loss. [GLPDepth paper](https://arxiv.org/abs/2201.07436)

```bash
python train_glpdepth.py --device cuda --output runs/manual/glpdepth
```

### Conditional diffusion

A frozen ImageNet-pretrained ResNet-50 supplies RGB features to a small denoising U-Net. By default, the network predicts noise and we use 10 DDIM steps for evaluation. We also used `--predict-depth` to predict clean depth directly. [DepthGen](https://arxiv.org/abs/2302.14816) · [DDP](https://arxiv.org/abs/2303.17559) · [DDIM](https://arxiv.org/abs/2010.02502)

```bash
python train_diffusion.py --device cuda --output runs/manual/diffusion
```

## Evaluation

Each run saves its training history and the checkpoint with the lowest validation MAE under `runs/`. Use the model's training script to evaluate that checkpoint on the 654 test images. For example, after the DenseDepth command above:

```bash
python train_densedepth.py --device cuda --evaluate runs/manual/densedepth/best.pt
```

To try the shorter sampler on a new clean-depth run, use

```bash
python train_diffusion.py --device cuda --predict-depth --output runs/manual/clean-depth
python train_diffusion.py --device cuda --evaluate runs/manual/clean-depth/best.pt --ddim-steps 2
```

Each evaluation saves test metrics, per-image scores and five previews in the run folder. Model weights and datasets stay local.

## Other experiments

- Add `--train-set 50k` for the larger training set. We also used `--no-amp` during DenseDepth 50K training and validation.
- We trained DenseDepth, FastDepth and GLPDepth with `--from-scratch` on the labeled set to check how much pretraining helped.
- We tried `--attention-gates` on labeled DenseDepth and GLPDepth. The [experiment log](docs/experiment-log/README.md) covers the results by seed.

The [Ubuntu guide](docs/ubuntu-experiments.md) covers the original batch runs. Use a separate checkout for those runs so the saved results stay intact.
