# Depth Estimation Benchmark

This is our Neural Networks course project on monocular depth estimation. Given a single RGB image, each model predicts a depth map in meters. We use NYU Depth V2 to compare a small U-Net baseline with CNN, transformer, and diffusion models.

[**Second round on the two RTX 2080s**](docs/followup/README.md) · [Experiment log](docs/experiment-log/README.md) · [Clean-depth diffusion on Colab](colab/README.md)

We found invalid training values in two DenseDepth runs on the larger set. The log explains why we are repeating them and what we are testing with diffusion.

## Setup on Ubuntu

We use Python 3.12 and two RTX 2080 cards (8 GB each) with an NVIDIA driver that supports CUDA 12.6. Run these commands from the repo folder. [PyTorch installation guide](https://pytorch.org/get-started/previous-versions/)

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

A frozen ImageNet-pretrained ResNet-50 supplies RGB features to a small denoising U-Net. By default, the network predicts noise and we use 10 DDIM steps for evaluation. The second round uses `--predict-depth` to predict clean depth directly. [DepthGen](https://arxiv.org/abs/2302.14816) · [DDP](https://arxiv.org/abs/2303.17559) · [DDIM](https://arxiv.org/abs/2010.02502)

```bash
python train_diffusion.py --device cuda --output runs/manual/diffusion
```

## Evaluation

Each run saves its training history and the checkpoint with the lowest validation MAE under `runs/`. Use the model's training script to evaluate that checkpoint on the 654 test images. For example, after the DenseDepth command above:

```bash
python train_densedepth.py --device cuda --evaluate runs/manual/densedepth/best.pt
```

The evaluator prints MAE, AbsRel, RMSE, log10 error, three delta accuracies, parameter counts, and inference speed (FPS). It also saves `test_metrics.csv`, per-image scores in `test_per_image.csv`, and five sample depth and error previews under `examples/` inside the run folder (diffusion runs add `_ddim<steps>` to those names). The [Ubuntu experiment guide](docs/ubuntu-experiments.md) covers the full benchmark and analysis. We keep the first round and the checked results from `runs/followup/` in Git. Checkpoints, raw predictions and unfinished runs stay on the training machine.
