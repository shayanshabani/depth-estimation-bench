# Depth Estimation Benchmark

Our Neural Networks course project compares models that predict depth from one RGB image. We have a small U-Net baseline, two CNN models, and GLPDepth as the first transformer model.

## Ubuntu setup

From the cloned repo on the RTX 2080 machine, use Python 3.12 and an NVIDIA driver that supports CUDA 12.6. [PyTorch install commands](https://pytorch.org/get-started/previous-versions/)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
```

## Prepare NYU Depth V2

```bash
python scripts/prepare_nyu.py
```

This downloads about 3 GB and prepares 714 training, 81 validation, and 654 test pairs. If you already have both `.mat` files, put them in `data/nyu_depth_v2/raw/` and add `--skip-download`. [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html)

For the larger run, first prepare the labeled data. Download the 50K ZIP (about 4.4 GB) and pass its path below. Leave about 20 GB free for both datasets and the prepared files. [Kaggle ZIP](https://www.kaggle.com/datasets/soumikrakshit/nyu-depth-v2)

```bash
python scripts/prepare_nyu_50k.py --archive /path/to/download.zip
```

The larger split keeps 43,471 frames from training scenes and uses the same labeled validation and test sets. All models take 320 × 240 RGB images and predict 160 × 120 depth maps. If you store data elsewhere, use the same `--root` for prep, training, and testing.

## Train and test

Pick a `model` from the subsections below. Set `train_set` to `50k` for the larger split.

```bash
model=fastdepth
train_set=labeled
seed=42

python "train_${model}.py" --device cuda --train-set "$train_set" --seed "$seed"
python "train_${model}.py" --device cuda --evaluate "runs/${model}-${train_set}-seed${seed}/best.pt"
```

The defaults are 15 epochs, Adam at `1e-4`, batch size 4, and FP16 on CUDA. If memory runs out, add `--batch-size 2`. The first training run for each pretrained model downloads its encoder weights.

Each run saves `history.csv` and the checkpoint with the lowest validation MAE. Use a new `--output` folder to rerun the same setup, and pass that checkpoint path when testing. The test command prints MAE, RMSE, AbsRel, log10 error, and the three delta accuracies. Git ignores `data/` and `runs/`.

### Small U-Net

Set `model=unet`. The small U-Net trains from scratch with L1 depth loss. [U-Net paper](https://arxiv.org/abs/1505.04597)

### DenseDepth

Set `model=densedepth`. It uses a pretrained DenseNet-169 and a narrower decoder. The training loss combines L1, depth gradients, and SSIM. [DenseDepth paper](https://arxiv.org/abs/1812.11941)

### FastDepth

Set `model=fastdepth`. This version uses a pretrained MobileNetV2 and a lightweight decoder with additive skip connections. It trains with L1 depth loss. [FastDepth paper](https://arxiv.org/abs/1903.03273)

### GLPDepth

Install the encoder package once in the same virtual environment.

```bash
python -m pip install segmentation-models-pytorch==0.5.0
```

Set `model=glpdepth`. We use the smaller ImageNet-pretrained MiT-B2 from our proposal, a selective fusion decoder, and SiLog depth loss. It uses the same training augmentations and validation split as the other models. [GLPDepth paper](https://arxiv.org/abs/2201.07436) · [MiT-B2 weights](https://huggingface.co/smp-hub/mit_b2.imagenet)
