# Depth Estimation Benchmark

Our Neural Networks course project compares models that predict depth from one RGB image. So far we have a small U-Net, DenseDepth with DenseNet-169, and a FastDepth variant with MobileNetV2 and a light decoder. DenseDepth and FastDepth start from ImageNet weights. [U-Net](https://arxiv.org/abs/1505.04597) · [DenseDepth](https://arxiv.org/abs/1812.11941) · [FastDepth](https://arxiv.org/abs/1903.03273)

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

Set `model` to `unet`, `densedepth`, or `fastdepth`. Set `train_set` to `50k` for the larger split.

```bash
model=fastdepth
train_set=labeled
seed=42

python "train_${model}.py" --device cuda --train-set "$train_set" --seed "$seed"
python "train_${model}.py" --device cuda --evaluate "runs/${model}-${train_set}-seed${seed}/best.pt"
```

The defaults are 15 epochs, Adam at `1e-4`, batch size 4, and FP16 on CUDA. If memory runs out, add `--batch-size 2`. DenseDepth adds depth-gradient and SSIM terms to the L1 loss. The first training run for each pretrained model downloads its encoder weights.

Each run saves `history.csv` and the checkpoint with the lowest validation MAE. Use a new `--output` folder to rerun the same setup, and pass that checkpoint path when testing. The test command prints MAE, RMSE, AbsRel, log10 error, and the three delta accuracies. Git ignores `data/` and `runs/`.
