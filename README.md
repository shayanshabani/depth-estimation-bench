# Depth Estimation Benchmark

Our Neural Networks course project compares models that predict depth from one RGB image. We have a small U-Net baseline, two CNN models, a transformer model, and a conditional diffusion model.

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


### Conditional diffusion

Set `model=diffusion`. A frozen ImageNet-pretrained ResNet-50 supplies RGB features to a small U-Net. The U-Net learns to predict noise on valid depth pixels. At test time it starts from random noise and uses DDIM to produce depth. The ResNet runs once per batch. [DepthGen](https://arxiv.org/abs/2302.14816) · [DDP](https://arxiv.org/abs/2303.17559) · [DDIM](https://arxiv.org/abs/2010.02502)

The shared commands use 10 DDIM steps for validation and testing. To compare with 20 steps, test the same checkpoint with the same batch size.

```bash
python "train_${model}.py" --device cuda --evaluate "runs/${model}-${train_set}-seed${seed}/best.pt" --ddim-steps 20
```

Use `--sample-seed` to try a different starting noise. The default is 42. In `history.csv`, `train_mae` comes from the denoised training pairs and `val_mae` comes from DDIM samples.

## Compare attention gates

Add `--attention-gates` during training to gate the decoder skip features. The flag works with all five models. In diffusion it gates the denoising U-Net skips. DenseDepth and GLPDepth are the two comparisons in our proposal. [Attention U-Net paper](https://arxiv.org/abs/1804.03999)

First run the shared commands without the flag. Then keep the same model, split, seed, and batch size and run the gated version.

```bash
python "train_${model}.py" --device cuda --train-set "$train_set" --seed "$seed" --attention-gates
python "train_${model}.py" --device cuda --evaluate "runs/${model}-${train_set}-seed${seed}-gated/best.pt"
```

Evaluation picks the variant from the checkpoint. For diffusion, also keep the DDIM step count and sampling seed the same across the two runs.

## Compare encoder initialization

DenseDepth, FastDepth, and GLPDepth use ImageNet encoder weights by default. Add `--from-scratch` to start the encoder with random weights. Both runs train the encoder and decoder. Keep the split, seed, batch size, and attention setting the same for the comparison.

```bash
model=densedepth   # or fastdepth or glpdepth
train_set=labeled  # or 50k
seed=42

python "train_${model}.py" --device cuda --train-set "$train_set" --seed "$seed"
python "train_${model}.py" --device cuda --train-set "$train_set" --seed "$seed" --from-scratch

python "train_${model}.py" --device cuda --evaluate "runs/${model}-${train_set}-seed${seed}/best.pt"
python "train_${model}.py" --device cuda --evaluate "runs/${model}-${train_set}-seed${seed}-scratch/best.pt"
```

For a gated comparison, add `--attention-gates` to both training commands and append `-gated` to both run folder names when testing.
