# Depth Estimation Benchmark

This is our Neural Networks course project. We want to compare CNN, transformer, and diffusion models for predicting depth from one RGB image. We also plan to test attention gates in the CNN and transformer models.

## Current State

We can download and prepare the labeled part of NYU Depth V2. It has 795 pairs in the official training split and 654 in the test split. We hold out whole scenes from the 795 training pairs for validation, aiming for 10% of the pairs. The split uses a fixed seed so every model can use the same data.

We can also prepare the 50K frame archive for the larger training run. We have a small U-Net trained from scratch and a DenseDepth model with a pretrained encoder. [U-Net paper](https://arxiv.org/abs/1505.04597)

## Prepare the labeled data

From the repo folder, run these commands with Python 3.12. The download is about 3 GB. Leave a few extra GB free for the prepared files.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/prepare_nyu.py
```

On Windows PowerShell, use `py -3.12 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` for the first two lines.

The script saves downloads in `data/nyu_depth_v2/raw/` and writes the image pairs and `train.csv`, `val.csv`, and `test.csv` in `data/nyu_depth_v2/prepared/`. The CSV paths are relative to `prepared/`.

If you already have `nyu_depth_v2_labeled.mat` and `splits.mat`, put them in `data/nyu_depth_v2/raw/` and run `python scripts/prepare_nyu.py --skip-download`. Use `--root /path/to/nyu_depth_v2` if you want to store the data in another folder.

We resize the full frames and save RGB images as 320 × 240 PNGs and depth maps as 160 × 120 16-bit PNGs. Depth is stored in millimeters, so divide by 1000 to get meters. Zero marks pixels with missing depth or depth outside our 0–10 m range. The PyTorch loader reads a pair on demand and converts the depth back to meters. During training it flips both images together and changes the RGB brightness, contrast, and color.

## Prepare the 50K training frames

1. Run the labeled data script first. The 50K script uses its scene lists to keep the same validation and test sets in both runs.
2. Download the ZIP (about 4.4 GB) from [Kaggle](https://www.kaggle.com/datasets/soumikrakshit/nyu-depth-v2). You can also use `nyu_data.zip` from the [DenseDepth data section](https://github.com/ialhashim/DenseDepth#data). Keep the file as a ZIP.
3. Put the ZIP at `data/nyu_depth_v2/raw/nyu_data.zip`, then run:

```bash
python scripts/prepare_nyu_50k.py
```

Use `--archive /path/to/download.zip` if the ZIP is elsewhere or has a different name. If you used `--root` for the labeled data, pass the same `--root` here.

The archive lists 50,688 pairs. After matching recordings to rooms, we keep 43,471 pairs from the labeled training scenes. That leaves out recordings from validation and test rooms and rooms we cannot match. For both runs, use `prepared/val.csv` and `prepared/test.csv` for validation and testing.

The script reads one pair at a time from the ZIP and writes the same image sizes and depth units as the labeled script. The 8-bit depth in this archive has steps of about 4 cm. Saving it in millimeters keeps the units consistent across runs. The result is in `data/nyu_depth_v2/prepared_50k/`, with paths in `train.csv` relative to that folder.

Keep about 20 GB free for both datasets and the prepared files. Git ignores the whole `data/` folder. The 50K subset comes from Alhashim and Wonka (2018). [DenseDepth paper](https://arxiv.org/abs/1812.11941)

## Train the small U-Net

Activate the same virtual environment you used for data prep. On the RTX 2080 machine (Linux or Windows), install the PyTorch CUDA build below with an up-to-date NVIDIA driver. [PyTorch install commands](https://pytorch.org/get-started/previous-versions/)

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
python train_unet.py --device cuda
```

This trains on the labeled split with batch size 4, FP16 mixed precision, and Adam at a learning rate of 0.0001 for 15 epochs. The U-Net takes a 320 × 240 RGB image and predicts depth at 160 × 120. The loss is mean absolute error in meters over pixels with valid depth. If GPU memory runs out, try `--batch-size 2`.

To train on the larger split, prepare the 50K data and run `python train_unet.py --device cuda --train-set 50k`. Both runs use the same labeled validation set. If the data is on another drive, pass the same `--root` as in the prep commands.

Each run saves a `history.csv` and the checkpoint with the lowest validation MAE under `runs/`, which Git ignores. The default labeled run goes to `runs/unet-labeled-seed42/`. Use `--output runs/my-run` to start another run in a new folder, or `--seed` to change the seed.

When the run is finished, score the best checkpoint on the 654 test images.

```bash
python train_unet.py --device cuda --evaluate runs/unet-labeled-seed42/best.pt
```

The script prints MAE and RMSE in meters, AbsRel, log10 error, and the three delta accuracies as fractions. The scores use all valid pixels across the split. Use the matching checkpoint path for the 50K run.

## Train DenseDepth

Use the same prepared NYU data and the same virtual environment. DenseDepth uses a DenseNet-169 encoder from torchvision and a smaller skip decoder to save memory. It keeps the 320 × 240 RGB input and the 160 × 120 depth output, with ImageNet color normalization before the encoder. [DenseDepth paper](https://arxiv.org/abs/1812.11941)

On the RTX 2080 machine, install the matching torchvision build and start training.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
python train_densedepth.py --device cuda
```

The first training run downloads about 55 MB of ImageNet weights. We fine-tune the whole network and start with batch size 4 and FP16 mixed precision. Try `--batch-size 2` if you run out of GPU memory.

The training loss combines L1 depth error, an error on depth changes between neighboring pixels, and SSIM, which compares small patches. All three terms use depth scaled to 0–1 and skip missing depth where they apply. We still pick the best checkpoint by validation MAE in meters, just like the U-Net.

Use `--train-set 50k` for the larger training set or `--root` if you prepared the data elsewhere. The default labeled run saves its history and best checkpoint to `runs/densedepth-labeled-seed42/`. Score it on the same labeled test split as the U-Net.

```bash
python train_densedepth.py --device cuda --evaluate runs/densedepth-labeled-seed42/best.pt
```

For the dataset, cite Silberman et al., *Indoor Segmentation and Support Inference from RGBD Images* (ECCV 2012). [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html)
