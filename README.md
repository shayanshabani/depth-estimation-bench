# Depth Estimation Benchmark

This is our Neural Networks course project. We want to compare CNN, transformer, and diffusion models for predicting depth from one RGB image. We also plan to test attention gates in the CNN and transformer models.

## Current State

We can download and prepare the labeled part of NYU Depth V2. It has 795 pairs in the official training split and 654 in the test split. We hold out whole scenes from the 795 training pairs for validation, aiming for 10% of the pairs. The split uses a fixed seed so every model can use the same data.

The 50K training frames and the models will come later.

## Prepare the data

From the repo folder, run these commands with Python 3.12. The download is about 3 GB. Leave a few extra GB free for the prepared files.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/prepare_nyu.py
```

On Windows PowerShell, use `py -3.12 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` for the first two lines.

The script saves downloads in `data/nyu_depth_v2/raw/` and writes the image pairs and `train.csv`, `val.csv`, and `test.csv` in `data/nyu_depth_v2/prepared/`. The CSV paths are relative to `prepared/`.

If you already have `nyu_depth_v2_labeled.mat` and `splits.mat`, put them in `data/nyu_depth_v2/raw/` and run `python scripts/prepare_nyu.py --skip-download`. Use `--root /path/to/nyu_depth_v2` if you want to store the data on another folder.

We resize the full frames and save RGB images as 320 × 240 PNGs and depth maps as 160 × 120 16-bit PNGs. Depth is stored in millimeters, so divide by 1000 to get meters. Zero marks pixels with missing depth or depth outside our 0–10 m range. We will apply random flips and color changes during training.

Data prep runs on the CPU and processes one pair at a time. On the RTX 2080 (8 GB), we plan to start training with batch size 4 and mixed precision.

For the dataset, cite Silberman et al., *Indoor Segmentation and Support Inference from RGBD Images* (ECCV 2012). [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html)
