# Kaggle runs: DenseDepth on 50K and clean-depth diffusion

20 December 2026

## Summary

- DenseDepth trained on the 50K set reaches a test AbsRel of 0.136 ± 0.005 over three seeds. All three runs finished 15 epochs with finite values.
- Diffusion that predicts clean depth lowers validation MAE from 1.442 m to 0.863 m compared with noise prediction. It improves on all three seeds.
- The diffusion result is validation only. We have not scored the new model on the test set.

## Setup

| Item | Value |
| --- | --- |
| Hardware | Kaggle, 2 × Tesla T4, one job per GPU (driver 580.178.04) |
| Software | Python 3.12.3, PyTorch 2.8.0 (CUDA 12.6), torchvision 0.23.0 |
| Code | DenseDepth and seed 42 diffusion at `b8b05d3`; diffusion seeds 43 and 44 at `6cde942` |
| Data | 43,471 pairs (50K) or 714 pairs (labeled) for training; 81 validation; 654 test |
| Training | 15 epochs, batch size 4, Adam, learning rate 0.0001 |
| Precision | DenseDepth: full precision for training and validation, mixed precision for testing. Diffusion: mixed precision |
| GPU time | 6.35 h of the weekly quota, including a short timing run |

**One exception:** DenseDepth seed 43 was trained on a local RTX 2080 Ti with the same settings. Kaggle only tested it.

## DenseDepth, 50K training set

Test results on 654 images. Each model is the checkpoint with the lowest validation MAE.

| Seed | Best epoch | Val MAE (m) | MAE (m) | AbsRel | RMSE (m) | log10 | δ1 | δ2 | δ3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 5 | 0.603 | 0.352 | 0.133 | 0.580 | 0.057 | 0.831 | 0.967 | 0.991 |
| 43 | 5 | 0.612 | 0.349 | 0.134 | 0.579 | 0.056 | 0.835 | 0.963 | 0.990 |
| 44 | 1 | 0.598 | 0.363 | 0.142 | 0.573 | 0.059 | 0.816 | 0.963 | 0.992 |
| **Mean** | | **0.604** | **0.355** | **0.136** | **0.577** | **0.058** | **0.827** | **0.964** | **0.991** |
| Std | | | 0.008 | 0.005 | 0.004 | 0.002 | 0.010 | 0.002 | 0.001 |

The model has 13.9 million parameters. Test speed was 110 to 130 FPS on a T4, so it should not be compared with speeds measured on other GPUs.

**Validation stops improving early.** Training MAE falls from about 0.32 m to 0.096 m, but the best validation epoch is 5, 5 and 1. The extra epochs mostly fit the training scenes.

## Diffusion, labeled training set

Lowest validation MAE in metres, with 10 DDIM steps. The epoch is in brackets. The noise-prediction runs are the original ones, trained locally.

| Seed | Predicts noise | Predicts clean depth |
| --- | --- | --- |
| 42 | 1.457 (12) | 0.860 (11) |
| 43 | 1.377 (14) | 0.899 (15) |
| 44 | 1.493 (10) | 0.830 (13) |
| **Mean ± std** | **1.442 ± 0.059** | **0.863 ± 0.035** |

The frozen ResNet-50, denoising network, noise schedule and DDIM steps are the same in both columns. The training target is what changed, so the prediction target explains much of the earlier weak result.

## Open items

- Test scores for the three clean-depth models, including 5, 10, 20 and 50 sampling steps.
- Clean-depth diffusion on the 50K set.
- Checkpoints are kept outside Git.
