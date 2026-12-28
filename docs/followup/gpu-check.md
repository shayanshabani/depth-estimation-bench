# Repeating first-round runs to check the faulty GPU

## Why

GPU 1 on the Ubuntu machine produces wrong results now and then. In a repeat-step test on identical DenseDepth training steps, GPU 0 gave 0 wrong results in 5,380 steps and GPU 1 gave 4 wrong in 6,069 steps, one of them off by about 1e28. The kernel log shows Xid 13 and 43 ("Illegal Instruction Encoding") on that card, at the time of the FastDepth seed 44 crash. All five first-round failures ran on GPU 1.

The first-round runs that finished without a crash or NaN are therefore not proven clean. We repeated seed 42 of each model on other hardware and compared the test scores. This can only catch gross damage. It cannot prove that small errors were absent.

## What was run

Same code (commit `aa8bbfd`), same seed (42), same settings (15 epochs, batch 4, Adam 1e-4, AMP), on Kaggle with two Tesla T4s. Each model was trained from scratch and the best checkpoint was scored on the test set.

| Set | Models | Notebook | Wall time |
|---|---|---|---|
| Labeled | all five | one | about 15 min |
| 50K | GLPDepth, U-Net | one account | 4.8 h |
| 50K | diffusion, FastDepth | a second account | 2.5 h |

First-round seed 42 ran on GPU 1 for U-Net, FastDepth and GLPDepth (labeled), and for U-Net, FastDepth, GLPDepth and diffusion (50K). DenseDepth and diffusion (labeled) ran on GPU 0, so they act as controls.

## Results

AbsRel on the test set. "Std" is the standard deviation of the three first-round seeds.

**Labeled**

| Model | First-round GPU | Original | Repeat | Change in std |
|---|---|---|---|---|
| U-Net | 1 | 0.321 | 0.318 | 0.14 |
| FastDepth | 1 | 0.278 | 0.279 | 0.09 |
| GLPDepth | 1 | 0.1655 | 0.1685 | 1.43 |
| DenseDepth | 0 | 0.170 | 0.178 | 1.36 |
| Diffusion | 0 | 0.613 | 0.485 | 1.83 |

**50K**

| Model | First-round GPU | Original | Repeat | Change in std |
|---|---|---|---|---|
| U-Net | 1 | 0.248 | 0.247 | 0.27 |
| GLPDepth | 1 | 0.1272 | 0.1333 | 4.3 |
| FastDepth | 1 | 0.1647 | 0.1718 | 25 |
| Diffusion | 1 | 0.669 | 0.526 | 3.8 |

## Reading

- The two labeled controls on the healthy GPU 0 moved as much as the GPU 1 runs. A faulty card would not explain that.
- On 50K, GLPDepth and FastDepth are 4 to 5 percent worse on AbsRel in the repeat. Their three-seed std is tiny (0.0014 and 0.0003), which is why the change looks large in std units. The originals are the better runs, which is the opposite of what damage would do. Validation curves differ by at most 0.035 m.
- Diffusion is unstable from run to run. Its repeat is better, and its validation curves differ by up to 0.97 m.
- The model ranking does not change anywhere: GLPDepth, DenseDepth, FastDepth, U-Net, diffusion.

**Control on GPU 0.** To separate "T4 arithmetic" from "GPU 1 damage" we retrained FastDepth 50K seed 42 on GPU 0 (`runs/repeat-gpu0/`). It matches the first-round run exactly: AbsRel 0.1647, RMSE 0.6694, δ1 0.7634, and a validation curve difference of 0.000 m. The first-round run on GPU 1 was clean, and the gap in the T4 repeats comes from the T4.

## What this does and does not show

- The first-round seed 42 numbers for all models are consistent with clean runs. For FastDepth 50K it is an exact match on a healthy card.
- Seeds 43 and 44 were not repeated, and neither were GLPDepth, U-Net or diffusion on GPU 0. Small errors in those could remain.
- T4 numbers differ slightly from 2080 Ti numbers for the pretrained-encoder models. Do not mix them in one table. The T4 DenseDepth 50K retries (FPS about 121) already carry this caveat.

## Files

Kaggle outputs and comparison tables were not committed. Only the GPU 0 control is in the repo: `runs/repeat-gpu0/`.
