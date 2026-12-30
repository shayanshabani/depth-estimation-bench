# Experiment log

## 18 December 2026 — First results

We ran five models on NYU Depth V2 with seeds 42, 43 and 44. The labeled split had 714 training pairs and 81 validation pairs. After removing held-out scenes, the larger set had 43,471 training pairs. All 63 evaluations used the same 654 test images from 215 scenes.

We checked the per-image scores against the [original summary](../../runs/summary.csv). The averages were correct, but two training histories had invalid values. We kept the first round as it was so we can trace the results back to commit `0f29399`.

### DenseDepth on the larger set

| Seed | First epoch with NaN | Best valid epoch |
| --- | --- | --- |
| 42 | None | 10 |
| 43 | 4 | 1 |
| 44 | 3 | 2 |

Training kept going after the loss became NaN. The script counted 15 rows and marked both runs complete. Evaluation used earlier checkpoints, which explains why the test scores looked fine.

We changed the training code to stop on invalid values and added checks for the histories and test scores. We left the whole group out of the first analysis and decided to rerun all three seeds in full precision. That gave us a consistent set of runs, including a repeat of seed 42.

### Pretraining and attention gates

On labeled data we compared random and ImageNet weights. Pretraining lowered test AbsRel for all three seeds in all three models. The mean went from 0.2814 to 0.1706 for DenseDepth, 0.3397 to 0.2760 for FastDepth and 0.3296 to 0.1654 for GLPDepth.

We also tried attention gates on the pretrained DenseDepth and GLPDepth models.

| Labeled test AbsRel | Seed 42 | Seed 43 | Seed 44 | Mean |
| --- | ---: | ---: | ---: | ---: |
| DenseDepth | 0.1702 | 0.1653 | 0.1762 | 0.1706 |
| DenseDepth with gates | 0.1719 | 0.2048 | 0.1794 | 0.1854 |
| GLPDepth | 0.1655 | 0.1632 | 0.1674 | 0.1654 |
| GLPDepth with gates | 0.1670 | 0.1532 | 0.1687 | 0.1630 |

The gates made DenseDepth worse on all three seeds. GLPDepth's average improved, but the whole gain came from seed 43. We kept the standard models for the larger set.

### Why we changed diffusion

At 10 DDIM steps the noise model got 0.5345 AbsRel on labeled data and 0.6358 on 50K. Even 50 steps only brought the 50K error down to 0.6043. When the input is mostly noise, a small error in the predicted noise can turn into a large depth error. We decided to try predicting the clean, normalized depth map (`x0`) directly. We kept the frozen ResNet-50, denoising U-Net and noise schedule.

## 19–20 December — Reruns and GPU checks

DenseDepth seed 44 failed again in full precision. The gradient norm was invalid in the first epoch. When we repeated identical training steps, GPU 1 gave four wrong results in 6,069 steps. GPU 0 gave none in 5,380. We couldn't attribute the failures to mixed precision alone.

We repeated seed 42 on other hardware to see how much the original results might have changed. Noise diffusion on 50K was especially sensitive. Its test AbsRel changed from 0.669 to 0.526 on a T4. These [GPU checks](../followup/gpu-check.md) cover one seed and can't rule out errors in the other runs.

All three replacement DenseDepth runs finished 15 epochs in full precision. Seeds 42 and 44 trained on a T4 and seed 43 on a local RTX 2080 Ti. We tested all three on a T4 with mixed precision. The best epochs were 5, 5 and 1. We used these three runs together in the [corrected results](../../runs/analysis/summary.csv). Mean test AbsRel was 0.1364.

We started the clean-depth pilot on labeled data with seed 42. We used validation MAE to compare the models because their training losses measure different things. The pilot improved on the noise model, so we repeated it with seeds 43 and 44. Mean best validation MAE fell from 1.442 m to 0.863 m. The [Kaggle notes](../followup/kaggle-report.md) cover training. We later tested these checkpoints at 5, 10, 20 and 50 steps. At 10 steps mean test AbsRel was 0.2599. We have the labeled clean-depth scores but no saved previews for those runs.

## 29–30 December — Clean depth on 50K

We trained the same clean-depth model on a Colab L4. We used 15 epochs, Adam at 0.0001 and batches of four. We chose the checkpoint with the lowest validation MAE for each seed.

| Seed | Best epoch | Test AbsRel at 10 steps |
| --- | ---: | ---: |
| 42 | 11 | 0.1938 |
| 43 | 8 | 0.1874 |
| 44 | 13 | 0.1811 |

Mean test AbsRel fell from 0.6358 for noise prediction to 0.1874 for clean depth. The training GPU changed and the Colab loader restarted its workers each epoch, which changed the data order. We can't say how much of the difference came from the target alone. GLPDepth still had the lowest error at 0.1271.

The [first Colab export](../../runs/colab/main/validation_checklist.csv) reproduced the 21 earlier groups and added eight clean-depth settings. For speed, we timed all architectures with random weights on the same L4. We only had the trained 50K clean-depth checkpoint for the [trained model timings](../../runs/colab/main/l4_benchmark/l4_timing_checkpoints.csv).

## 30 December — Trying fewer DDIM steps

For clean depth on 50K, test AbsRel went from 0.1842 at five steps to 0.1916 at 50. Since five was the smallest count we had tried, we tested one through four as a follow-up. We kept the same [three checkpoints](../../runs/colab/short/checkpoint_hashes.csv), used sampling seed 42 and repeated five steps as a check.

We ranked all five settings by mean validation AbsRel. [Two steps won](../../runs/colab/short/validation/validation_ranking.csv) at 0.23274. We saved that choice before running the new tests. The five-step per-image results matched the earlier files exactly for all three seeds.

Two steps beat five on all three seeds. Mean test AbsRel fell from 0.18419 to 0.17978. The [paired difference](../../runs/colab/short/analysis/paired_abs_rel_vs_5_steps.csv) was −0.00441 with a 95% scene bootstrap interval of −0.00567 to −0.00312. The adjusted p-value was 0.0004. On the L4 we measured 228.5 images/s at two steps and 132.0 at five. One step was fastest at 317.7 images/s, but its error rose to 0.18478.

We kept 10 steps in the main model comparison and reported the shorter sampler separately. The [combined table](../../runs/colab/summary.csv) counts the five-step control once, giving 33 settings with three seeds each.

## How we compare scores

We report the mean and sample standard deviation over the three training seeds. For paired AbsRel comparisons we first average each image's scores over seeds. Then we subtract the second model's score from the first on the same image. A negative difference favors the first model.

We kept images from the same scene together for 10,000 bootstrap samples and 10,000 random sign flips. We used Holm's method for the [42 main comparisons](../../runs/colab/main/analysis/paired_abs_rel_all_42.csv) and separately for the four short DDIM comparisons. We kept the [original 24 comparisons](../../runs/colab/main/analysis/paired_abs_rel_original_24.csv) with their earlier adjustment. These intervals and tests describe variation across scenes for the models we trained. They don't tell us how a new training seed would behave.
