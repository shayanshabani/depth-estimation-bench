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

**What we changed.** Training now stops on invalid losses or depth errors. We also check the validation scores, the training history and the test results. We leave the whole DenseDepth 50K group out of the first analysis because only one seed finished cleanly.

**What we want to check.** Mixed precision may have contributed to the failures. We will repeat all three seeds with full precision for training and validation. Seed 42 gives us a comparison with a successful run. We kept the batch size at 4, Adam at 0.0001 and the training length at 15 epochs. Test inference still uses mixed precision. Even if all three finish, that alone will not tell us exactly why the earlier runs failed.

**Status.** Waiting for the [second round](../followup/README.md). Use the three new runs together if they pass the checks.

### Diffusion

With 10 DDIM steps, mean test AbsRel was 0.534 on labeled data and 0.636 on the larger set. Going from 20 to 50 steps on the larger set only reduced AbsRel from 0.609 to 0.604, while speed fell from about 50 to 21 FPS.

The original model predicts noise. When very little depth information remains, a small error in the predicted noise can cause a large error in the recovered depth. We added `--predict-depth` to test whether learning the clean, normalized depth map directly helps. The frozen ResNet-50, denoising network, noise schedule and DDIM steps stay the same.

**Decision for the pilot.** Use labeled data, seed 42 and 10 DDIM steps. Compare the lowest validation MAE with the original 1.45664 m at epoch 12. If the new model improves on this, check the curve and repeat with seeds 43 and 44 before drawing conclusions. Keep the test set out of this decision. The two training losses have different targets, so their values cannot tell us which model is better.

**Status.** Waiting for the pilot. We have only checked the code on a tiny CPU example.

### Attention gates and pretraining

Pretraining reduced AbsRel for all three encoders across all three seeds. Gates increased DenseDepth's mean AbsRel from 0.171 to 0.185. On GLPDepth the mean fell from 0.165 to 0.163, but only seed 43 improved. We will show each seed when discussing that result. We haven't scheduled any extra gate experiments.

### How we compare scores

We report the mean and sample standard deviation across three seeds. For the paired AbsRel comparisons we average the three scores for each image, then compare the same images across models. A negative difference favors the first model.

We keep images from the same scene together. We use 10,000 scene bootstrap samples for 95% confidence intervals and 10,000 random sign flips by scene for two-sided tests. We adjust the p-values across the table with Holm's method. These checks describe variation across test scenes for the trained models. They cannot tell us how a new training seed would behave.

## Next entry

Record the commit and machine details, which runs finished, the best validation epochs and any failures. Add the measured changes and the decision about further diffusion runs. Keep the original results and the retries separate.
