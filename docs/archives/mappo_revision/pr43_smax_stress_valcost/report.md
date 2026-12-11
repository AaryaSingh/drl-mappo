# PR #4.3: SMAX validation-cost experiment

This report compares standard PPO, a validation-cost placebo that always retains the final epoch, and held-out G1 epoch selection.
The placebo and held-out G1 arms use the same training/validation rollout allocation. Final candidate outcomes are taken from the final checkpoint's paired complete-episode evaluation.

## Arm summary

| Arm | Paired seeds | Actual env steps/seed | Final complete discounted return | Win rate | Mean rejected updates | Mean epochs saved | Wall time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| standard | 5 | 512000 | 0.93107 | 0.49219 | 0.00 | 0.00 | 191.0 |
| validation_placebo | 5 | 512000 | 0.93772 | 0.47344 | 0.00 | 0.00 | 196.2 |
| heldout_g1 | 5 | 512000 | 0.92341 | 0.48203 | 36.00 | 374.40 | 197.5 |

## Paired differences

Intervals are percentile bootstrap intervals over paired training seeds (20,000 resamples). With this small number of seeds, treat them as descriptive uncertainty summaries.

| Treatment − control | Outcome | Mean difference | 95% CI |
|---|---|---:|---:|
| validation_placebo − standard | final_complete_disc_return | 0.00665029 | [-0.0609793, 0.0742799] |
| validation_placebo − standard | final_win_rate | -0.01875 | [-0.13125, 0.102344] |
| validation_placebo − standard | training_return_auc | -4952.44 | [-26241, 16714.6] |
| heldout_g1 − validation_placebo | final_complete_disc_return | -0.0143101 | [-0.0970909, 0.0530466] |
| heldout_g1 − validation_placebo | final_win_rate | 0.00859375 | [-0.108594, 0.105469] |
| heldout_g1 − validation_placebo | training_return_auc | 130006 | [62401.7, 182619] |
| heldout_g1 − standard | final_complete_disc_return | -0.0076598 | [-0.102756, 0.0961492] |
| heldout_g1 − standard | final_win_rate | -0.0101563 | [-0.159375, 0.153125] |
| heldout_g1 − standard | training_return_auc | 125054 | [46607.3, 189416] |

## Interpretation

Compare `heldout_g1` with `validation_placebo` to estimate the value of G1-based epoch choice at equal rollout and validation cost. Compare `validation_placebo` with `standard` to estimate the cost of reserving validation interactions. These are pilot-scale seed-level comparisons, not a definitive optimizer result.
