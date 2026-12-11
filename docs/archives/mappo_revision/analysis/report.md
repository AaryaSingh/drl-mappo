# PR #4.3: SMAX validation-cost experiment

This report compares standard PPO, a validation-cost placebo that always retains the final epoch, and held-out G1 epoch selection.
The placebo and held-out G1 arms use the same training/validation rollout allocation. Final candidate outcomes are taken from the final checkpoint's paired complete-episode evaluation.

## Arm summary

| Arm | Paired seeds | Actual env steps/seed | Final complete discounted return | Win rate | Mean rejected updates | Mean epochs saved | Wall time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| standard | 5 | 512000 | 1.27219 | 0.92969 | 0.00 | 0.00 | 193.9 |
| validation_placebo | 5 | 512000 | 1.26922 | 0.92109 | 0.00 | 0.00 | 203.2 |
| heldout_g1 | 5 | 512000 | 1.23315 | 0.88906 | 34.00 | 384.20 | 205.0 |

## Paired differences

Intervals are percentile bootstrap intervals over paired training seeds (20,000 resamples). With this small number of seeds, treat them as descriptive uncertainty summaries.

| Treatment − control | Outcome | Mean difference | 95% CI |
|---|---|---:|---:|
| validation_placebo − standard | final_complete_disc_return | -0.00297563 | [-0.0486898, 0.0562974] |
| validation_placebo − standard | final_win_rate | -0.00859375 | [-0.0648438, 0.05] |
| validation_placebo − standard | training_return_auc | -44062.4 | [-90015.6, 6189.54] |
| heldout_g1 − validation_placebo | final_complete_disc_return | -0.036065 | [-0.0823494, 0.00720568] |
| heldout_g1 − validation_placebo | final_win_rate | -0.0320312 | [-0.0734375, 0.0164063] |
| heldout_g1 − validation_placebo | training_return_auc | 7731.11 | [-39961.6, 72808.2] |
| heldout_g1 − standard | final_complete_disc_return | -0.0390406 | [-0.069433, -0.0132941] |
| heldout_g1 − standard | final_win_rate | -0.040625 | [-0.0804688, 0] |
| heldout_g1 − standard | training_return_auc | -36331.3 | [-68447.4, -2571.39] |

## Interpretation

Compare `heldout_g1` with `validation_placebo` to estimate the value of G1-based epoch choice at equal rollout and validation cost. Compare `validation_placebo` with `standard` to estimate the cost of reserving validation interactions. These are pilot-scale seed-level comparisons, not a definitive optimizer result.
