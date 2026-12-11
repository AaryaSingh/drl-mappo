# Hanabi Neural MAPPO vs. OC-MAPPO Report

Primary endpoint: complete-game evaluation score (Student's t 95% CI across independent training seeds).

| Run ID | Seeds | Mode | Critic | Width | N | Env Steps | Eval Score (mean ± std) [95% t-CI] | AUC | Mean Sel Ep | Steps/s | Diag (s) |
|---|---:|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| `oc_adam_arm1_std4` | 3 | `standard` | `centralized` | 128 | 2 | 9994240 | 4.770 ± 0.207 [4.254, 5.285] | 3.992 | 4.00 | 37283.7 | 94.53 |
| `oc_adam_arm2_std8` | 3 | `standard` | `centralized` | 128 | 2 | 9994240 | 4.512 ± 0.302 [3.761, 5.262] | 3.819 | 8.00 | 21365.6 | 117.32 |
| `oc_adam_arm3_tuned2` | 3 | `standard` | `centralized` | 128 | 2 | 9994240 | 3.714 ± 0.084 [3.506, 3.921] | 3.251 | 2.00 | 59495.3 | 81.38 |
| `oc_adam_arm4_sgd` | 3 | `oc_mappo` | `centralized` | 128 | 2 | 9994240 | 4.480 ± 0.248 [3.864, 5.097] | 3.836 | 8.00 | 19464.1 | 124.06 |
| `oc_adam_arm5_adam1x` | 3 | `oc_mappo` | `centralized` | 128 | 2 | 9994240 | 3.324 ± 0.065 [3.164, 3.485] | 3.047 | 0.39 | 19465.1 | 119.75 |
| `oc_adam_arm6_adam2x` | 3 | `oc_mappo` | `centralized` | 128 | 2 | 9994240 | 0.746 ± 0.042 [0.641, 0.851] | 0.684 | 0.09 | 19498.4 | 119.54 |
| `oc_adam_arm7_kl012` | 3 | `kl_early_stop` | `centralized` | 128 | 2 | 9994240 | 4.673 ± 0.150 [4.300, 5.046] | 3.925 | 5.61 | 20684.6 | 117.60 |
| `oc_adam_arm8_const` | 3 | `oc_mappo` | `centralized` | 128 | 2 | 9994240 | 0.639 ± 0.068 [0.470, 0.809] | 0.571 | 0.03 | 20629.2 | 118.27 |

## Paired Seed Contrasts (Student's t + Holm-adjusted p)

| Treatment − Control | N | Mean Diff | 95% t-CI | p (raw) | p (Holm) |
|---|---:|---:|---:|---:|---:|
| `oc_adam_arm2_std8` − `oc_adam_arm1_std4` | 3 | -0.258 | [-0.773, +0.257] | 0.1641 | 0.3282 |
| `oc_adam_arm3_tuned2` − `oc_adam_arm1_std4` | 3 | -1.056 | [-1.480, -0.632] | 0.0086 | 0.0343 |
| `oc_adam_arm4_sgd` − `oc_adam_arm1_std4` | 3 | -0.289 | [-0.707, +0.129] | 0.0969 | 0.2907 |
| `oc_adam_arm5_adam1x` − `oc_adam_arm1_std4` | 3 | -1.445 | [-1.961, -0.930] | 0.0068 | 0.0340 |
| `oc_adam_arm6_adam2x` − `oc_adam_arm1_std4` | 3 | -4.023 | [-4.592, -3.454] | 0.0011 | 0.0065 |
| `oc_adam_arm7_kl012` − `oc_adam_arm1_std4` | 3 | -0.096 | [-0.360, +0.168] | 0.2569 | 0.3282 |
| `oc_adam_arm8_const` − `oc_adam_arm1_std4` | 3 | -4.130 | [-4.511, -3.749] | 0.0005 | 0.0032 |
