# Hanabi Neural MAPPO vs. OC-MAPPO Report

Primary endpoint: complete-game evaluation score (Student's t 95% CI across independent training seeds).

| Run ID | Seeds | Mode | Critic | Width | N | Env Steps | Eval Score (mean ± std) [95% t-CI] | AUC | Mean Sel Ep | Steps/s | Diag (s) |
|---|---:|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| `arm1_standard_4ep` | 3 | `standard` | `centralized` | 128 | 2 | 9994240 | 4.934 ± 0.079 [4.737, 5.131] | 3.937 | 4.00 | 69280.0 | 105.95 |
| `arm2_standard_8ep` | 3 | `standard` | `centralized` | 128 | 2 | 9994240 | 4.600 ± 0.190 [4.129, 5.072] | 3.856 | 8.00 | 47101.7 | 107.69 |
| `arm3_tuned_fixed_2ep` | 3 | `standard` | `centralized` | 128 | 2 | 9994240 | 3.849 ± 0.013 [3.818, 3.880] | 3.223 | 2.00 | 104518.8 | 84.97 |
| `arm4_kl_early_stop` | 3 | `kl_early_stop` | `centralized` | 128 | 2 | 9994240 | 4.518 ± 0.049 [4.395, 4.641] | 3.856 | 8.00 | 44648.2 | 117.28 |
| `arm5_heldout_g1` | 3 | `heldout_g1` | `centralized` | 128 | 2 | 9994240 | 4.501 ± 0.478 [3.313, 5.689] | 3.587 | 3.82 | 46039.1 | 112.72 |
| `arm6_oc_mappo` | 3 | `oc_mappo` | `centralized` | 128 | 2 | 9994240 | 4.633 ± 0.273 [3.954, 5.312] | 3.856 | 8.00 | 42450.7 | 109.82 |

## Paired Seed Contrasts (Student's t + Holm-adjusted p)

| Treatment − Control | N | Mean Diff | 95% t-CI | p (raw) | p (Holm) |
|---|---:|---:|---:|---:|---:|
| `arm2_standard_8ep` − `arm1_standard_4ep` | 3 | -0.333 | [-1.001, +0.334] | 0.1648 | 0.4944 |
| `arm3_tuned_fixed_2ep` − `arm1_standard_4ep` | 3 | -1.085 | [-1.256, -0.914] | 0.0013 | 0.0067 |
| `arm4_kl_early_stop` − `arm1_standard_4ep` | 3 | -0.415 | [-0.627, -0.204] | 0.0137 | 0.0548 |
| `arm5_heldout_g1` − `arm1_standard_4ep` | 3 | -0.432 | [-1.425, +0.560] | 0.2018 | 0.4944 |
| `arm6_oc_mappo` − `arm1_standard_4ep` | 3 | -0.301 | [-1.174, +0.572] | 0.2764 | 0.4944 |
