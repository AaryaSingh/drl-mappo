# PR #4: Passive MAPPO Interaction Diagnostics Report

> **Passive Instrumentation Scope**: Standard JaxMARL MAPPO optimization (clipping, GAE, critic, entropy, Adam, shuffling) was preserved identically without adaptive update rejection.

- Checkpoints evaluated: **1400** across **30 independent `(run_id, seed)` groups** (`boot=1000`).
- Max unshuffled old `log_prob` replay error: `9.537e-07` | mean diagnostic latency: **37.78 ms** per checkpoint.

## 1. Run-Grouped Held-Out Predictive Comparison (`M0`..`M3`)

| Slice | Adv Scale | Model | Groups | Ckpts | RMSE [95% CI] | d_RMSE vs M1 [95% CI] | R²_OOS | Pearson r | Spearman ρ | AUROC |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| `all_marl` | `raw` | `m0_kl` | 30 | 1400 | 0.01002 [0.00848, 0.01135] | -0.00001 [-0.00025, +0.00017] | -0.0120 | -0.106 | -0.106 | 0.406 |
| `all_marl` | `raw` | `m1_kl_g1` | 30 | 1400 | 0.01002 [0.00847, 0.01135] | +0.00000 [+0.00000, +0.00000] | -0.0133 | 0.040 | 0.022 | 0.406 |
| `all_marl` | `raw` | `m2_kl_g1_i2` | 30 | 1400 | 0.01000 [0.00849, 0.01132] | -0.00002 [-0.00007, +0.00002] | -0.0087 | 0.048 | 0.013 | 0.412 |
| `all_marl` | `raw` | `m3_kl_cov_pp` | 30 | 1400 | 0.01040 [0.00858, 0.01186] | +0.00038 [+0.00000, +0.00098] | -0.0910 | 0.039 | 0.036 | 0.410 |
| `regime:nominal` | `raw` | `m0_kl` | 25 | 1000 | 0.00894 [0.00725, 0.01073] | +0.00002 [-0.00021, +0.00019] | 0.0005 | 0.022 | 0.038 | 0.428 |
| `regime:nominal` | `raw` | `m1_kl_g1` | 25 | 1000 | 0.00893 [0.00717, 0.01067] | +0.00000 [+0.00000, +0.00000] | 0.0043 | 0.097 | 0.139 | 0.431 |
| `regime:nominal` | `raw` | `m2_kl_g1_i2` | 25 | 1000 | 0.00894 [0.00720, 0.01068] | +0.00002 [-0.00002, +0.00007] | 0.0006 | 0.084 | 0.126 | 0.441 |
| `regime:nominal` | `raw` | `m3_kl_cov_pp` | 25 | 1000 | 0.00893 [0.00717, 0.01068] | +0.00001 [-0.00000, +0.00001] | 0.0031 | 0.092 | 0.136 | 0.434 |
| `regime:stress_aggressive` | `raw` | `m0_kl` | 5 | 400 | 0.01230 [0.01028, 0.01485] | -0.00008 [-0.00066, +0.00032] | -0.0306 | -0.148 | -0.096 | 0.518 |
| `regime:stress_aggressive` | `raw` | `m1_kl_g1` | 5 | 400 | 0.01238 [0.01038, 0.01476] | +0.00000 [+0.00000, +0.00000] | -0.0437 | 0.007 | 0.098 | 0.547 |
| `regime:stress_aggressive` | `raw` | `m2_kl_g1_i2` | 5 | 400 | 0.01237 [0.01049, 0.01465] | -0.00001 [-0.00019, +0.00019] | -0.0414 | 0.019 | 0.036 | 0.552 |
| `regime:stress_aggressive` | `raw` | `m3_kl_cov_pp` | 5 | 400 | 0.01233 [0.01045, 0.01495] | -0.00005 [-0.00055, +0.00022] | -0.0352 | -0.002 | 0.060 | 0.540 |
| `env:MPE_simple_reference_v3` | `raw` | `m0_kl` | 5 | 200 | 0.00600 [0.00547, 0.00655] | +0.00033 [+0.00004, +0.00062] | 0.0130 | 0.120 | 0.218 | 0.560 |
| `env:MPE_simple_reference_v3` | `raw` | `m1_kl_g1` | 5 | 200 | 0.00567 [0.00503, 0.00650] | +0.00000 [+0.00000, +0.00000] | 0.1193 | 0.346 | 0.357 | 0.586 |
| `env:MPE_simple_reference_v3` | `raw` | `m2_kl_g1_i2` | 5 | 200 | 0.00575 [0.00501, 0.00672] | +0.00008 [-0.00003, +0.00022] | 0.0957 | 0.317 | 0.354 | 0.588 |
| `env:MPE_simple_reference_v3` | `raw` | `m3_kl_cov_pp` | 5 | 200 | 0.00569 [0.00508, 0.00650] | +0.00002 [-0.00001, +0.00006] | 0.1129 | 0.336 | 0.351 | 0.586 |
| `env:MPE_simple_spread_v3` | `raw` | `m0_kl` | 25 | 1200 | 0.01053 [0.00886, 0.01201] | -0.00002 [-0.00023, +0.00014] | -0.0123 | -0.119 | -0.117 | 0.402 |
| `env:MPE_simple_spread_v3` | `raw` | `m1_kl_g1` | 25 | 1200 | 0.01055 [0.00891, 0.01202] | +0.00000 [+0.00000, +0.00000] | -0.0163 | 0.013 | -0.015 | 0.397 |
| `env:MPE_simple_spread_v3` | `raw` | `m2_kl_g1_i2` | 25 | 1200 | 0.01054 [0.00889, 0.01200] | -0.00001 [-0.00008, +0.00007] | -0.0144 | 0.020 | -0.032 | 0.405 |
| `env:MPE_simple_spread_v3` | `raw` | `m3_kl_cov_pp` | 25 | 1200 | 0.01053 [0.00891, 0.01199] | -0.00001 [-0.00019, +0.00010] | -0.0135 | 0.016 | -0.003 | 0.395 |
| `all_marl` | `norm` | `m0_kl` | 30 | 1400 | 0.01002 [0.00848, 0.01135] | -0.00007 [-0.00020, +0.00001] | -0.0120 | -0.106 | -0.106 | 0.406 |
| `all_marl` | `norm` | `m1_kl_g1` | 30 | 1400 | 0.01009 [0.00853, 0.01140] | +0.00000 [+0.00000, +0.00000] | -0.0270 | -0.092 | -0.130 | 0.409 |
| `all_marl` | `norm` | `m2_kl_g1_i2` | 30 | 1400 | 0.01007 [0.00854, 0.01138] | -0.00002 [-0.00007, +0.00001] | -0.0229 | -0.101 | -0.119 | 0.407 |
| `all_marl` | `norm` | `m3_kl_cov_pp` | 30 | 1400 | 0.01080 [0.00863, 0.01263] | +0.00071 [-0.00001, +0.00202] | -0.1768 | -0.001 | -0.110 | 0.408 |
| `regime:nominal` | `norm` | `m0_kl` | 25 | 1000 | 0.00894 [0.00725, 0.01073] | +0.00000 [-0.00003, +0.00003] | 0.0005 | 0.022 | 0.038 | 0.428 |
| `regime:nominal` | `norm` | `m1_kl_g1` | 25 | 1000 | 0.00894 [0.00723, 0.01075] | +0.00000 [+0.00000, +0.00000] | 0.0007 | 0.034 | 0.072 | 0.439 |
| `regime:nominal` | `norm` | `m2_kl_g1_i2` | 25 | 1000 | 0.00894 [0.00723, 0.01075] | -0.00000 [-0.00000, +0.00000] | 0.0008 | 0.034 | 0.072 | 0.464 |
| `regime:nominal` | `norm` | `m3_kl_cov_pp` | 25 | 1000 | 0.00894 [0.00723, 0.01075] | +0.00000 [-0.00000, +0.00000] | 0.0007 | 0.033 | 0.070 | 0.436 |
| `regime:stress_aggressive` | `norm` | `m0_kl` | 5 | 400 | 0.01230 [0.01028, 0.01485] | -0.00021 [-0.00042, -0.00001] | -0.0306 | -0.148 | -0.096 | 0.518 |
| `regime:stress_aggressive` | `norm` | `m1_kl_g1` | 5 | 400 | 0.01251 [0.01039, 0.01511] | +0.00000 [+0.00000, +0.00000] | -0.0664 | -0.167 | -0.131 | 0.525 |
| `regime:stress_aggressive` | `norm` | `m2_kl_g1_i2` | 5 | 400 | 0.01251 [0.01042, 0.01508] | -0.00000 [-0.00003, +0.00003] | -0.0657 | -0.162 | -0.131 | 0.523 |
| `regime:stress_aggressive` | `norm` | `m3_kl_cov_pp` | 5 | 400 | 0.01255 [0.01047, 0.01512] | +0.00003 [-0.00003, +0.00010] | -0.0717 | -0.178 | -0.152 | 0.523 |
| `env:MPE_simple_reference_v3` | `norm` | `m0_kl` | 5 | 200 | 0.00600 [0.00547, 0.00655] | -0.00007 [-0.00027, +0.00010] | 0.0130 | 0.120 | 0.218 | 0.560 |
| `env:MPE_simple_reference_v3` | `norm` | `m1_kl_g1` | 5 | 200 | 0.00608 [0.00544, 0.00662] | +0.00000 [+0.00000, +0.00000] | -0.0109 | 0.084 | 0.222 | 0.558 |
| `env:MPE_simple_reference_v3` | `norm` | `m2_kl_g1_i2` | 5 | 200 | 0.00603 [0.00538, 0.00660] | -0.00005 [-0.00015, +0.00000] | 0.0056 | 0.108 | 0.210 | 0.527 |
| `env:MPE_simple_reference_v3` | `norm` | `m3_kl_cov_pp` | 5 | 200 | 0.00611 [0.00556, 0.00660] | +0.00003 [-0.00002, +0.00013] | -0.0217 | 0.051 | 0.194 | 0.499 |
| `env:MPE_simple_spread_v3` | `norm` | `m0_kl` | 25 | 1200 | 0.01053 [0.00886, 0.01201] | -0.00005 [-0.00013, +0.00001] | -0.0123 | -0.119 | -0.117 | 0.402 |
| `env:MPE_simple_spread_v3` | `norm` | `m1_kl_g1` | 25 | 1200 | 0.01058 [0.00888, 0.01207] | +0.00000 [+0.00000, +0.00000] | -0.0229 | -0.125 | -0.149 | 0.403 |
| `env:MPE_simple_spread_v3` | `norm` | `m2_kl_g1_i2` | 25 | 1200 | 0.01059 [0.00888, 0.01207] | +0.00000 [-0.00000, +0.00001] | -0.0234 | -0.124 | -0.154 | 0.403 |
| `env:MPE_simple_spread_v3` | `norm` | `m3_kl_cov_pp` | 25 | 1200 | 0.01060 [0.00891, 0.01209] | +0.00002 [-0.00000, +0.00007] | -0.0272 | -0.132 | -0.162 | 0.404 |

## 2. Raw Diagnostic Score Correlations (`raw` scale)

| Slice | Score | Ckpts | Conf. Harmful | Pearson r | Spearman ρ | FAR(conf) | FAR(all<0) |
|---|---|---:|---:|---:|---:|---:|---:|
| `all_marl` | `kl_neg` | 1400 | 32 | -0.027 | -0.062 | 0.0% | 0.0% |
| `all_marl` | `g1` | 1400 | 32 | 0.080 | 0.105 | 100.0% | 99.8% |
| `all_marl` | `g2` | 1400 | 32 | 0.056 | 0.100 | 100.0% | 99.8% |
| `all_marl` | `pp` | 1400 | 32 | 0.060 | 0.101 | 100.0% | 99.8% |
| `all_marl` | `cov_pp` | 1400 | 32 | 0.060 | 0.100 | 100.0% | 99.8% |
| `all_marl` | `cf_full_cov` | 1400 | 32 | 0.061 | 0.101 | 100.0% | 99.8% |
| `regime:nominal` | `kl_neg` | 1000 | 23 | -0.108 | -0.092 | 0.0% | 0.0% |
| `regime:nominal` | `g1` | 1000 | 23 | 0.154 | 0.170 | 100.0% | 99.7% |
| `regime:nominal` | `g2` | 1000 | 23 | 0.149 | 0.167 | 100.0% | 99.7% |
| `regime:nominal` | `pp` | 1000 | 23 | 0.151 | 0.168 | 100.0% | 99.7% |
| `regime:nominal` | `cov_pp` | 1000 | 23 | 0.149 | 0.167 | 100.0% | 99.7% |
| `regime:nominal` | `cf_full_cov` | 1000 | 23 | 0.150 | 0.167 | 100.0% | 99.7% |
| `regime:stress_aggressive` | `kl_neg` | 400 | 9 | -0.057 | -0.105 | 0.0% | 0.0% |
| `regime:stress_aggressive` | `g1` | 400 | 9 | 0.138 | 0.164 | 100.0% | 100.0% |
| `regime:stress_aggressive` | `g2` | 400 | 9 | 0.084 | 0.136 | 100.0% | 100.0% |
| `regime:stress_aggressive` | `pp` | 400 | 9 | 0.091 | 0.140 | 100.0% | 100.0% |
| `regime:stress_aggressive` | `cov_pp` | 400 | 9 | 0.093 | 0.138 | 100.0% | 100.0% |
| `regime:stress_aggressive` | `cf_full_cov` | 400 | 9 | 0.095 | 0.142 | 100.0% | 100.0% |
| `env:MPE_simple_reference_v3` | `kl_neg` | 200 | 3 | -0.299 | -0.286 | 0.0% | 0.0% |
| `env:MPE_simple_reference_v3` | `g1` | 200 | 3 | 0.404 | 0.382 | 100.0% | 100.0% |
| `env:MPE_simple_reference_v3` | `g2` | 200 | 3 | 0.401 | 0.379 | 100.0% | 100.0% |
| `env:MPE_simple_reference_v3` | `pp` | 200 | 3 | 0.403 | 0.381 | 100.0% | 100.0% |
| `env:MPE_simple_reference_v3` | `cov_pp` | 200 | 3 | 0.403 | 0.382 | 100.0% | 100.0% |
| `env:MPE_simple_reference_v3` | `cf_full_cov` | 200 | 3 | 0.402 | 0.381 | 100.0% | 100.0% |
| `env:MPE_simple_spread_v3` | `kl_neg` | 1200 | 29 | -0.022 | -0.038 | 0.0% | 0.0% |
| `env:MPE_simple_spread_v3` | `g1` | 1200 | 29 | 0.071 | 0.078 | 100.0% | 99.8% |
| `env:MPE_simple_spread_v3` | `g2` | 1200 | 29 | 0.047 | 0.073 | 100.0% | 99.8% |
| `env:MPE_simple_spread_v3` | `pp` | 1200 | 29 | 0.051 | 0.074 | 100.0% | 99.8% |
| `env:MPE_simple_spread_v3` | `cov_pp` | 1200 | 29 | 0.051 | 0.073 | 100.0% | 99.8% |
| `env:MPE_simple_spread_v3` | `cf_full_cov` | 1200 | 29 | 0.052 | 0.074 | 100.0% | 99.8% |

## 3. Transition Naive SE vs. Env/Trajectory-Grouped SE (Uncertainty-Penalized Scores)

| Slice | Estimator | Grouping | c | Mean SE | Coverage (%) | FAR(conf) |
|---|---|---|---:|---:|---:|---:|
| `all_marl` | `g1` | `transition_naive` | 0.00 | 0.04819 | 99.9% | 100.0% |
| `all_marl` | `g1` | `transition_naive` | 1.96 | 0.04819 | 97.6% | 100.0% |
| `all_marl` | `g1` | `env_grouped` | 0.00 | 0.08325 | 99.9% | 100.0% |
| `all_marl` | `g1` | `env_grouped` | 1.96 | 0.08325 | 96.3% | 100.0% |
| `all_marl` | `g2` | `transition_naive` | 0.00 | 0.06525 | 99.9% | 100.0% |
| `all_marl` | `g2` | `transition_naive` | 1.96 | 0.06525 | 97.6% | 100.0% |
| `all_marl` | `g2` | `env_grouped` | 0.00 | 0.09406 | 99.9% | 100.0% |
| `all_marl` | `g2` | `env_grouped` | 1.96 | 0.09406 | 96.1% | 100.0% |
| `all_marl` | `cov_pp` | `transition_naive` | 0.00 | 0.05038 | 99.9% | 100.0% |
| `all_marl` | `cov_pp` | `transition_naive` | 1.96 | 0.05038 | 97.7% | 100.0% |
| `all_marl` | `cov_pp` | `env_grouped` | 0.00 | 0.07853 | 99.9% | 100.0% |
| `all_marl` | `cov_pp` | `env_grouped` | 1.96 | 0.07853 | 96.3% | 100.0% |
| `regime:nominal` | `g1` | `transition_naive` | 0.00 | 0.01987 | 99.9% | 100.0% |
| `regime:nominal` | `g1` | `transition_naive` | 1.96 | 0.01987 | 97.4% | 100.0% |
| `regime:nominal` | `g1` | `env_grouped` | 0.00 | 0.03459 | 99.9% | 100.0% |
| `regime:nominal` | `g1` | `env_grouped` | 1.96 | 0.03459 | 95.4% | 100.0% |
| `regime:nominal` | `g2` | `transition_naive` | 0.00 | 0.01935 | 99.9% | 100.0% |
| `regime:nominal` | `g2` | `transition_naive` | 1.96 | 0.01935 | 97.6% | 100.0% |
| `regime:nominal` | `g2` | `env_grouped` | 0.00 | 0.03284 | 99.9% | 100.0% |
| `regime:nominal` | `g2` | `env_grouped` | 1.96 | 0.03284 | 95.5% | 100.0% |
| `regime:nominal` | `cov_pp` | `transition_naive` | 0.00 | 0.01920 | 99.9% | 100.0% |
| `regime:nominal` | `cov_pp` | `transition_naive` | 1.96 | 0.01920 | 97.5% | 100.0% |
| `regime:nominal` | `cov_pp` | `env_grouped` | 0.00 | 0.03256 | 99.9% | 100.0% |
| `regime:nominal` | `cov_pp` | `env_grouped` | 1.96 | 0.03256 | 95.4% | 100.0% |
| `regime:stress_aggressive` | `g1` | `transition_naive` | 0.00 | 0.11898 | 100.0% | 100.0% |
| `regime:stress_aggressive` | `g1` | `transition_naive` | 1.96 | 0.11898 | 98.2% | 100.0% |
| `regime:stress_aggressive` | `g1` | `env_grouped` | 0.00 | 0.20492 | 100.0% | 100.0% |
| `regime:stress_aggressive` | `g1` | `env_grouped` | 1.96 | 0.20492 | 98.5% | 100.0% |
| `regime:stress_aggressive` | `g2` | `transition_naive` | 0.00 | 0.17999 | 100.0% | 100.0% |
| `regime:stress_aggressive` | `g2` | `transition_naive` | 1.96 | 0.17999 | 97.8% | 100.0% |
| `regime:stress_aggressive` | `g2` | `env_grouped` | 0.00 | 0.24711 | 100.0% | 100.0% |
| `regime:stress_aggressive` | `g2` | `env_grouped` | 1.96 | 0.24711 | 97.5% | 100.0% |
| `regime:stress_aggressive` | `cov_pp` | `transition_naive` | 0.00 | 0.12833 | 100.0% | 100.0% |
| `regime:stress_aggressive` | `cov_pp` | `transition_naive` | 1.96 | 0.12833 | 98.2% | 100.0% |
| `regime:stress_aggressive` | `cov_pp` | `env_grouped` | 0.00 | 0.19346 | 100.0% | 100.0% |
| `regime:stress_aggressive` | `cov_pp` | `env_grouped` | 1.96 | 0.19346 | 98.5% | 100.0% |
| `env:MPE_simple_reference_v3` | `g1` | `transition_naive` | 0.00 | 0.01556 | 100.0% | 100.0% |
| `env:MPE_simple_reference_v3` | `g1` | `transition_naive` | 1.96 | 0.01556 | 100.0% | 100.0% |
| `env:MPE_simple_reference_v3` | `g1` | `env_grouped` | 0.00 | 0.03385 | 100.0% | 100.0% |
| `env:MPE_simple_reference_v3` | `g1` | `env_grouped` | 1.96 | 0.03385 | 99.0% | 100.0% |
| `env:MPE_simple_reference_v3` | `g2` | `transition_naive` | 0.00 | 0.01535 | 100.0% | 100.0% |
| `env:MPE_simple_reference_v3` | `g2` | `transition_naive` | 1.96 | 0.01535 | 100.0% | 100.0% |
| `env:MPE_simple_reference_v3` | `g2` | `env_grouped` | 0.00 | 0.03286 | 100.0% | 100.0% |
| `env:MPE_simple_reference_v3` | `g2` | `env_grouped` | 1.96 | 0.03286 | 99.0% | 100.0% |
| `env:MPE_simple_reference_v3` | `cov_pp` | `transition_naive` | 0.00 | 0.01519 | 100.0% | 100.0% |
| `env:MPE_simple_reference_v3` | `cov_pp` | `transition_naive` | 1.96 | 0.01519 | 100.0% | 100.0% |
| `env:MPE_simple_reference_v3` | `cov_pp` | `env_grouped` | 0.00 | 0.03253 | 100.0% | 100.0% |
| `env:MPE_simple_reference_v3` | `cov_pp` | `env_grouped` | 1.96 | 0.03253 | 99.0% | 100.0% |
| `env:MPE_simple_spread_v3` | `g1` | `transition_naive` | 0.00 | 0.05363 | 99.9% | 100.0% |
| `env:MPE_simple_spread_v3` | `g1` | `transition_naive` | 1.96 | 0.05363 | 97.2% | 100.0% |
| `env:MPE_simple_spread_v3` | `g1` | `env_grouped` | 0.00 | 0.09149 | 99.9% | 100.0% |
| `env:MPE_simple_spread_v3` | `g1` | `env_grouped` | 1.96 | 0.09149 | 95.8% | 100.0% |
| `env:MPE_simple_spread_v3` | `g2` | `transition_naive` | 0.00 | 0.07357 | 99.9% | 100.0% |
| `env:MPE_simple_spread_v3` | `g2` | `transition_naive` | 1.96 | 0.07357 | 97.2% | 100.0% |
| `env:MPE_simple_spread_v3` | `g2` | `env_grouped` | 0.00 | 0.10426 | 99.9% | 100.0% |
| `env:MPE_simple_spread_v3` | `g2` | `env_grouped` | 1.96 | 0.10426 | 95.6% | 100.0% |
| `env:MPE_simple_spread_v3` | `cov_pp` | `transition_naive` | 0.00 | 0.05625 | 99.9% | 100.0% |
| `env:MPE_simple_spread_v3` | `cov_pp` | `transition_naive` | 1.96 | 0.05625 | 97.3% | 100.0% |
| `env:MPE_simple_spread_v3` | `cov_pp` | `env_grouped` | 0.00 | 0.08620 | 99.9% | 100.0% |
| `env:MPE_simple_spread_v3` | `cov_pp` | `env_grouped` | 1.96 | 0.08620 | 95.8% | 100.0% |

## 4. H6 Real-MAPPO Predictive Gate (Non-Prescriptive)

- **M2 (`KL+G1+I2`) beats M1 (`KL+G1`) on `all_marl` (`raw`)**: **FAIL/INCONCLUSIVE**.
- **M3 (`KL+cov_pp`) beats M1 (`KL+G1`) on `all_marl` (`raw`)**: **FAIL/INCONCLUSIVE**.
- **Automated verdict**: **NO_INCREMENTAL_SIGNAL_OVER_M1_DO_NOT_BUILD_OPTIMIZER** — Note that small pilot group counts or noisy CRN evaluation returns require reviewing effect sizes before moving to broader sweeps or optimization changes.
