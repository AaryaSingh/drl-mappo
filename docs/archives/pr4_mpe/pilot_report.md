# PR #4: Passive MAPPO Interaction Diagnostics Report

> **Passive Instrumentation Scope**: Standard JaxMARL MAPPO optimization (clipping, GAE, critic, entropy, Adam, shuffling) was preserved identically without adaptive update rejection.

- Checkpoints evaluated: **432** across **15 independent `(run_id, seed)` groups** (`boot=1000`).
- Max unshuffled old `log_prob` replay error: `4.768e-07` | mean diagnostic latency: **15.69 ms** per checkpoint.
- **Exact matrix integration check (`144` checkpoints)**: `corr(oracle, passive G2) = 0.9897809975133448`, `corr(oracle, CRN eval diff) = 0.9953195142254534`, `MAE(G2 vs oracle) = 0.01938`.

## 1. Run-Grouped Held-Out Predictive Comparison (`M0`..`M3`)

| Slice | Adv Scale | Model | Groups | Ckpts | RMSE [95% CI] | d_RMSE vs M1 [95% CI] | R²_OOS | Pearson r | Spearman ρ | AUROC |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| `all_marl` | `raw` | `m0_kl` | 9 | 288 | 0.01475 [0.01116, 0.01682] | -0.00005 [-0.00009, -0.00001] | -0.0235 | 0.113 | 0.083 | 0.363 |
| `all_marl` | `raw` | `m1_kl_g1` | 9 | 288 | 0.01479 [0.01118, 0.01686] | +0.00000 [+0.00000, +0.00000] | -0.0300 | 0.106 | 0.073 | 0.393 |
| `all_marl` | `raw` | `m2_kl_g1_i2` | 9 | 288 | 0.01467 [0.01118, 0.01671] | -0.00012 [-0.00034, +0.00013] | -0.0131 | 0.155 | 0.085 | 0.392 |
| `all_marl` | `raw` | `m3_kl_cov_pp` | 9 | 288 | 0.01580 [0.01133, 0.01844] | +0.00101 [-0.00005, +0.00209] | -0.1757 | 0.071 | 0.097 | 0.394 |
| `regime:nominal` | `raw` | `m0_kl` | 6 | 144 | 0.00969 [0.00695, 0.01187] | -0.00008 [-0.00094, +0.00032] | -0.0152 | 0.022 | 0.100 | 0.519 |
| `regime:nominal` | `raw` | `m1_kl_g1` | 6 | 144 | 0.00977 [0.00734, 0.01188] | +0.00000 [+0.00000, +0.00000] | -0.0328 | 0.064 | 0.080 | 0.494 |
| `regime:nominal` | `raw` | `m2_kl_g1_i2` | 6 | 144 | 0.00982 [0.00739, 0.01191] | +0.00005 [-0.00014, +0.00032] | -0.0434 | 0.062 | 0.079 | 0.508 |
| `regime:nominal` | `raw` | `m3_kl_cov_pp` | 6 | 144 | 0.00990 [0.00739, 0.01192] | +0.00013 [+0.00003, +0.00031] | -0.0603 | 0.024 | 0.058 | 0.483 |
| `regime:stress_aggressive` | `raw` | `m0_kl` | 3 | 144 | 0.01826 [0.01767, 0.01904] | -0.00024 [-0.00048, +0.00001] | -0.0915 | -0.233 | -0.272 | 0.278 |
| `regime:stress_aggressive` | `raw` | `m1_kl_g1` | 3 | 144 | 0.01850 [0.01804, 0.01929] | +0.00000 [+0.00000, +0.00000] | -0.1206 | -0.174 | -0.206 | 0.292 |
| `regime:stress_aggressive` | `raw` | `m2_kl_g1_i2` | 3 | 144 | 0.01818 [0.01740, 0.01916] | -0.00032 [-0.00065, -0.00014] | -0.0821 | -0.054 | -0.083 | 0.278 |
| `regime:stress_aggressive` | `raw` | `m3_kl_cov_pp` | 3 | 144 | 0.01847 [0.01766, 0.01920] | -0.00004 [-0.00039, +0.00036] | -0.1160 | -0.134 | -0.171 | 0.326 |
| `env:MPE_simple_reference_v3` | `raw` | `m0_kl` | 3 | 72 | 0.00839 [0.00734, 0.00989] | -0.00030 [-0.00078, +0.00010] | -0.3410 | -0.384 | -0.328 | 0.380 |
| `env:MPE_simple_reference_v3` | `raw` | `m1_kl_g1` | 3 | 72 | 0.00869 [0.00724, 0.01067] | +0.00000 [+0.00000, +0.00000] | -0.4372 | -0.348 | -0.285 | 0.392 |
| `env:MPE_simple_reference_v3` | `raw` | `m2_kl_g1_i2` | 3 | 72 | 0.00870 [0.00724, 0.01067] | +0.00001 [-0.00000, +0.00006] | -0.4421 | -0.394 | -0.475 | 0.388 |
| `env:MPE_simple_reference_v3` | `raw` | `m3_kl_cov_pp` | 3 | 72 | 0.00870 [0.00724, 0.01066] | +0.00001 [-0.00001, +0.00005] | -0.4409 | -0.396 | -0.475 | 0.386 |
| `env:MPE_simple_spread_v3` | `raw` | `m0_kl` | 6 | 216 | 0.01646 [0.01286, 0.01842] | +0.00003 [-0.00003, +0.00014] | -0.0639 | -0.009 | 0.035 | 0.320 |
| `env:MPE_simple_spread_v3` | `raw` | `m1_kl_g1` | 6 | 216 | 0.01643 [0.01275, 0.01842] | +0.00000 [+0.00000, +0.00000] | -0.0593 | 0.011 | 0.038 | 0.333 |
| `env:MPE_simple_spread_v3` | `raw` | `m2_kl_g1_i2` | 6 | 216 | 0.01604 [0.01258, 0.01792] | -0.00039 [-0.00054, -0.00009] | -0.0095 | 0.105 | 0.066 | 0.326 |
| `env:MPE_simple_spread_v3` | `raw` | `m3_kl_cov_pp` | 6 | 216 | 0.01655 [0.01274, 0.01865] | +0.00012 [-0.00007, +0.00034] | -0.0745 | 0.015 | 0.052 | 0.359 |
| `env:CooperativeMatrixGame` | `raw` | `m0_kl` | 6 | 144 | 0.20027 [0.16246, 0.24842] | +0.12815 [+0.08863, +0.17163] | 0.3195 | 0.580 | 0.836 | 0.080 |
| `env:CooperativeMatrixGame` | `raw` | `m1_kl_g1` | 6 | 144 | 0.07213 [0.04926, 0.09162] | +0.00000 [+0.00000, +0.00000] | 0.9117 | 0.955 | 0.802 | 0.080 |
| `env:CooperativeMatrixGame` | `raw` | `m2_kl_g1_i2` | 6 | 144 | 0.05934 [0.04233, 0.07404] | -0.01279 [-0.02832, +0.00471] | 0.9403 | 0.970 | 0.836 | 0.080 |
| `env:CooperativeMatrixGame` | `raw` | `m3_kl_cov_pp` | 6 | 144 | 0.05688 [0.04739, 0.06679] | -0.01525 [-0.03339, +0.00633] | 0.9451 | 0.972 | 0.826 | 0.080 |
| `all_marl` | `norm` | `m0_kl` | 9 | 288 | 0.01475 [0.01116, 0.01682] | +0.00007 [-0.00018, +0.00033] | -0.0235 | 0.113 | 0.083 | 0.363 |
| `all_marl` | `norm` | `m1_kl_g1` | 9 | 288 | 0.01467 [0.01104, 0.01686] | +0.00000 [+0.00000, +0.00000] | -0.0132 | 0.125 | 0.132 | 0.392 |
| `all_marl` | `norm` | `m2_kl_g1_i2` | 9 | 288 | 0.01471 [0.01105, 0.01693] | +0.00004 [-0.00000, +0.00008] | -0.0181 | 0.118 | 0.118 | 0.372 |
| `all_marl` | `norm` | `m3_kl_cov_pp` | 9 | 288 | 0.01471 [0.01106, 0.01692] | +0.00004 [+0.00000, +0.00007] | -0.0184 | 0.115 | 0.114 | 0.374 |
| `regime:nominal` | `norm` | `m0_kl` | 6 | 144 | 0.00969 [0.00695, 0.01187] | -0.00022 [-0.00055, -0.00009] | -0.0152 | 0.022 | 0.100 | 0.519 |
| `regime:nominal` | `norm` | `m1_kl_g1` | 6 | 144 | 0.00990 [0.00730, 0.01203] | +0.00000 [+0.00000, +0.00000] | -0.0609 | -0.032 | -0.002 | 0.506 |
| `regime:nominal` | `norm` | `m2_kl_g1_i2` | 6 | 144 | 0.01014 [0.00780, 0.01217] | +0.00024 [+0.00004, +0.00058] | -0.1120 | -0.120 | -0.082 | 0.484 |
| `regime:nominal` | `norm` | `m3_kl_cov_pp` | 6 | 144 | 0.00991 [0.00732, 0.01203] | +0.00001 [-0.00001, +0.00003] | -0.0622 | -0.032 | -0.010 | 0.501 |
| `regime:stress_aggressive` | `norm` | `m0_kl` | 3 | 144 | 0.01826 [0.01767, 0.01904] | -0.00043 [-0.00100, -0.00002] | -0.0915 | -0.233 | -0.272 | 0.278 |
| `regime:stress_aggressive` | `norm` | `m1_kl_g1` | 3 | 144 | 0.01870 [0.01790, 0.02004] | +0.00000 [+0.00000, +0.00000] | -0.1438 | -0.200 | -0.231 | 0.267 |
| `regime:stress_aggressive` | `norm` | `m2_kl_g1_i2` | 3 | 144 | 0.01871 [0.01792, 0.02007] | +0.00001 [-0.00001, +0.00003] | -0.1455 | -0.202 | -0.233 | 0.275 |
| `regime:stress_aggressive` | `norm` | `m3_kl_cov_pp` | 3 | 144 | 0.01876 [0.01789, 0.02011] | +0.00006 [-0.00001, +0.00012] | -0.1514 | -0.215 | -0.241 | 0.294 |
| `env:MPE_simple_reference_v3` | `norm` | `m0_kl` | 3 | 72 | 0.00839 [0.00734, 0.00989] | -0.00023 [-0.00063, +0.00004] | -0.3410 | -0.384 | -0.328 | 0.380 |
| `env:MPE_simple_reference_v3` | `norm` | `m1_kl_g1` | 3 | 72 | 0.00862 [0.00730, 0.01051] | +0.00000 [+0.00000, +0.00000] | -0.4152 | -0.353 | -0.280 | 0.412 |
| `env:MPE_simple_reference_v3` | `norm` | `m2_kl_g1_i2` | 3 | 72 | 0.00862 [0.00730, 0.01053] | +0.00001 [+0.00000, +0.00001] | -0.4172 | -0.356 | -0.283 | 0.378 |
| `env:MPE_simple_reference_v3` | `norm` | `m3_kl_cov_pp` | 3 | 72 | 0.00864 [0.00730, 0.01056] | +0.00002 [+0.00000, +0.00005] | -0.4225 | -0.357 | -0.283 | 0.444 |
| `env:MPE_simple_spread_v3` | `norm` | `m0_kl` | 6 | 216 | 0.01646 [0.01286, 0.01842] | -0.00003 [-0.00013, +0.00012] | -0.0639 | -0.009 | 0.035 | 0.320 |
| `env:MPE_simple_spread_v3` | `norm` | `m1_kl_g1` | 6 | 216 | 0.01649 [0.01277, 0.01851] | +0.00000 [+0.00000, +0.00000] | -0.0675 | -0.008 | 0.051 | 0.328 |
| `env:MPE_simple_spread_v3` | `norm` | `m2_kl_g1_i2` | 6 | 216 | 0.01638 [0.01264, 0.01847] | -0.00012 [-0.00031, +0.00002] | -0.0525 | 0.006 | 0.050 | 0.316 |
| `env:MPE_simple_spread_v3` | `norm` | `m3_kl_cov_pp` | 6 | 216 | 0.01655 [0.01281, 0.01857] | +0.00006 [+0.00003, +0.00007] | -0.0748 | -0.019 | 0.040 | 0.332 |
| `env:CooperativeMatrixGame` | `norm` | `m0_kl` | 6 | 144 | 0.20027 [0.16246, 0.24842] | +0.05483 [+0.04268, +0.06490] | 0.3195 | 0.580 | 0.836 | 0.080 |
| `env:CooperativeMatrixGame` | `norm` | `m1_kl_g1` | 6 | 144 | 0.14545 [0.10143, 0.18907] | +0.00000 [+0.00000, +0.00000] | 0.6411 | 0.805 | 0.835 | 0.080 |
| `env:CooperativeMatrixGame` | `norm` | `m2_kl_g1_i2` | 6 | 144 | 0.11747 [0.07890, 0.16014] | -0.02798 [-0.04695, -0.00937] | 0.7659 | 0.875 | 0.852 | 0.080 |
| `env:CooperativeMatrixGame` | `norm` | `m3_kl_cov_pp` | 6 | 144 | 0.13408 [0.09224, 0.17567] | -0.01137 [-0.02709, +0.00952] | 0.6950 | 0.835 | 0.839 | 0.080 |

## 2. Raw Diagnostic Score Correlations (`raw` scale)

| Slice | Score | Ckpts | Conf. Harmful | Pearson r | Spearman ρ | FAR(conf) | FAR(all<0) |
|---|---|---:|---:|---:|---:|---:|---:|
| `all_marl` | `kl_neg` | 288 | 2 | -0.260 | -0.284 | 0.0% | 0.0% |
| `all_marl` | `g1` | 288 | 2 | 0.243 | 0.267 | 100.0% | 100.0% |
| `all_marl` | `g2` | 288 | 2 | 0.268 | 0.272 | 100.0% | 100.0% |
| `all_marl` | `pp` | 288 | 2 | 0.264 | 0.272 | 100.0% | 100.0% |
| `all_marl` | `cov_pp` | 288 | 2 | 0.260 | 0.268 | 100.0% | 100.0% |
| `all_marl` | `cf_full_cov` | 288 | 2 | 0.259 | 0.268 | 100.0% | 100.0% |
| `regime:nominal` | `kl_neg` | 144 | 2 | -0.170 | -0.218 | 0.0% | 0.0% |
| `regime:nominal` | `g1` | 144 | 2 | -0.006 | 0.105 | 100.0% | 100.0% |
| `regime:nominal` | `g2` | 144 | 2 | -0.002 | 0.104 | 100.0% | 100.0% |
| `regime:nominal` | `pp` | 144 | 2 | -0.005 | 0.104 | 100.0% | 100.0% |
| `regime:nominal` | `cov_pp` | 144 | 2 | -0.002 | 0.104 | 100.0% | 100.0% |
| `regime:nominal` | `cf_full_cov` | 144 | 2 | -0.005 | 0.102 | 100.0% | 100.0% |
| `regime:stress_aggressive` | `kl_neg` | 144 | 0 | -0.147 | -0.175 | — | 0.0% |
| `regime:stress_aggressive` | `g1` | 144 | 0 | 0.129 | 0.185 | — | 100.0% |
| `regime:stress_aggressive` | `g2` | 144 | 0 | 0.168 | 0.214 | — | 100.0% |
| `regime:stress_aggressive` | `pp` | 144 | 0 | 0.162 | 0.209 | — | 100.0% |
| `regime:stress_aggressive` | `cov_pp` | 144 | 0 | 0.155 | 0.202 | — | 100.0% |
| `regime:stress_aggressive` | `cf_full_cov` | 144 | 0 | 0.154 | 0.200 | — | 100.0% |
| `env:MPE_simple_reference_v3` | `kl_neg` | 72 | 1 | -0.246 | -0.200 | 0.0% | 0.0% |
| `env:MPE_simple_reference_v3` | `g1` | 72 | 1 | 0.155 | 0.147 | 100.0% | 100.0% |
| `env:MPE_simple_reference_v3` | `g2` | 72 | 1 | 0.158 | 0.150 | 100.0% | 100.0% |
| `env:MPE_simple_reference_v3` | `pp` | 72 | 1 | 0.154 | 0.149 | 100.0% | 100.0% |
| `env:MPE_simple_reference_v3` | `cov_pp` | 72 | 1 | 0.158 | 0.150 | 100.0% | 100.0% |
| `env:MPE_simple_reference_v3` | `cf_full_cov` | 72 | 1 | 0.157 | 0.150 | 100.0% | 100.0% |
| `env:MPE_simple_spread_v3` | `kl_neg` | 216 | 1 | -0.209 | -0.239 | 0.0% | 0.0% |
| `env:MPE_simple_spread_v3` | `g1` | 216 | 1 | 0.195 | 0.246 | 100.0% | 100.0% |
| `env:MPE_simple_spread_v3` | `g2` | 216 | 1 | 0.223 | 0.258 | 100.0% | 100.0% |
| `env:MPE_simple_spread_v3` | `pp` | 216 | 1 | 0.219 | 0.257 | 100.0% | 100.0% |
| `env:MPE_simple_spread_v3` | `cov_pp` | 216 | 1 | 0.214 | 0.253 | 100.0% | 100.0% |
| `env:MPE_simple_spread_v3` | `cf_full_cov` | 216 | 1 | 0.213 | 0.251 | 100.0% | 100.0% |
| `env:CooperativeMatrixGame` | `kl_neg` | 144 | 0 | -0.613 | -0.844 | — | 0.0% |
| `env:CooperativeMatrixGame` | `g1` | 144 | 0 | 0.963 | 0.832 | — | 100.0% |
| `env:CooperativeMatrixGame` | `g2` | 144 | 0 | 0.982 | 0.838 | — | 100.0% |
| `env:CooperativeMatrixGame` | `pp` | 144 | 0 | 0.981 | 0.838 | — | 100.0% |
| `env:CooperativeMatrixGame` | `cov_pp` | 144 | 0 | 0.980 | 0.838 | — | 100.0% |
| `env:CooperativeMatrixGame` | `cf_full_cov` | 144 | 0 | 0.980 | 0.837 | — | 100.0% |

## 3. Transition Naive SE vs. Env/Trajectory-Grouped SE (Uncertainty-Penalized Scores)

| Slice | Estimator | Grouping | c | Mean SE | Coverage (%) | FAR(conf) |
|---|---|---|---:|---:|---:|---:|
| `all_marl` | `g1` | `transition_naive` | 0.00 | 0.04844 | 100.0% | 100.0% |
| `all_marl` | `g1` | `transition_naive` | 1.96 | 0.04844 | 96.5% | 100.0% |
| `all_marl` | `g1` | `env_grouped` | 0.00 | 0.10356 | 100.0% | 100.0% |
| `all_marl` | `g1` | `env_grouped` | 1.96 | 0.10356 | 93.8% | 100.0% |
| `all_marl` | `g2` | `transition_naive` | 0.00 | 0.05044 | 100.0% | 100.0% |
| `all_marl` | `g2` | `transition_naive` | 1.96 | 0.05044 | 96.9% | 100.0% |
| `all_marl` | `g2` | `env_grouped` | 0.00 | 0.09903 | 100.0% | 100.0% |
| `all_marl` | `g2` | `env_grouped` | 1.96 | 0.09903 | 94.1% | 100.0% |
| `all_marl` | `cov_pp` | `transition_naive` | 0.00 | 0.04662 | 100.0% | 100.0% |
| `all_marl` | `cov_pp` | `transition_naive` | 1.96 | 0.04662 | 96.9% | 100.0% |
| `all_marl` | `cov_pp` | `env_grouped` | 0.00 | 0.09254 | 100.0% | 100.0% |
| `all_marl` | `cov_pp` | `env_grouped` | 1.96 | 0.09254 | 94.1% | 100.0% |
| `regime:nominal` | `g1` | `transition_naive` | 0.00 | 0.02493 | 100.0% | 100.0% |
| `regime:nominal` | `g1` | `transition_naive` | 1.96 | 0.02493 | 93.8% | 100.0% |
| `regime:nominal` | `g1` | `env_grouped` | 0.00 | 0.04478 | 100.0% | 100.0% |
| `regime:nominal` | `g1` | `env_grouped` | 1.96 | 0.04478 | 91.0% | 100.0% |
| `regime:nominal` | `g2` | `transition_naive` | 0.00 | 0.02417 | 100.0% | 100.0% |
| `regime:nominal` | `g2` | `transition_naive` | 1.96 | 0.02417 | 94.4% | 100.0% |
| `regime:nominal` | `g2` | `env_grouped` | 0.00 | 0.04260 | 100.0% | 100.0% |
| `regime:nominal` | `g2` | `env_grouped` | 1.96 | 0.04260 | 91.0% | 100.0% |
| `regime:nominal` | `cov_pp` | `transition_naive` | 0.00 | 0.02413 | 100.0% | 100.0% |
| `regime:nominal` | `cov_pp` | `transition_naive` | 1.96 | 0.02413 | 94.4% | 100.0% |
| `regime:nominal` | `cov_pp` | `env_grouped` | 0.00 | 0.04251 | 100.0% | 100.0% |
| `regime:nominal` | `cov_pp` | `env_grouped` | 1.96 | 0.04251 | 91.0% | 100.0% |
| `regime:stress_aggressive` | `g1` | `transition_naive` | 0.00 | 0.07195 | 100.0% | — |
| `regime:stress_aggressive` | `g1` | `transition_naive` | 1.96 | 0.07195 | 99.3% | — |
| `regime:stress_aggressive` | `g1` | `env_grouped` | 0.00 | 0.16234 | 100.0% | — |
| `regime:stress_aggressive` | `g1` | `env_grouped` | 1.96 | 0.16234 | 96.5% | — |
| `regime:stress_aggressive` | `g2` | `transition_naive` | 0.00 | 0.07671 | 100.0% | — |
| `regime:stress_aggressive` | `g2` | `transition_naive` | 1.96 | 0.07671 | 99.3% | — |
| `regime:stress_aggressive` | `g2` | `env_grouped` | 0.00 | 0.15546 | 100.0% | — |
| `regime:stress_aggressive` | `g2` | `env_grouped` | 1.96 | 0.15546 | 97.2% | — |
| `regime:stress_aggressive` | `cov_pp` | `transition_naive` | 0.00 | 0.06910 | 100.0% | — |
| `regime:stress_aggressive` | `cov_pp` | `transition_naive` | 1.96 | 0.06910 | 99.3% | — |
| `regime:stress_aggressive` | `cov_pp` | `env_grouped` | 0.00 | 0.14256 | 100.0% | — |
| `regime:stress_aggressive` | `cov_pp` | `env_grouped` | 1.96 | 0.14256 | 97.2% | — |
| `env:MPE_simple_reference_v3` | `g1` | `transition_naive` | 0.00 | 0.02629 | 100.0% | 100.0% |
| `env:MPE_simple_reference_v3` | `g1` | `transition_naive` | 1.96 | 0.02629 | 98.6% | 100.0% |
| `env:MPE_simple_reference_v3` | `g1` | `env_grouped` | 0.00 | 0.05353 | 100.0% | 100.0% |
| `env:MPE_simple_reference_v3` | `g1` | `env_grouped` | 1.96 | 0.05353 | 98.6% | 100.0% |
| `env:MPE_simple_reference_v3` | `g2` | `transition_naive` | 0.00 | 0.02533 | 100.0% | 100.0% |
| `env:MPE_simple_reference_v3` | `g2` | `transition_naive` | 1.96 | 0.02533 | 98.6% | 100.0% |
| `env:MPE_simple_reference_v3` | `g2` | `env_grouped` | 0.00 | 0.05081 | 100.0% | 100.0% |
| `env:MPE_simple_reference_v3` | `g2` | `env_grouped` | 1.96 | 0.05081 | 98.6% | 100.0% |
| `env:MPE_simple_reference_v3` | `cov_pp` | `transition_naive` | 0.00 | 0.02529 | 100.0% | 100.0% |
| `env:MPE_simple_reference_v3` | `cov_pp` | `transition_naive` | 1.96 | 0.02529 | 98.6% | 100.0% |
| `env:MPE_simple_reference_v3` | `cov_pp` | `env_grouped` | 0.00 | 0.05073 | 100.0% | 100.0% |
| `env:MPE_simple_reference_v3` | `cov_pp` | `env_grouped` | 1.96 | 0.05073 | 98.6% | 100.0% |
| `env:MPE_simple_spread_v3` | `g1` | `transition_naive` | 0.00 | 0.05582 | 100.0% | 100.0% |
| `env:MPE_simple_spread_v3` | `g1` | `transition_naive` | 1.96 | 0.05582 | 95.8% | 100.0% |
| `env:MPE_simple_spread_v3` | `g1` | `env_grouped` | 0.00 | 0.12024 | 100.0% | 100.0% |
| `env:MPE_simple_spread_v3` | `g1` | `env_grouped` | 1.96 | 0.12024 | 92.1% | 100.0% |
| `env:MPE_simple_spread_v3` | `g2` | `transition_naive` | 0.00 | 0.05881 | 100.0% | 100.0% |
| `env:MPE_simple_spread_v3` | `g2` | `transition_naive` | 1.96 | 0.05881 | 96.3% | 100.0% |
| `env:MPE_simple_spread_v3` | `g2` | `env_grouped` | 0.00 | 0.11510 | 100.0% | 100.0% |
| `env:MPE_simple_spread_v3` | `g2` | `env_grouped` | 1.96 | 0.11510 | 92.6% | 100.0% |
| `env:MPE_simple_spread_v3` | `cov_pp` | `transition_naive` | 0.00 | 0.05372 | 100.0% | 100.0% |
| `env:MPE_simple_spread_v3` | `cov_pp` | `transition_naive` | 1.96 | 0.05372 | 96.3% | 100.0% |
| `env:MPE_simple_spread_v3` | `cov_pp` | `env_grouped` | 0.00 | 0.10647 | 100.0% | 100.0% |
| `env:MPE_simple_spread_v3` | `cov_pp` | `env_grouped` | 1.96 | 0.10647 | 92.6% | 100.0% |
| `env:CooperativeMatrixGame` | `g1` | `transition_naive` | 0.00 | 0.02060 | 72.2% | — |
| `env:CooperativeMatrixGame` | `g1` | `transition_naive` | 1.96 | 0.02060 | 66.7% | — |
| `env:CooperativeMatrixGame` | `g1` | `env_grouped` | 0.00 | 0.02037 | 72.2% | — |
| `env:CooperativeMatrixGame` | `g1` | `env_grouped` | 1.96 | 0.02037 | 66.7% | — |
| `env:CooperativeMatrixGame` | `g2` | `transition_naive` | 0.00 | 0.02104 | 72.2% | — |
| `env:CooperativeMatrixGame` | `g2` | `transition_naive` | 1.96 | 0.02104 | 66.7% | — |
| `env:CooperativeMatrixGame` | `g2` | `env_grouped` | 0.00 | 0.02044 | 72.2% | — |
| `env:CooperativeMatrixGame` | `g2` | `env_grouped` | 1.96 | 0.02044 | 66.7% | — |
| `env:CooperativeMatrixGame` | `cov_pp` | `transition_naive` | 0.00 | 0.02038 | 72.2% | — |
| `env:CooperativeMatrixGame` | `cov_pp` | `transition_naive` | 1.96 | 0.02038 | 66.7% | — |
| `env:CooperativeMatrixGame` | `cov_pp` | `env_grouped` | 0.00 | 0.01978 | 72.2% | — |
| `env:CooperativeMatrixGame` | `cov_pp` | `env_grouped` | 1.96 | 0.01978 | 66.7% | — |

## 4. H6 Real-MAPPO Predictive Gate (Non-Prescriptive)

- **M2 (`KL+G1+I2`) beats M1 (`KL+G1`) on `all_marl` (`raw`)**: **FAIL/INCONCLUSIVE**.
- **M3 (`KL+cov_pp`) beats M1 (`KL+G1`) on `all_marl` (`raw`)**: **FAIL/INCONCLUSIVE**.
- **Automated verdict**: **NO_INCREMENTAL_SIGNAL_OVER_M1_DO_NOT_BUILD_OPTIMIZER** — Note that small pilot group counts or noisy CRN evaluation returns require reviewing effect sizes before moving to broader sweeps or optimization changes.
