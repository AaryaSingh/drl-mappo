# Adaptive Joint-Policy Surrogates for Multi-Agent PPO: PR #3 Research Report

> **Scope & Scientific Integrity**: All experiments operate on synthetic single-step binary-action cooperative games with exact expected-return centering (`G_star = J(new) - J(old)`). Neither PR #3 nor Phase 0 alters MAPPO training or establishes long-horizon multi-step RL performance gains. All numerical claims below are computed directly from generated experimental outputs.

## 1. Executive Summary

Evaluated **18,624 candidate configurations** (**12,000 independent `(game, policy)` groups**, **56,064 Monte Carlo batch rows**) using strict candidate-grouped `train / val / test` splits and **2,000 stratified group-cluster bootstrap replicates**. On the untouched held-out `test` partition (`18,864` rows):
- **`cov_pp` (covariance-aware positive-part shrinkage)** reduces RMSE vs `G1` from **0.0358** to **0.0225** (`d_RMSE` = -0.0133 [-0.0152, -0.0114]) and reduces RMSE vs `G2` (**0.0231**, `d_RMSE` = -0.0006 [-0.0009, -0.0003]).
- **Paired shrinkage contrasts**: `cov_pp - pp` `d_RMSE` = -0.00008 [-0.00022, +0.00005]; `cov_pp - fit_global` ($\hat{\lambda}_{\text{fit}} = 0.914$, RMSE **0.0230**) `d_RMSE` = -0.00045 [-0.00069, -0.00022]; `cf_full_cov_pp - cov_pp` `d_RMSE` = +0.00007 [-0.00007, +0.00021]; `adaptive_val_selected` (`eb_tuned`) achieves **0.0225**.
- **High-budget approximate oracle reference** (strictly non-deployable) reaches RMSE **0.0218**.

## 2. Exact Experimental Configuration & Suite Coverage

- **Suite coverage completeness**: `is_complete_phase05=True` | present = `pilot`, `additive_covariance`, `sample_scaling`, `higher_order`, `team_scaling` | missing requested = none | missing canonical = none.
- Partition sizes: `train` = 20,448 rows, `val` = 12,912 rows (used for L2 / EB $\alpha$ / coverage threshold selection), untouched `test` = 22,704 rows.
- Train-fitted parameters: global $\lambda_{\text{fit}} = 0.9135$; learned gate `l2 = 0.001`; validation-tuned EB (`cov_aware=True`, `$\alpha=1.60$`); validation-selected method = `eb_tuned`.
- Full experiment specifications are archived under `configs/phase05/{pilot,additive_covariance,sample_scaling,higher_order,team_scaling}.json`.

## 3. Mathematical Validation

- Maximum team KL matching error across all PR #3 rows: `1.443e-15`.
- Functional ANOVA bound $|R_3| \le \|A_{\ge 3}\|_2 \sqrt{E[U_{\ge 3}^2]}$ satisfaction rate: **100.00%**.
- Joint IS finite-weight validity fraction: **100.00%**.
- Partition leakage check across `group_id` and `trial`: **PASS** (zero overlap across `train`, `val`, `test`).
- Original Phase 0 invariants preserved: `max_abs_kl_error = 4.163e-16`, `oracle_expansion_max_abs_diff = 2.887e-15`.

## 4. Held-Out Predictive Comparison (`M0`, `M1`, `M2`, `M3` on Untouched Test)

| Model | RMSE | MAE | R²_OOS | Cal. Slope | Test FAR (%) | Test FRR (%) | AUROC | AUPRC | Brier | Log-Loss | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `m0_kl` | 0.2155 | 0.1671 | 0.0667 | 0.961 | 100.00 | 0.00 | 0.4972 | 0.2456 | 0.1869 | 0.5610 | 0.0035 |
| `m1_g1_kl` | 0.0357 | 0.0206 | 0.9744 | 0.995 | 5.90 | 1.56 | 0.9945 | 0.9829 | 0.0243 | 0.0906 | 0.0232 |
| `m2_g1_kl_pair` | 0.0230 | 0.0128 | 0.9894 | 0.999 | 3.92 | 1.07 | 0.9976 | 0.9928 | 0.0169 | 0.0606 | 0.0174 |
| `m3_practical_ext` | 0.0225 | 0.0125 | 0.9899 | 0.997 | 3.69 | 1.12 | 0.9975 | 0.9923 | 0.0171 | 0.0613 | 0.0166 |

## 5. Adaptive Shrinkage Findings (Untouched Test Split)

Note: `oracle_approx` and `test_posthoc_global` use oracle interactions or test labels and are **optimistic diagnostic references only**; `fit_stratum` uses simulator-known cell metadata.

| Estimator | Deployment Scope | Mean λ | MAE(λ vs ora) | RMSE [95% CI] | Struct RMSE | Sample RMSE | d_RMSE vs G1 [95% CI] | d_RMSE vs G2 [95% CI] | FAR (%) | FRR (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `g1` | Practical Inference | 0.000 | 0.640 | 0.0358 [0.0335, 0.0381] | 0.0289 | 0.0210 | +0.0000 [+0.0000, +0.0000] | +0.0127 [+0.0107, +0.0147] | 5.26 | 1.69 |
| `shrink_025` | Practical Inference | 0.250 | 0.507 | 0.0304 [0.0286, 0.0322] | 0.0218 | 0.0211 | -0.0054 [-0.0060, -0.0048] | +0.0073 [+0.0060, +0.0087] | 4.73 | 1.47 |
| `shrink_050` | Practical Inference | 0.500 | 0.409 | 0.0261 [0.0247, 0.0276] | 0.0148 | 0.0215 | -0.0097 [-0.0109, -0.0085] | +0.0030 [+0.0022, +0.0038] | 4.07 | 1.27 |
| `shrink_075` | Practical Inference | 0.750 | 0.350 | 0.0235 [0.0222, 0.0250] | 0.0083 | 0.0220 | -0.0123 [-0.0140, -0.0106] | +0.0004 [+0.0001, +0.0007] | 3.56 | 1.19 |
| `g2` | Practical Inference | 1.000 | 0.360 | 0.0231 [0.0218, 0.0246] | 0.0046 | 0.0228 | -0.0127 [-0.0147, -0.0107] | +0.0000 [+0.0000, +0.0000] | 3.50 | 1.21 |
| `naive` | Practical Inference | 0.683 | 0.217 | 0.0227 [0.0214, 0.0241] | 0.0054 | 0.0219 | -0.0131 [-0.0151, -0.0112] | -0.0005 [-0.0006, -0.0003] | 3.47 | 1.16 |
| `pp` | Practical Inference | 0.587 | 0.208 | 0.0226 [0.0214, 0.0241] | 0.0060 | 0.0217 | -0.0132 [-0.0152, -0.0113] | -0.0005 [-0.0007, -0.0003] | 3.43 | 1.16 |
| `cov_pp` | Practical Inference | 0.661 | 0.124 | 0.0225 [0.0213, 0.0239] | 0.0062 | 0.0215 | -0.0133 [-0.0152, -0.0114] | -0.0006 [-0.0009, -0.0003] | 3.54 | 1.16 |
| `cf_half_pp` | Practical Inference | 0.539 | 0.218 | 0.0227 [0.0215, 0.0240] | 0.0067 | 0.0215 | -0.0131 [-0.0150, -0.0113] | -0.0005 [-0.0008, -0.0001] | 3.43 | 1.16 |
| `cf_half_cov_pp` | Practical Inference | 0.626 | 0.143 | 0.0226 [0.0215, 0.0240] | 0.0070 | 0.0212 | -0.0132 [-0.0150, -0.0113] | -0.0005 [-0.0009, -0.0001] | 3.50 | 1.16 |
| `cf_full_pp` | Practical Inference | 0.578 | 0.215 | 0.0227 [0.0215, 0.0241] | 0.0063 | 0.0216 | -0.0131 [-0.0150, -0.0112] | -0.0004 [-0.0008, -0.0001] | 3.43 | 1.17 |
| `cf_full_cov_pp` | Practical Inference | 0.664 | 0.137 | 0.0226 [0.0214, 0.0240] | 0.0063 | 0.0214 | -0.0132 [-0.0151, -0.0113] | -0.0005 [-0.0009, -0.0002] | 3.54 | 1.16 |
| `fit_global` | Practical Inference | 0.914 | 0.342 | 0.0230 [0.0217, 0.0244] | 0.0051 | 0.0225 | -0.0128 [-0.0148, -0.0109] | -0.0002 [-0.0002, -0.0001] | 3.52 | 1.20 |
| `fit_stratum` | Sim. Metadata | 0.664 | 0.259 | 0.0226 [0.0214, 0.0241] | 0.0063 | 0.0220 | -0.0132 [-0.0152, -0.0113] | -0.0005 [-0.0008, -0.0002] | 3.37 | 1.22 |
| `adaptive_learned` | Practical Inference | 0.903 | 0.339 | 0.0229 [0.0217, 0.0244] | 0.0052 | 0.0224 | -0.0129 [-0.0148, -0.0110] | -0.0002 [-0.0003, -0.0001] | 3.50 | 1.20 |
| `eb_tuned` | Practical Inference | 0.644 | 0.123 | 0.0225 [0.0214, 0.0239] | 0.0064 | 0.0214 | -0.0133 [-0.0152, -0.0114] | -0.0006 [-0.0009, -0.0003] | 3.54 | 1.16 |
| `adaptive_val_selected` | Practical Inference | 0.644 | 0.123 | 0.0225 [0.0214, 0.0239] | 0.0064 | 0.0214 | -0.0133 [-0.0152, -0.0114] | -0.0006 [-0.0009, -0.0003] | 3.54 | 1.16 |
| `oracle_approx` | Oracle/Post-hoc REF ONLY | 0.640 | 0.000 | 0.0218 [0.0206, 0.0231] | 0.0044 | 0.0212 | -0.0140 [-0.0159, -0.0122] | -0.0014 [-0.0018, -0.0010] | 3.52 | 1.15 |
| `test_posthoc_global` | Oracle/Post-hoc REF ONLY | 0.980 | 0.353 | 0.0231 [0.0218, 0.0245] | 0.0046 | 0.0227 | -0.0127 [-0.0148, -0.0108] | -0.0001 [-0.0001, -0.0000] | 3.50 | 1.19 |

![Bias-variance crossover across sample budgets and regimes](figures/fig1_bias_variance_crossover.png)

![Adaptive coefficient reliability across SNR](figures/fig3_adaptive_coefficient_reliability.png)

## 6. Additive Control-Variate Findings

Controlled additive Bernoulli experiments ($I_2 = R_3 = 0$) with strictly improving per-agent steps $w_i \Delta_i > 0$:

| Regime (all norm) | Analytical c12 | Empirical c12 | Corr(ana, emp) | G1 MSE | G2 MSE | PP MSE | Cov-PP MSE | CF-Full-Cov MSE | Oracle-Cov MSE | Cov-PP % vs G1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `uniform` | +0.0000 | -0.0014 | — | 0.000844 | 0.001057 | 0.000919 | 0.000918 | 0.000931 | 0.000844 | +8.7% |
| `reward_aligned` | -0.0663 | -0.0690 | 0.742 | 0.000636 | 0.000392 | 0.000507 | 0.000394 | 0.000403 | 0.000391 | -38.0% |
| `reward_opposed` | +0.1341 | +0.1311 | 0.802 | 0.000898 | 0.001959 | 0.001309 | 0.001156 | 0.001152 | 0.000898 | +28.8% |
| `mixed` | +0.0331 | +0.0329 | 0.771 | 0.000818 | 0.001152 | 0.000928 | 0.000893 | 0.000879 | 0.000809 | +9.2% |

![Additive control-variate covariance proposition](figures/fig2_additive_control_variate.png)

## 7. Cross-Fitting & Interval Coverage Findings (`same_batch` vs `cf_half` vs `cf_full`)

- Same-batch `cov_pp` RMSE = **0.0225** vs `cf_full_cov_pp` RMSE = **0.0226** (paired `d_RMSE` = +0.00007 [-0.00007, +0.00021]) and `cf_half_cov_pp` RMSE = **0.0226** (`cf_full - cf_half` paired `d_RMSE` = -0.00005 [-0.00014, +0.00004]).
- Coefficient estimation MAE vs approximate oracle: `cov_pp` = **0.124**, `cf_half_cov_pp` = **0.143**, `cf_full_cov_pp` = **0.137**.
- Unequal 25/75 fold check (`144` candidates, `B_A=32`, `B_B=96`): `cf_half_cov` RMSE = **0.0315** vs `cf_full_cov` RMSE = **0.0318**.

### Empirical 95% Interval Coverage (`|pred - true_gain| <= 1.96 * SE`: Plug-In vs Transition Bootstrap SE)

| Scope | Samples | Estimator | SE Type | Batches | Mean SE | Empirical 95% Coverage (%) |
|---|---:|---|---|---:|---:|---:|
| `all_ordinary_test` | `all` | `g1` | `plugin` | 18864 | 0.01449 | 74.28% |
| `all_ordinary_test` | `all` | `g2` | `plugin` | 18864 | 0.01542 | 94.17% |
| `all_ordinary_test` | `all` | `pp` | `plugin` | 18864 | 0.01480 | 93.82% |
| `all_ordinary_test` | `all` | `cov_pp` | `plugin` | 18864 | 0.01459 | 93.61% |
| `all_ordinary_test` | `all` | `cf_half_cov_pp` | `plugin` | 18864 | 0.01465 | 93.48% |
| `all_ordinary_test` | `all` | `cf_full_cov_pp` | `plugin` | 18864 | 0.01472 | 93.65% |
| `all_ordinary_test` | `all` | `fit_global` | `plugin` | 18864 | 0.01528 | 93.51% |
| `all_ordinary_test` | `all` | `eb_tuned` | `plugin` | 18864 | 0.01456 | 93.55% |
| `finite_boot_test` | `all` | `cov_pp` | `boot_trans` | 14976 | 0.01588 | 93.28% |
| `finite_boot_test` | `all` | `cf_full_cov_pp` | `boot_trans` | 14976 | 0.01590 | 93.32% |
| `matched_boot_subset` | `all` | `cov_pp` | `plugin` | 14976 | 0.01550 | 93.31% |
| `matched_boot_subset` | `all` | `cf_full_cov_pp` | `plugin` | 14976 | 0.01564 | 93.31% |
| `matched_boot_subset` | `128` | `cf_full_cov_pp` | `plugin` | 2304 | 0.03976 | 93.40% |
| `matched_boot_subset` | `128` | `cf_full_cov_pp` | `boot_trans` | 2304 | 0.03981 | 93.49% |
| `matched_boot_subset` | `512` | `cf_full_cov_pp` | `plugin` | 1728 | 0.01802 | 93.81% |
| `matched_boot_subset` | `512` | `cf_full_cov_pp` | `boot_trans` | 1728 | 0.01833 | 94.27% |
| `matched_boot_subset` | `1024` | `cf_full_cov_pp` | `plugin` | 4608 | 0.01526 | 93.82% |
| `matched_boot_subset` | `1024` | `cf_full_cov_pp` | `boot_trans` | 4608 | 0.01574 | 94.08% |
| `matched_boot_subset` | `4096` | `cf_full_cov_pp` | `plugin` | 4608 | 0.00773 | 92.08% |
| `matched_boot_subset` | `4096` | `cf_full_cov_pp` | `boot_trans` | 4608 | 0.00792 | 91.99% |
| `matched_boot_subset` | `16384` | `cf_full_cov_pp` | `plugin` | 1728 | 0.00324 | 94.62% |
| `matched_boot_subset` | `16384` | `cf_full_cov_pp` | `boot_trans` | 1728 | 0.00328 | 93.69% |

## 8. Higher-Order Truncation Findings

| Regime | Topology | Batches | Mean |R3| | P95 |R3| | Mean ANOVA Bound | Bound Sat. (%) | Median |R3|/|I2| (n valid) | Frac(I2*R3 < 0) | Frac Destructive |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pairwise` | `chain` | 9952 | 0.00000 | 0.00000 | 0.00000 | 100.00 | 0.000 (6448) | 0.0% | 0.6% |
| `pairwise` | `clusters` | 8512 | 0.00000 | 0.00000 | 0.00000 | 100.00 | 0.000 (5728) | 0.0% | 0.3% |
| `pairwise` | `dense` | 9952 | 0.00000 | 0.00000 | 0.00000 | 100.00 | 0.000 (6448) | 0.0% | 0.8% |
| `threeway (t=1)` | `chain` | 3184 | 0.00193 | 0.01176 | 0.01731 | 100.00 | 0.058 (3184) | 51.2% | 1.5% |
| `threeway (t=1)` | `clusters` | 3184 | 0.00195 | 0.01025 | 0.01755 | 100.00 | 0.070 (3184) | 50.7% | 1.0% |
| `threeway (t=1)` | `dense` | 3184 | 0.00168 | 0.00877 | 0.01679 | 100.00 | 0.070 (3184) | 51.1% | 1.1% |
| `strong_threeway (t>1)` | `chain` | 1504 | 0.00564 | 0.02496 | 0.03227 | 100.00 | 0.126 (1504) | 53.5% | 1.6% |
| `strong_threeway (t>1)` | `clusters` | 1024 | 0.00498 | 0.02381 | 0.03245 | 100.00 | 0.123 (1024) | 50.4% | 0.8% |
| `strong_threeway (t>1)` | `dense` | 1504 | 0.00466 | 0.01976 | 0.02918 | 100.00 | 0.102 (1504) | 47.6% | 2.7% |
| `fourway (q>0)` | `chain` | 1024 | 0.00523 | 0.02329 | 0.03793 | 100.00 | 0.198 (1024) | 54.3% | 0.8% |
| `fourway (q>0)` | `clusters` | 1024 | 0.00461 | 0.02224 | 0.03894 | 100.00 | 0.161 (1024) | 49.6% | 1.2% |
| `fourway (q>0)` | `dense` | 1024 | 0.00481 | 0.02181 | 0.03659 | 100.00 | 0.151 (1024) | 50.0% | 1.2% |

![Higher-order truncation remainder and ANOVA bound](figures/fig5_higher_order_truncation.png)

## 9. Destructive-Interference & Matched-Coverage Decision Results

| Subset | Estimator | Harm Cands (low?) | FAR (%) [95% CI] | FRR (%) | Coverage (%) | Mean Acc. Gain | Acc. Harmful Mag. |
|---|---|---:|---:|---:|---:|---:|---:|
| All test | `g1` | 791 (no) | 5.26 [4.13, 6.57] | 1.69 | 75.2 | +0.2388 | 0.0211 |
| All test | `shrink_050` | 791 (no) | 4.07 [3.09, 5.19] | 1.27 | 75.2 | +0.2390 | 0.0158 |
| All test | `g2` | 791 (no) | 3.50 [2.67, 4.41] | 1.21 | 75.1 | +0.2395 | 0.0134 |
| All test | `pp` | 791 (no) | 3.43 [2.63, 4.31] | 1.16 | 75.1 | +0.2394 | 0.0153 |
| All test | `cov_pp` | 791 (no) | 3.54 [2.69, 4.42] | 1.16 | 75.1 | +0.2393 | 0.0133 |
| All test | `cf_full_cov_pp` | 791 (no) | 3.54 [2.69, 4.45] | 1.16 | 75.1 | +0.2393 | 0.0136 |
| All test | `fit_global` | 791 (no) | 3.52 [2.68, 4.42] | 1.20 | 75.1 | +0.2394 | 0.0137 |
| Destructive (G1>0,G*<0) | `g1` | 27 (no) | 71.62 [59.74, 82.00] | — | 71.6 | -0.0201 | 0.0201 |
| Destructive (G1>0,G*<0) | `shrink_050` | 27 (no) | 45.27 [30.52, 59.80] | — | 45.3 | -0.0131 | 0.0131 |
| Destructive (G1>0,G*<0) | `g2` | 27 (no) | 22.97 [11.94, 35.49] | — | 23.0 | -0.0046 | 0.0046 |
| Destructive (G1>0,G*<0) | `pp` | 27 (no) | 23.65 [12.76, 36.42] | — | 23.6 | -0.0055 | 0.0055 |
| Destructive (G1>0,G*<0) | `cov_pp` | 27 (no) | 23.65 [12.76, 36.42] | — | 23.6 | -0.0055 | 0.0055 |
| Destructive (G1>0,G*<0) | `cf_full_cov_pp` | 27 (no) | 24.32 [13.04, 37.68] | — | 24.3 | -0.0055 | 0.0055 |
| Destructive (G1>0,G*<0) | `fit_global` | 27 (no) | 27.70 [15.57, 40.17] | — | 27.7 | -0.0062 | 0.0062 |
| Gradient stress (sep.) | `g1` | 40 (no) | 98.75 [95.56, 100.00] | 0.00 | 100.0 | +0.6254 | 0.0938 |
| Gradient stress (sep.) | `shrink_050` | 40 (no) | 75.00 [61.76, 86.67] | 0.00 | 99.5 | +0.6294 | 0.0687 |
| Gradient stress (sep.) | `g2` | 40 (no) | 8.75 [2.78, 16.22] | 0.05 | 98.0 | +0.6397 | 0.0127 |
| Gradient stress (sep.) | `pp` | 40 (no) | 8.75 [2.78, 16.22] | 0.05 | 98.0 | +0.6397 | 0.0127 |
| Gradient stress (sep.) | `cov_pp` | 40 (no) | 8.75 [2.78, 16.22] | 0.05 | 98.0 | +0.6397 | 0.0127 |
| Gradient stress (sep.) | `cf_full_cov_pp` | 40 (no) | 8.75 [2.78, 16.22] | 0.05 | 98.0 | +0.6397 | 0.0127 |
| Gradient stress (sep.) | `fit_global` | 40 (no) | 17.50 [8.14, 27.78] | 0.03 | 98.3 | +0.6383 | 0.0240 |

### Matched-Coverage Threshold Transfer (`val` -> untouched `test` matching `G2` coverage)

| Estimator | Val Threshold τ | Test Coverage (%) | Test FAR (%) | Test FRR (%) | Test Mean Acc. Gain |
|---|---:|---:|---:|---:|---:|
| `g1` | +0.00062 | 75.04 | 4.97 | 1.76 | +0.2392 |
| `g2` | +0.00004 | 75.07 | 3.43 | 1.21 | +0.2395 |
| `pp` | +0.00003 | 75.10 | 3.41 | 1.16 | +0.2394 |
| `cov_pp` | +0.00009 | 75.11 | 3.45 | 1.16 | +0.2394 |
| `cf_full_cov_pp` | +0.00022 | 75.07 | 3.30 | 1.17 | +0.2395 |
| `fit_global` | +0.00026 | 75.04 | 3.37 | 1.23 | +0.2396 |
| `eb_tuned` | +0.00006 | 75.12 | 3.47 | 1.16 | +0.2393 |

### Uncertainty-Penalized Acceptance Scores (`pred - c * SE > 0`, `all_test`)

| Estimator | SE Type | c | n | Coverage (%) | FAR (%) | FRR (%) | Mean Acc. Gain |
|---|---|---:|---:|---:|---:|---:|---:|
| `g1` | `plugin` | 0.00 | 22704 | 79.36 | 6.83 | 1.34 | +0.3211 |
| `g1` | `plugin` | 0.50 | 22704 | 78.39 | 4.84 | 2.04 | +0.3251 |
| `g1` | `plugin` | 1.00 | 22704 | 77.65 | 3.77 | 2.69 | +0.3281 |
| `g1` | `plugin` | 1.96 | 22704 | 75.97 | 2.26 | 4.42 | +0.3347 |
| `g2` | `plugin` | 0.00 | 22704 | 78.97 | 3.58 | 0.96 | +0.3235 |
| `g2` | `plugin` | 0.50 | 22704 | 77.99 | 1.53 | 1.67 | +0.3275 |
| `g2` | `plugin` | 1.00 | 22704 | 77.10 | 0.61 | 2.54 | +0.3310 |
| `g2` | `plugin` | 1.96 | 22704 | 75.58 | 0.08 | 4.33 | +0.3370 |
| `cov_pp` | `plugin` | 0.00 | 22704 | 79.01 | 3.63 | 0.93 | +0.3233 |
| `cov_pp` | `plugin` | 0.50 | 22704 | 78.05 | 1.76 | 1.65 | +0.3272 |
| `cov_pp` | `plugin` | 1.00 | 22704 | 77.17 | 0.71 | 2.48 | +0.3307 |
| `cov_pp` | `plugin` | 1.96 | 22704 | 75.67 | 0.10 | 4.22 | +0.3367 |
| `cov_pp` | `boot_trans` | 0.00 | 18816 | 79.77 | 3.80 | 0.93 | +0.3375 |
| `cov_pp` | `boot_trans` | 0.50 | 18816 | 78.84 | 1.78 | 1.58 | +0.3414 |
| `cov_pp` | `boot_trans` | 1.00 | 18816 | 78.00 | 0.73 | 2.37 | +0.3448 |
| `cov_pp` | `boot_trans` | 1.96 | 18816 | 76.44 | 0.08 | 4.16 | +0.3512 |
| `cf_full_cov_pp` | `plugin` | 0.00 | 22704 | 79.01 | 3.63 | 0.93 | +0.3233 |
| `cf_full_cov_pp` | `plugin` | 0.50 | 22704 | 78.07 | 1.74 | 1.62 | +0.3272 |
| `cf_full_cov_pp` | `plugin` | 1.00 | 22704 | 77.18 | 0.80 | 2.49 | +0.3307 |
| `cf_full_cov_pp` | `plugin` | 1.96 | 22704 | 75.63 | 0.13 | 4.28 | +0.3368 |
| `cf_full_cov_pp` | `boot_trans` | 0.00 | 18816 | 79.77 | 3.78 | 0.92 | +0.3375 |
| `cf_full_cov_pp` | `boot_trans` | 0.50 | 18816 | 78.84 | 1.73 | 1.57 | +0.3414 |
| `cf_full_cov_pp` | `boot_trans` | 1.00 | 18816 | 77.95 | 0.68 | 2.41 | +0.3450 |
| `cf_full_cov_pp` | `boot_trans` | 1.96 | 18816 | 76.39 | 0.08 | 4.22 | +0.3513 |

![Destructive interference and risk-coverage curves](figures/fig4_destructive_interference.png)

## 10. Team-Size (`N=2..64`), KL Scaling & Sample-Size Scaling

Note: Exploratory `team_scaling` sweep (`3` test candidates per fine `(topology, game, direction, samples)` cell; `216` batches per row); suitable for global `N` and `alpha_kl` scaling trends rather than standalone fine-cell inference.

| KL Regime | Norm | N | Batches | Mean chi2_sum | Oracle G1 RMSE | Oracle G2 RMSE | G1 RMSE | G2 RMSE | Cov-PP RMSE [95% CI] | Joint-IS Valid (%) | ESS/B |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fixed_team` | `coeff` | 2 | 216 | 0.097 | 0.0240 | 0.0000 | 0.0247 | 0.0100 | 0.0098 [0.0084, 0.0114] | 100.0 | 0.911 |
| `fixed_team` | `coeff` | 4 | 216 | 0.099 | 0.0167 | 0.0012 | 0.0192 | 0.0101 | 0.0100 [0.0086, 0.0114] | 100.0 | 0.908 |
| `fixed_team` | `coeff` | 8 | 216 | 0.099 | 0.0099 | 0.0005 | 0.0170 | 0.0133 | 0.0131 [0.0115, 0.0148] | 100.0 | 0.907 |
| `fixed_team` | `coeff` | 16 | 216 | 0.099 | 0.0051 | 0.0002 | 0.0127 | 0.0110 | 0.0112 [0.0098, 0.0125] | 100.0 | 0.906 |
| `fixed_team` | `coeff` | 32 | 216 | 0.100 | 0.0026 | 0.0001 | 0.0116 | 0.0124 | 0.0119 [0.0103, 0.0134] | 100.0 | 0.905 |
| `fixed_team` | `coeff` | 64 | 216 | 0.100 | 0.0012 | 0.0000 | 0.0113 | 0.0119 | 0.0113 [0.0102, 0.0124] | 100.0 | 0.905 |
| `fixed_team` | `unit_var` | 2 | 216 | 0.097 | 0.0203 | 0.0000 | 0.0227 | 0.0088 | 0.0086 [0.0073, 0.0100] | 100.0 | 0.911 |
| `fixed_team` | `unit_var` | 4 | 216 | 0.099 | 0.0112 | 0.0007 | 0.0122 | 0.0075 | 0.0074 [0.0066, 0.0082] | 100.0 | 0.908 |
| `fixed_team` | `unit_var` | 8 | 216 | 0.099 | 0.0067 | 0.0003 | 0.0101 | 0.0084 | 0.0083 [0.0072, 0.0095] | 100.0 | 0.907 |
| `fixed_team` | `unit_var` | 16 | 216 | 0.099 | 0.0032 | 0.0001 | 0.0100 | 0.0094 | 0.0095 [0.0084, 0.0106] | 100.0 | 0.906 |
| `fixed_team` | `unit_var` | 32 | 216 | 0.100 | 0.0017 | 0.0000 | 0.0096 | 0.0097 | 0.0095 [0.0084, 0.0107] | 100.0 | 0.905 |
| `fixed_team` | `unit_var` | 64 | 216 | 0.100 | 0.0008 | 0.0000 | 0.0086 | 0.0089 | 0.0088 [0.0077, 0.0100] | 100.0 | 0.905 |
| `mean_agent` | `coeff` | 2 | 216 | 0.025 | 0.0065 | 0.0000 | 0.0079 | 0.0045 | 0.0044 [0.0040, 0.0049] | 100.0 | 0.976 |
| `mean_agent` | `coeff` | 4 | 216 | 0.050 | 0.0087 | 0.0004 | 0.0112 | 0.0074 | 0.0073 [0.0066, 0.0081] | 100.0 | 0.952 |
| `mean_agent` | `coeff` | 8 | 216 | 0.100 | 0.0087 | 0.0004 | 0.0137 | 0.0103 | 0.0101 [0.0089, 0.0113] | 100.0 | 0.906 |
| `mean_agent` | `coeff` | 16 | 216 | 0.199 | 0.0078 | 0.0004 | 0.0175 | 0.0165 | 0.0162 [0.0142, 0.0181] | 100.0 | 0.822 |
| `mean_agent` | `coeff` | 32 | 216 | 0.397 | 0.0100 | 0.0005 | 0.0267 | 0.0265 | 0.0259 [0.0230, 0.0286] | 100.0 | 0.677 |
| `mean_agent` | `coeff` | 64 | 216 | 0.796 | 0.0117 | 0.0006 | 0.0358 | 0.0379 | 0.0336 [0.0299, 0.0372] | 100.0 | 0.457 |
| `mean_agent` | `unit_var` | 2 | 216 | 0.025 | 0.0051 | 0.0000 | 0.0072 | 0.0044 | 0.0043 [0.0035, 0.0051] | 100.0 | 0.976 |
| `mean_agent` | `unit_var` | 4 | 216 | 0.050 | 0.0056 | 0.0003 | 0.0079 | 0.0055 | 0.0055 [0.0048, 0.0062] | 100.0 | 0.952 |
| `mean_agent` | `unit_var` | 8 | 216 | 0.100 | 0.0058 | 0.0003 | 0.0101 | 0.0091 | 0.0090 [0.0080, 0.0101] | 100.0 | 0.906 |
| `mean_agent` | `unit_var` | 16 | 216 | 0.199 | 0.0051 | 0.0003 | 0.0134 | 0.0130 | 0.0125 [0.0109, 0.0140] | 100.0 | 0.823 |
| `mean_agent` | `unit_var` | 32 | 216 | 0.397 | 0.0066 | 0.0003 | 0.0196 | 0.0206 | 0.0200 [0.0177, 0.0223] | 100.0 | 0.681 |
| `mean_agent` | `unit_var` | 64 | 216 | 0.796 | 0.0075 | 0.0004 | 0.0267 | 0.0349 | 0.0298 [0.0261, 0.0333] | 100.0 | 0.463 |
| `sqrt_n` | `coeff` | 2 | 216 | 0.050 | 0.0127 | 0.0000 | 0.0139 | 0.0069 | 0.0069 [0.0058, 0.0080] | 100.0 | 0.953 |
| `sqrt_n` | `coeff` | 4 | 216 | 0.070 | 0.0099 | 0.0006 | 0.0125 | 0.0092 | 0.0091 [0.0079, 0.0102] | 100.0 | 0.933 |
| `sqrt_n` | `coeff` | 8 | 216 | 0.099 | 0.0105 | 0.0005 | 0.0159 | 0.0112 | 0.0111 [0.0097, 0.0126] | 100.0 | 0.907 |
| `sqrt_n` | `coeff` | 16 | 216 | 0.141 | 0.0067 | 0.0004 | 0.0150 | 0.0145 | 0.0141 [0.0128, 0.0155] | 100.0 | 0.870 |
| `sqrt_n` | `coeff` | 32 | 216 | 0.199 | 0.0049 | 0.0002 | 0.0168 | 0.0179 | 0.0171 [0.0148, 0.0198] | 100.0 | 0.821 |
| `sqrt_n` | `coeff` | 64 | 216 | 0.282 | 0.0050 | 0.0001 | 0.0212 | 0.0228 | 0.0216 [0.0194, 0.0239] | 100.0 | 0.754 |
| `sqrt_n` | `unit_var` | 2 | 216 | 0.050 | 0.0104 | 0.0000 | 0.0127 | 0.0070 | 0.0069 [0.0057, 0.0083] | 100.0 | 0.952 |
| `sqrt_n` | `unit_var` | 4 | 216 | 0.070 | 0.0067 | 0.0004 | 0.0098 | 0.0070 | 0.0068 [0.0060, 0.0077] | 100.0 | 0.933 |
| `sqrt_n` | `unit_var` | 8 | 216 | 0.099 | 0.0065 | 0.0003 | 0.0107 | 0.0089 | 0.0090 [0.0080, 0.0100] | 100.0 | 0.907 |
| `sqrt_n` | `unit_var` | 16 | 216 | 0.141 | 0.0045 | 0.0002 | 0.0107 | 0.0105 | 0.0101 [0.0085, 0.0121] | 100.0 | 0.870 |
| `sqrt_n` | `unit_var` | 32 | 216 | 0.199 | 0.0031 | 0.0001 | 0.0136 | 0.0147 | 0.0137 [0.0122, 0.0152] | 100.0 | 0.821 |
| `sqrt_n` | `unit_var` | 64 | 216 | 0.282 | 0.0032 | 0.0001 | 0.0152 | 0.0163 | 0.0154 [0.0135, 0.0172] | 100.0 | 0.756 |

![Team-size and KL scaling](figures/fig6_team_size_kl_scaling.png)

## 11. Computational Overhead

| N | B | G1 (ms) | G2 Prefix (ms) | Cov+Shrink (ms) | Cross-Fit (ms) | Unit-Var Norm (ms) | Cov-Shrink Throughput (tr/s) | Peak Mem KB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 128 | 0.019 | 0.038 | 0.095 | 0.205 | 0.064 | 1,342,662 | 11.4 |
| 2 | 512 | 0.022 | 0.046 | 0.104 | 0.217 | 0.064 | 4,905,392 | 41.4 |
| 2 | 1024 | 0.029 | 0.058 | 0.118 | 0.282 | 0.064 | 8,665,709 | 81.4 |
| 2 | 4096 | 0.078 | 0.127 | 0.212 | 0.310 | 0.064 | 19,328,334 | 321.4 |
| 2 | 16384 | 0.233 | 0.355 | 0.435 | 0.595 | 0.064 | 37,693,214 | 1281.4 |
| 4 | 128 | 0.018 | 0.041 | 0.099 | 0.226 | 0.168 | 1,289,674 | 23.9 |
| 4 | 512 | 0.027 | 0.063 | 0.171 | 0.241 | 0.168 | 2,990,497 | 89.9 |
| 4 | 1024 | 0.039 | 0.087 | 0.146 | 0.271 | 0.168 | 7,031,767 | 177.9 |
| 4 | 4096 | 0.112 | 0.243 | 0.304 | 0.444 | 0.168 | 13,458,934 | 641.9 |
| 4 | 16384 | 0.418 | 0.957 | 1.054 | 1.191 | 0.168 | 15,547,661 | 2177.9 |
| 8 | 128 | 0.020 | 0.046 | 0.102 | 0.214 | 0.509 | 1,254,901 | 47.9 |
| 8 | 512 | 0.034 | 0.078 | 0.139 | 0.261 | 0.509 | 3,681,255 | 185.9 |
| 8 | 1024 | 0.054 | 0.130 | 0.212 | 0.311 | 0.509 | 4,837,787 | 369.9 |
| 8 | 4096 | 0.161 | 0.373 | 0.448 | 0.606 | 0.509 | 9,140,303 | 1153.9 |
| 8 | 16384 | 0.598 | 1.454 | 1.610 | 1.696 | 0.509 | 10,179,292 | 4225.9 |
| 16 | 128 | 0.024 | 0.052 | 0.111 | 0.222 | 1.965 | 1,155,755 | 95.9 |
| 16 | 512 | 0.051 | 0.114 | 0.174 | 0.289 | 1.965 | 2,943,936 | 377.9 |
| 16 | 1024 | 0.084 | 0.180 | 0.246 | 0.395 | 1.965 | 4,154,851 | 641.9 |
| 16 | 4096 | 0.283 | 0.623 | 0.694 | 0.822 | 1.965 | 5,903,079 | 2177.9 |
| 16 | 16384 | 1.086 | 2.546 | 2.653 | 2.725 | 1.965 | 6,174,487 | 8321.9 |
| 32 | 128 | 0.032 | 0.071 | 0.128 | 0.239 | 7.837 | 1,003,268 | 191.9 |
| 32 | 512 | 0.113 | 0.186 | 0.244 | 0.350 | 7.837 | 2,098,361 | 641.8 |
| 32 | 1024 | 0.146 | 0.326 | 0.391 | 0.510 | 7.837 | 2,621,158 | 1153.8 |
| 32 | 4096 | 0.528 | 1.233 | 1.251 | 1.497 | 7.837 | 3,274,508 | 4225.8 |
| 32 | 16384 | 2.236 | 4.897 | 5.091 | 5.475 | 7.837 | 3,217,991 | 16513.8 |
| 64 | 128 | 0.049 | 0.110 | 0.174 | 0.270 | 31.003 | 734,403 | 383.9 |
| 64 | 512 | 0.151 | 0.320 | 0.377 | 0.486 | 31.003 | 1,358,393 | 1153.9 |
| 64 | 1024 | 0.307 | 0.598 | 0.663 | 0.800 | 31.003 | 1,545,271 | 2177.9 |
| 64 | 4096 | 1.032 | 2.264 | 2.428 | 2.689 | 31.003 | 1,686,928 | 8321.9 |
| 64 | 16384 | 5.673 | 11.397 | 10.418 | 12.446 | 31.003 | 1,572,675 | 32897.9 |

## 12. Negative Results & Failure Regimes

- **Exact destructive-interference / FAR trade-off**: On `destructive_interference` ($G_1 > 0, G^* < 0$), shrinking negative $\hat{I}_2$ toward zero pulls predictions upward; `cov_pp` FAR is **23.65%** vs `g2` **22.97%** and `g1` **71.62%**.
- **Strata where `cov_pp` exceeds `g1` RMSE (`4` examined marginal strata)**: `agents=32` (+0.0003), `agents=64` (+0.0008), `coupling=0.0` (+0.0003), `game_regime=additive` (+0.0003)
- **Strata where `cov_pp` exceeds `pp` RMSE (`8` marginal strata)**: `samples=4096` (+0.00001), `agents=6` (+0.00009), `agents=32` (+0.00004), `agents=64` (+0.00001), `kl_regime=mean_agent` (+0.00001), `game_regime=fourway` (+0.00001)
- **Naive plug-in over-shrinkage in additive games**: At $I_2 = 0$, `naive` retains $\lambda_{\text{naive}} \approx 0.34$ noise, whereas `pp`/`cov_pp` trims noisy $\hat{I}_2$ strongly (additive test RMSE: `g1`=0.0207, `cov_pp`=0.0210).

## 13. Statistical Limitations

- **Single-step exact-advantage setting**: Synthetic experiments eliminate critic bias and state-visitation shift; multi-step RL will add both error sources.
- **Nested sample & shared-game dependence**: Sample budgets `128..16384` share nested prefix transitions within each candidate replicate, and `coeff`/`unit_var` share `group_id`; bootstrap intervals resample by `group_id`, preserving all dependencies but bounded by the number of independent groups.
- **Exploratory cell counts & interval undercoverage**: Fine `(N, topology, game, direction, samples)` cells in `team_scaling` use `test_trials=3`, so cell-level estimates remain exploratory unless replicated; additionally, plug-in and transition-bootstrap 95% intervals treat truncation conservatively/approximately and empirically undercover nominal 95% (`cov_pp` plug-in = **93.61%**, `cf_full_cov_pp` transition-boot = **93.32%**).
- **Novelty caveat**: Joint KL trust regions and higher-order ratio expansions already appear in MAPPO/HAPPO/CoPPO and recent work (`arXiv:2508.10340`, `arXiv:2611.07495`); any contribution here is strictly confined to statistical bias-variance adaptive shrinkage and dual covariance control-variate effects.

## 14. Programmatic Research Decision Gates (Non-Prescriptive)

- **Suite completeness & validation gate**: `is_complete_phase05=True`, `validation_ok=True` (**PASS**).
- **Estimation accuracy gate (`cov_pp` vs `G1`, `G2`, `fit_global` on untouched test)**: vs `G1` **PASS** (-0.0133 [-0.0152, -0.0114]), vs `G2` **PASS** (-0.0006 [-0.0009, -0.0003]), vs `fit_global` **PASS** (-0.00045 [-0.00069, -0.00022]).
- **Covariance mechanism gate**: controlled `reward_aligned` (`I2=0`) `cov_pp < G1` & `pp` = **PASS**; overall factorial `cov_pp - pp` `d_RMSE` = -0.00008 [-0.00022, +0.00005] (**NULL_OR_TIE**).
- **Cross-fitting gate (`cf_full_cov_pp - cov_pp`)**: paired `d_RMSE` = +0.00007 [-0.00007, +0.00021] (**NULL_OR_TIE**).
- **Matched-coverage decision & uncertainty gate**: matched FAR `cov_pp < G1` = **PASS**, `cov_pp < G2` = **TIE_OR_WORSE**; empirical 95% coverage: `cov_pp` plug-in = **93.61%**, `cf_full_cov_pp` transition-boot = **93.32%**.
- **Programmatic gate classification**: **`MIXED_ESTIMATION_PASS_DECISION_CAVEAT`** — Core estimation accuracy gates (`cov_pp` vs `G1`, `G2`, and `fit_global`) and the controlled `reward_aligned` covariance proposition passed, while overall matched-coverage FAR vs `G2` and cross-fitting vs same-batch RMSE are tied/indistinguishable and nominal 95% intervals slightly undercover (~93.3%–93.6%). Active shrinkage/rejection (`PR #5`) is NOT justified by current decision evidence; whether to perform a passive, non-invasive logging check in MAPPO (`PR #4`) to measure signal survival under critic error and state-visitation shift remains a manual research decision.
