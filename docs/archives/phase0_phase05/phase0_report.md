# IA-MAPPO Statistical Analysis Report

> **Scope & Non-Claims**: This report summarizes automated statistical checks on synthetic single-step binary-action games (`Phase 0` and optional `Phase 0.5`). These experiments test ratio-estimator behavior under exact expected-return centering and do **not** establish actual MAPPO training performance improvements.

## 1. Automated Statistical Summary

Across **3,456 candidate policies** (**10,368 Monte Carlo batches**, 3 replicates per candidate, 1024 samples per batch), replacing `G1` with `G2` reduces overall RMSE from **0.0556** (95% cluster CI [0.0533, 0.0579]) to **0.0238** (95% CI [0.0231, 0.0245]), with paired `d_MAE(G2 - G1)` = **-0.0130 [-0.0138, -0.0122]** and `d_RMSE(G2 - G1)` = **-0.0318 [-0.0342, -0.0295]**. Overall False Acceptance Rate (FAR, across 879 harmful candidates / 2637 batches) reduces from **4.40%** to **3.07%** (`d_FAR` = -1.33 [-2.24, -0.51] pp).

**Observed stratum and cell patterns (computed directly from the supplied data):**
- **Cell-level heterogeneity (`288` cells)**: `G2` exhibits higher RMSE than `G1` in **88 / 288** cells (30.6%) and higher MAE in **74 / 288** cells. After Benjamini–Hochberg FDR adjustment across all cells (`q < 0.05`), `G2` has significantly lower MAE in **53** cells and significantly higher MAE in **1** cells (exploratory unadjusted 95% CIs exclude zero in 115 better / 11 worse cells).
- **Observed team-size trend (`N=2` vs `N=16`)**: At `N=2`, `G2` reduces RMSE from **0.0823** to **0.0185** (`oracle_g1` RMSE = **0.0803**). At `N=16`, `G2` reduces RMSE from **0.0295** to **0.0260** (`oracle_g1` RMSE = **0.0181**, `G2` sampling RMSE = **0.0260**) and increases FAR from **6.73%** to **7.05%** (`d_FAR` = +0.32 [-0.91, +1.52] pp).
- **Additive games (`c=0, t=0`)**: `oracle_g1` RMSE is **0.0000**, while `G2` increases RMSE from **0.0132** to **0.0149** (`d_MAE` = +0.0010 [+0.0007, +0.0012]).
- **Gradient-aligned direction**: `G2` reduces harmful-candidate FAR from **100.00%** to **8.33%** (`oracle_g2` FAR = **0.00%**) (**LOW SUPPORT: only 4 distinct harmful candidates across 12 batches — treat as exploratory/fragile**).

### Methodological Note on Observed Scaling
- In this synthetic benchmark, policy candidates match a fixed **team** KL budget (`KL(old || new)`) and edge weights scale by $1/\sqrt{|E|}$ (`chain`: $|E|=N-1$, `dense`: $|E|=N(N-1)/2$). Under homogeneous updates $u_i = O(N^{-1/2})$, individual pairwise products scale as $u_i u_j = O(N^{-1})$, whereas aggregate interaction magnitude depends on topology, coefficient normalization, update alignment, and sign cancellation—so any observed decrease in `oracle_g1` error with $N$ is specific to this construction rather than a universal $O(1/N)$ theorem.
- In additive games (`oracle_pair = 0`), $\mathrm{MSE}(\hat{G}_2) - \mathrm{MSE}(\hat{G}_1) = \mathrm{Var}(\hat{P}) + 2\,\mathrm{Cov}(\hat{G}_1 - G_{\text{true}}, \hat{P})$ depends on both pairwise sampling variance and correlation with $\hat{G}_1$.

---

## 2. Fail-Fast Validation & Analytical Invariants

- `summary.csv` completeness & value cross-check: **1440** rows verified, max absolute difference = `0.000e+00`.
- Team KL matching error: `max |team_kl - kl_target|` = `4.163e-16`.
- Additive games (`c=0, t=0`): `max |oracle_pair|` = `0.000000`, `max |oracle_remainder|` = `0.000000`.
- Pairwise games (`t=0`): `max |oracle_remainder|` = `0.000000`.
- Three-way games (`t=1, N>=4`): `max |oracle_remainder|` = `0.04540` (nonzero fraction = `1.000`).
- Three-way `N=2` note: `max |oracle_remainder|` = `0.000000` (sliding triples `(i,i+1,i+2)` are empty at $N=2$).

---

## 3. Error Decomposition & Paired Comparisons

Confidence intervals use **2,000 cell-stratified candidate-cluster bootstrap replicates**, resampling unique candidates (`trial`) with replacement while preserving all Monte Carlo replicates per candidate.

| Method | Total RMSE [95% CI] | Oracle Approx. RMSE | Finite-Sample RMSE | MAE [95% CI] | Bias [95% CI] | FAR (%) [95% CI] | FRR (%) [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|
| `g1` | 0.0556 [0.0533, 0.0579] | 0.0514 | 0.0216 | 0.0280 [0.0272, 0.0288] | +0.0007 [-0.0010, +0.0023] | 4.40 [3.31, 5.59] | 1.22 [0.91, 1.55] |
| `g2` | 0.0238 [0.0231, 0.0245] | 0.0037 | 0.0234 | 0.0150 [0.0147, 0.0153] | -0.0003 [-0.0008, +0.0001] | 3.07 [2.24, 3.97] | 0.96 [0.71, 1.24] |
| `joint_is` | 0.0241 [0.0234, 0.0247] | 0.0000 | 0.0241 | 0.0151 [0.0148, 0.0154] | -0.0003 [-0.0007, +0.0001] | 3.15 [2.27, 4.06] | 1.00 [0.74, 1.29] |
| `oracle_g1` | 0.0514 [0.0490, 0.0538] | 0.0514 | 0.0000 | 0.0216 [0.0208, 0.0224] | +0.0009 [-0.0008, +0.0024] | 2.50 [1.58, 3.58] | 0.74 [0.43, 1.09] |
| `oracle_g2` | 0.0037 [0.0034, 0.0041] | 0.0037 | 0.0000 | 0.0009 [0.0008, 0.0010] | -0.0000 [-0.0001, +0.0001] | 0.11 [0.00, 0.35] | 0.04 [0.00, 0.12] |

- **MSE decomposition**: `G1` (`mse_oracle`=`0.002639`, `mse_sample`=`0.000468`) vs. `G2` (`mse_oracle`=`0.000014`, `mse_sample`=`0.000549`).
- **`G2` vs. `Joint IS`**: `d_RMSE` = -0.0003 [-0.0004, -0.0001], `d_MAE` = -0.0001 [-0.0002, -0.0000].
- **McNemar decision agreement (`G2` vs `G1`)**: harmful (`both_FA`=63, `G1_only_FA`=53, `G2_only_FA`=18, `both_rej`=2503); beneficial (`both_FR`=59, `G1_only_FR`=35, `G2_only_FR`=15, `both_acc`=7622).

![Error decomposition across game families and KL budgets](figures/fig1_error_decomposition.png)

---

## 4. Stratified Metrics & Exploratory Within-Cell Association

Note: `within_cell_skill` measures raw uncalibrated estimator skill $1 - \mathrm{MSE}_{\text{raw}} / \mathrm{Var}_{\text{within-cell}}(G_{\text{true}})$ rather than fitted regression $R^2$. See Section 5 for strict candidate-grouped held-out evaluation.

| Stratum | Value | Harm Cands (Batches) | G1 RMSE | G2 RMSE | d_RMSE (G2-G1) [95% CI] | G1 FAR (%) | G2 FAR (%) | Support | Pair SNR | Exploratory Partial r |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `regime` | `additive (c=0,t=0)` | 133 (399) | 0.0132 | 0.0149 | +0.0017 [+0.0013, +0.0022] | 1.50 | 1.25 | ok | 0.00 | -0.092 |
| `regime` | `pairwise (c>0,t=0)` | 309 (927) | 0.0645 | 0.0251 | -0.0394 [-0.0439, -0.0351] | 4.96 | 3.02 | ok | 7.17 | +0.918 |
| `regime` | `threeway_n2 (t>0,N=2)` | 109 (327) | 0.0851 | 0.0193 | -0.0658 [-0.0729, -0.0583] | 4.59 | 0.61 | ok | 21.80 | +0.974 |
| `regime` | `threeway_n>=4 (t>0,N>=4)` | 328 (984) | 0.0454 | 0.0270 | -0.0184 [-0.0212, -0.0157] | 4.98 | 4.67 | ok | 4.24 | +0.797 |
| `agents` | `2` | 229 (687) | 0.0823 | 0.0185 | -0.0638 [-0.0693, -0.0585] | 5.82 | 1.16 | ok | 21.07 | +0.973 |
| `agents` | `4` | 226 (678) | 0.0577 | 0.0250 | -0.0327 [-0.0371, -0.0286] | 1.77 | 2.06 | ok | 7.28 | +0.895 |
| `agents` | `8` | 216 (648) | 0.0374 | 0.0249 | -0.0125 [-0.0153, -0.0098] | 3.40 | 2.31 | ok | 3.56 | +0.744 |
| `agents` | `16` | 208 (624) | 0.0295 | 0.0260 | -0.0036 [-0.0049, -0.0021] | 6.73 | 7.05 | ok | 1.74 | +0.500 |
| `coupling` | `0.0` | 282 (846) | 0.0201 | 0.0175 | -0.0026 [-0.0038, -0.0015] | 2.36 | 2.48 | ok | 2.18 | +0.545 |
| `coupling` | `0.5` | 297 (891) | 0.0322 | 0.0186 | -0.0136 [-0.0150, -0.0121] | 4.15 | 3.14 | ok | 4.09 | +0.816 |
| `coupling` | `2.0` | 300 (900) | 0.0886 | 0.0324 | -0.0562 [-0.0606, -0.0516] | 6.56 | 3.56 | ok | 8.39 | +0.928 |
| `topology` | `chain` | 457 (1371) | 0.0532 | 0.0239 | -0.0293 [-0.0328, -0.0261] | 3.79 | 2.77 | ok | 6.17 | +0.892 |
| `topology` | `dense` | 422 (1266) | 0.0579 | 0.0237 | -0.0342 [-0.0377, -0.0307] | 5.06 | 3.40 | ok | 6.83 | +0.908 |
| `kl_target` | `0.01` | 291 (873) | 0.0084 | 0.0073 | -0.0010 [-0.0012, -0.0008] | 3.67 | 4.12 | ok | 6.30 | +0.466 |
| `kl_target` | `0.05` | 305 (915) | 0.0264 | 0.0168 | -0.0096 [-0.0107, -0.0085] | 2.30 | 2.19 | ok | 6.51 | +0.761 |
| `kl_target` | `0.2` | 283 (849) | 0.0923 | 0.0369 | -0.0554 [-0.0597, -0.0511] | 7.42 | 2.94 | ok | 6.50 | +0.914 |
| `direction` | `gradient` | 4 (12) | 0.0572 | 0.0252 | -0.0320 [-0.0356, -0.0287] | 100.00 | 8.33 | LOW | 5.90 | +0.893 |
| `direction` | `random` | 875 (2625) | 0.0540 | 0.0223 | -0.0317 [-0.0352, -0.0282] | 3.96 | 3.05 | ok | 7.49 | +0.911 |

![Team size and coupling crossover](figures/fig2_team_size_coupling_crossover.png)

![Decision error rates across team size and direction](figures/fig3_decision_error_rates.png)

---

## 5. Candidate-Grouped Held-Out Evaluation (`M1: G1 + KL` vs. `M2: G1 + KL + pair`)

5-fold cross-validation grouped strictly by candidate ID (`trial`) and stratified by cell (zero candidate leakage between train and evaluation folds):

| Scope / Stratum | Model | Held-Out RMSE [95% CI] | Held-Out R² | Cal. Slope | Held-Out FAR (%) | AUROC | Brier | Log-Loss | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Global overall | M0 (KL only) | 0.2870 [0.2797, 0.2940] | 0.1290 | 0.999 | 100.00 | 0.4943 | 0.1898 | 0.5675 | 0.0000 |
| Global overall | M1 (G1 + KL) | 0.0555 [0.0532, 0.0577] | 0.9675 | 1.000 | 5.57 | 0.9933 | 0.0508 | 0.1879 | 0.1207 |
| Global overall | M2 (G1 + KL + pair) | 0.0237 [0.0230, 0.0243] | 0.9941 | 1.000 | 3.72 | 0.9973 | 0.0481 | 0.1806 | 0.1255 |

- **Global paired `M2 - M1` out-of-sample delta**: `d_RMSE` = **-0.0318 [-0.0341, -0.0296]**, `d_MAE` = **-0.0132 [-0.0141, -0.0125]**, `d_FAR` = **-1.86 [-2.75, -1.03] pp**, `d_AUROC` = **+0.0040**, `d_Brier` = **-0.0027 [-0.0038, -0.0018]**, `d_LogLoss` = **-0.0073 [-0.0102, -0.0048]**.

### Within-Stratum Candidate-Grouped CV (`M2` vs. `M1`)

| Stratum | Value | M1 RMSE | M2 RMSE | d_RMSE (M2-M1) [95% CI] | M1 AUROC | M2 AUROC | M2 Cal. Slope |
|---|---|---:|---:|---:|---:|---:|---:|
| `agents` | `16` | 0.0292 | 0.0250 | -0.0042 [-0.0053, -0.0030] | 0.9912 | 0.9925 | 1.000 |
| `agents` | `2` | 0.0815 | 0.0186 | -0.0630 [-0.0679, -0.0584] | 0.9919 | 0.9990 | 1.000 |
| `agents` | `4` | 0.0579 | 0.0249 | -0.0330 [-0.0373, -0.0289] | 0.9970 | 0.9983 | 1.000 |
| `agents` | `8` | 0.0379 | 0.0246 | -0.0133 [-0.0160, -0.0106] | 0.9954 | 0.9968 | 1.000 |
| `coupling` | `0.0` | 0.0202 | 0.0169 | -0.0034 [-0.0044, -0.0024] | 0.9976 | 0.9978 | 1.000 |
| `coupling` | `0.5` | 0.0321 | 0.0184 | -0.0137 [-0.0151, -0.0123] | 0.9968 | 0.9975 | 1.000 |
| `coupling` | `2.0` | 0.0883 | 0.0322 | -0.0561 [-0.0605, -0.0520] | 0.9879 | 0.9969 | 1.000 |
| `direction` | `gradient` | 0.0568 | 0.0249 | -0.0319 [-0.0354, -0.0287] | 0.3489 | 0.9768 | 1.000 |
| `direction` | `random` | 0.0539 | 0.0222 | -0.0317 [-0.0349, -0.0286] | 0.9881 | 0.9951 | 1.000 |
| `regime` | `additive (c=0,t=0)` | 0.0133 | 0.0133 | +0.0000 [-0.0001, +0.0001] | 0.9985 | 0.9985 | 1.000 |
| `regime` | `pairwise (c>0,t=0)` | 0.0644 | 0.0249 | -0.0395 [-0.0440, -0.0354] | 0.9916 | 0.9964 | 1.000 |
| `regime` | `threeway_n2 (t>0,N=2)` | 0.0851 | 0.0194 | -0.0657 [-0.0719, -0.0593] | 0.9904 | 0.9983 | 1.000 |
| `regime` | `threeway_n>=4 (t>0,N>=4)` | 0.0455 | 0.0267 | -0.0188 [-0.0214, -0.0162] | 0.9950 | 0.9965 | 1.000 |
| `topology` | `chain` | 0.0532 | 0.0237 | -0.0295 [-0.0330, -0.0263] | 0.9936 | 0.9976 | 1.000 |
| `topology` | `dense` | 0.0577 | 0.0236 | -0.0341 [-0.0372, -0.0310] | 0.9928 | 0.9969 | 1.000 |

![Pairwise SNR and held-out M2 vs M1 comparison](figures/fig4_matched_kl_utility.png)

![Topology and three-way negative control](figures/fig5_topology_and_threeway_control.png)

---

## 6. Cells Where `G2` Exceeds `G1` Error (Exploratory & FDR-Adjusted)

| Cell (`N, topo, c, t, kl, dir`) | G1 RMSE | G2 RMSE | d_RMSE | d_MAE [95% CI] | p_MAE | q_MAE (BH-FDR) |
|---|---:|---:|---:|---:|---:|---:|
| `(8, dense, 0.0, 0.0, 0.2, gradient)` | 0.02758 | 0.03431 | +0.00673 | +0.00692 [+0.00272, +0.01121] | 0.0122 | 0.0587 |
| `(8, chain, 0.0, 0.0, 0.2, gradient)` | 0.02354 | 0.02903 | +0.00549 | +0.00467 [+0.00033, +0.00889] | 0.0657 | 0.1745 |
| `(4, dense, 0.0, 0.0, 0.2, gradient)` | 0.02284 | 0.02729 | +0.00445 | +0.00355 [+0.00127, +0.00572] | 0.0140 | 0.0628 |
| `(2, dense, 0.0, 0.0, 0.2, gradient)` | 0.01735 | 0.02169 | +0.00434 | +0.00273 [+0.00048, +0.00551] | 0.0848 | 0.2036 |
| `(8, chain, 0.0, 0.0, 0.2, random)` | 0.01637 | 0.02060 | +0.00423 | +0.00306 [+0.00082, +0.00549] | 0.0324 | 0.1111 |
| `(16, dense, 0.0, 1.0, 0.2, random)` | 0.02768 | 0.03179 | +0.00411 | +0.00273 [-0.00196, +0.00836] | 0.3380 | 0.4916 |
| `(16, dense, 0.5, 0.0, 0.2, gradient)` | 0.03191 | 0.03591 | +0.00400 | +0.00339 [-0.00177, +0.00791] | 0.2211 | 0.3901 |
| `(2, chain, 0.0, 1.0, 0.2, gradient)` | 0.01824 | 0.02200 | +0.00376 | +0.00155 [-0.00176, +0.00514] | 0.4229 | 0.5710 |
| `(16, chain, 0.5, 0.0, 0.2, gradient)` | 0.02433 | 0.02780 | +0.00347 | +0.00224 [-0.00291, +0.00777] | 0.4449 | 0.5797 |
| `(16, chain, 0.0, 0.0, 0.2, random)` | 0.01687 | 0.02011 | +0.00323 | +0.00279 [+0.00083, +0.00462] | 0.0189 | 0.0753 |

---

## 7. Phase 0.5: Adaptive Shrinkage, Sample-Size Sweep, Large Teams (`N<=64`), & Overshoot Replication

Train/Eval split: **3,520** training candidates vs. **3,520** strictly disjoint evaluation candidates (EB $\alpha$=3.100; global diagnostic $\lambda^*$=0.974).

| Estimator | Mean lambda | Held-Out RMSE [95% CI] | d_RMSE vs G1 [95% CI] | d_RMSE vs G2 [95% CI] | Held-Out MAE | Held-Out FAR (%) |
|---|---:|---:|---:|---:|---:|---:|
| `g1` | 0.000 | 0.0693 [0.0633, 0.0753] | +0.0000 [+0.0000, +0.0000] | +0.0264 [+0.0208, +0.0326] | 0.0382 | 7.20 |
| `shrink_025` | 0.250 | 0.0584 [0.0541, 0.0628] | -0.0109 [-0.0127, -0.0092] | +0.0156 [+0.0116, +0.0199] | 0.0332 | 6.61 |
| `shrink_050` | 0.500 | 0.0496 [0.0465, 0.0525] | -0.0197 [-0.0234, -0.0164] | +0.0067 [+0.0044, +0.0093] | 0.0288 | 6.02 |
| `shrink_075` | 0.750 | 0.0439 [0.0417, 0.0460] | -0.0254 [-0.0306, -0.0205] | +0.0011 [+0.0002, +0.0021] | 0.0255 | 4.83 |
| `g2` | 1.000 | 0.0428 [0.0407, 0.0447] | -0.0264 [-0.0326, -0.0208] | +0.0000 [+0.0000, +0.0000] | 0.0240 | 4.41 |
| `adaptive_eb` | 0.361 | 0.0408 [0.0388, 0.0427] | -0.0285 [-0.0343, -0.0230] | -0.0020 [-0.0030, -0.0011] | 0.0231 | 5.08 |
| `adaptive_learned` | 0.853 | 0.0423 [0.0402, 0.0443] | -0.0270 [-0.0326, -0.0217] | -0.0005 [-0.0010, +0.0000] | 0.0241 | 4.58 |
| `oracle_fitted` | 0.587 | 0.0418 [0.0397, 0.0438] | -0.0275 [-0.0336, -0.0220] | -0.0010 [-0.0016, -0.0005] | 0.0237 | 4.92 |

### Expanded Gradient-Overshoot Replication (26 distinct harmful candidates / 26 batches)

| Estimator | Held-Out FAR (%) [95% CI] | Held-Out RMSE | Mean lambda |
|---|---:|---:|---:|
| `g1` | 100.00 [100.00, 100.00] | 0.1707 | 0.000 |
| `shrink_025` | 100.00 [100.00, 100.00] | 0.1305 | 0.250 |
| `shrink_050` | 92.31 [80.75, 100.00] | 0.0919 | 0.500 |
| `shrink_075` | 34.62 [16.67, 53.85] | 0.0579 | 0.750 |
| `g2` | 7.69 [0.00, 20.83] | 0.0420 | 1.000 |
| `adaptive_eb` | 7.69 [0.00, 20.83] | 0.0423 | 0.817 |
| `adaptive_learned` | 19.23 [4.76, 36.36] | 0.0459 | 0.871 |
| `oracle_fitted` | 7.69 [0.00, 20.83] | 0.0421 | 0.934 |

![Phase 0.5 sample-size sweep and N=2..64 scaling](figures/fig6_phase05_sample_and_team_scaling.png)

![Phase 0.5 shrinkage tradeoff and overshoot replication](figures/fig7_phase05_shrinkage_and_overshoot.png)

---

## 8. Programmatic Diagnostic Criteria Checklist (Non-Prescriptive)

These binary checks summarize numerical outcomes on the supplied dataset; deciding whether to proceed to real MAPPO instrumentation remains a human research decision:
- Analytical & summary invariants enforced cleanly: **PASS** (`summary max_abs_diff = 0.000e+00`).
- Overall paired `G2 - G1` RMSE CI strictly < 0: **PASS**.
- Held-out global `M2 (G1+KL+pair)` beats `M1 (G1+KL)` RMSE (CI < 0): **PASS**.
- Negative control / variance degradation observed (`G2` RMSE > `G1` RMSE in >= 1 cell): **YES** (88/288 cells).

---

## 9. Reproducibility

```bash
uv sync
uv run pytest -v
uv run python -m ia_mappo.sweep --output results/phase0
uv run python -m ia_mappo.phase05 --output results/phase05
uv run python -m ia_mappo.analysis --input results/phase0 --phase05 results/phase05 --output results/phase0/analysis
```
