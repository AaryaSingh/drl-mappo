# MAPPO Research Revision — Final Experimental Controls, Evaluation Reliability & Adam-Aware Optimization Report

**Repository:** `AaryaSingh/drl-mappo`  
**Base reference commit:** `16c0b01674ed86b3b6dcc0bf08eab9fe68d8f255`  
**Latest code commit:** `d11a284` (local `uv run pytest -q` after final code change: **97 passed**, 0 failed)  
**Archived data & tables:** [`docs/archives/mappo_revision/`](archives/mappo_revision/)

---

## Executive Summary & Research Revision Verdict

Across re-evaluated Hanabi 10M checkpoints, a 5-setting SMAX `2s3z` fixed-depth development sweep (`3` seeds), a frozen **10-seed confirmatory SMAX `2s3z` suite** (`seeds 10–19`, `256` paired complete-episode evaluations per seed), PR #4.3 validation-cost placebo runs (`5` seeds), a 5-seed SMAX causal factorial (`11` arms), 4-stream held-out `G1` predictive audits (`432` checkpoints), harder SMAX `3s5z` runs (`3` seeds), and a 3-seed Hanabi 10M Adam-OC sweep (`8` arms including constant-penalty control), **none of the proposed active adaptive stopping / optimism-corrected optimizers outperforms tuned fixed-depth MAPPO (`fixed_e2` or `fixed_e4`)**:

- **Tuned fixed depth (`fixed_e2`, `CRITIC_EPOCHS=4`) beats `hybrid_refit` and `hybrid_v25` on 10 fresh confirmatory seeds in BOTH nominal AND stress SMAX `2s3z`** (`94.02%` vs `84.84%` nominal, `-9.18 pp`, `p_holm = 0.0231`; `94.45%` vs `89.88%` stress, `-4.57 pp`, `p_holm = 0.0202`), while executing **`2` actor epochs per update instead of `16`** (`~87s` vs `~223s`).
- **Held-out `G1` selection does not reliably beat matched random or KL-only controls:** `hybrid_v25` is statistically indistinguishable from **KL-gated uniform random depth** (`split_kl_rand_uniform`) in both nominal (`+3.71 pp`, `p = 0.1762`) and stress (`+3.20 pp`, `p = 0.3870`) confirmatory comparisons, while `ungated_heldout` collapses to `38.8%` under stress.
- **Active Adam-preconditioned OC-MAPPO (`adam1x`, `adam2x`) and matched constant penalty (`0.004`/epoch) fail on 10M Hanabi** by rejecting `88.1%–97.5%` of updates to epoch 0 (`3.324`, `0.746`, `0.639` vs `4.770` for `std4`), calling for **discontinuation** under Section 6.

---

## Decision Gates A–G (Section 10)

| Gate | Question | Outcome | Key Evidence |
|---|---|---|---|
| **A. Evaluator Integrity** | Complete-episode, uncensored, paired eval? | **PASS** | Chunk-extending evaluators implemented (`100%` completion across all `512`-env Hanabi and `256`-env SMAX runs); `run_idx` pairing bug fixed. |
| **B. Fixed-Depth Controls** | Does adaptive beat tuned fixed MAPPO? | **NO (Refuted)** | Confirmatory 10-seed SMAX `2s3z`: `fixed_e2` beats `hybrid_refit` in nominal (`+9.18 pp`, `p_holm=0.023`) and stress (`+4.57 pp`, `p_holm=0.020`); `fixed_e4_half_lr` gets `95.16%` / `92.70%`. |
| **C. Causal Validation** | Does `G1_val` drive the gain beyond KL? | **NO** | `pr43-nom` `heldout_g1` trails `validation_placebo` (`-3.20 pp`); `ungated_heldout` collapses (`38.8%`); `hybrid_v25` ties `split_kl_rand_uniform` (`p=0.176` nom, `p=0.387` stress). |
| **D. Predictive Utility** | Does `G1_val` predict `ΔJ_C2` beyond `(ep, KL, stage)`? | **NO** | Within-update `r = +0.160` nom (partial `r = +0.061` given `ep, KL, stage`); `r = -0.044` stress (`-81.1%` headroom); winner's curse `+0.0233` exceeds oracle headroom `+0.0208`. |
| **E. Adam-OC Active** | Does Adam-OC beat constant penalty & std MAPPO? | **DISCONTINUE** | `adam1x` (`3.324`, `0.39` ep), `adam2x` (`0.746`, `0.09` ep), and `const=0.004` (`0.639`, `0.03` ep) stall vs `std4` (`4.770`) and `kl012` (`4.673`). |
| **F. Harder Environments** | Does benefit appear on `3s5z` / Hanabi? | **NO** | `smax_3s5z` (3 seeds): `fixed_e4` (`85.2%`) beats `hybrid_v125` (`58.6%`), `hybrid_refit` (`48.2%`), `hybrid_v25` (`47.7%`), `kl_003` (`31.0%`). |
| **G. Compute Justification** | Are extra rollouts & `16`-ep scans justified? | **NO** | `hybrid_refit` executes `16` actor epochs (`223s`) for lower win rate than `fixed_e2` (`2` epochs, `87s`) and `fixed_e4_half_lr` (`4` epochs, `106s`). |

---

## 1. P0 Evaluator Fixes & Hanabi 10M Paired Re-evaluation (`7683882`)

- Updated [`eval.py`](../src/ia_mappo/mappo/eval.py), [`adaptive_stopping.py`](../src/ia_mappo/mappo/adaptive_stopping.py), [`hanabi_eval.py`](../src/ia_mappo/mappo/hanabi_eval.py), [`hanabi_runner.py`](../src/ia_mappo/mappo/hanabi_runner.py), [`neural_oc_runner.py`](../src/ia_mappo/mappo/neural_oc_runner.py), and [`stage2_benchmark.py`](../src/ia_mappo/mappo/stage2_benchmark.py) so every initialized env contributes 1 complete episode via chunked JIT extension, never drops unfinished episodes or substitutes incomplete returns, logs length quantiles (`min/median/p95/max`), and pairs final eval RNG keys across arms (`pairing_group`) rather than shifting by `run_idx`.
- Re-evaluating all Stage A (`15`) and Matched 10M (`18`) `.bin` checkpoints on `512` paired complete deals (`complete_ep_frac = 1.0`, `ep_len_mean = 72.5–79.1`, `max = 85`):

| Study / Arm | Seeds | Mean ± Std (512 paired deals) | 95% Student's $t$-CI | Weight Diff / Note |
|---|---:|---:|---:|---|
| `arm1_standard_4ep` | 3 | `4.8802 ± 0.0965` | `[4.6405, 5.1199]` | Paired vs `w128` (`+0.150, t=2.61, p=0.1207`) |
| `stage_a_jaxmarl_mappo_w128` | 3 | `4.7305 ± 0.0305` | `[4.6547, 4.8063]` | Minor GPU FP drift from `u=0` (`7.4e-8` KL diff) |
| `arm2_standard_8ep` | 3 | `4.5046 ± 0.1071` | `[4.2386, 4.7705]` | `max_abs_param_diff == 0.0` vs `arm4`, `arm6` |
| `arm4_kl_early_stop` | 3 | `4.5046 ± 0.1071` | `[4.2386, 4.7705]` | Earlier `4.518` vs `4.600` / `p=0.0137` was `run_idx` seed noise |
| `arm6_oc_mappo` (`sgd`) | 3 | `4.5046 ± 0.1071` | `[4.2386, 4.7705]` | Penalty `~4.8e-5` never intervened |
| `arm5_heldout_g1` | 3 | `4.4219 ± 0.4597` | `[3.2800, 5.5638]` | `3.82` mean selected epochs |
| `arm3_tuned_fixed_2ep` | 3 | `3.8138 ± 0.1335` | `[3.4821, 4.1455]` | Under-trained at `LR=5e-4` in Hanabi |

---

## 2. SMAX `2s3z` Fixed-Depth Development Sweep (`7683886_[0-2]`, 3 Dev Seeds)

`CRITIC_EPOCHS = 4`, `256` complete-episode evals per seed across `LR ∈ {0.001, 0.002, 0.004, 0.006}` and `CLIP_EPS ∈ {0.2, 0.3}`:

| Scenario (`LR`, `CLIP`) | `fixed_e1` | **`fixed_e2`** | `fixed_e4` | `fixed_e8` | `kl_003` | `hybrid_v25` | `hybrid_refit` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `half_e32` (`0.001, 0.2`) | `48.6%` | `78.9%` | **`96.2%`** | `82.3%` | `82.3%` | `91.3%` | `91.7%` |
| `nom_e32` (`0.002, 0.2`) | `63.0%` | **`96.4%`** | `93.8%` | `72.9%` | `64.1%` | `85.9%` | `82.3%` |
| `inter_e32` (`0.004, 0.2`) | `78.9%` | **`97.4%`** | `83.2%` | `30.1%` | `49.0%` | `80.9%` | `82.3%` |
| `inter_c3_e32` (`0.004, 0.3`) | `79.7%` | **`96.5%`** | `90.6%` | `39.2%` | `63.9%` | `84.1%` | `85.0%` |
| `stress_e32` (`0.006, 0.3`) | `75.3%` | **`95.1%`** | `68.6%` | `29.2%` | `63.2%` | `85.7%` | `84.8%` |
| **Grid Mean / Worst (Win)** | `69.1% / 48.6%` | **`92.8% / 78.9%`** | `86.5% / 68.6%` | `50.7% / 29.2%` | `64.5% / 49.0%` | `85.6% / 80.9%` | `85.2% / 82.3%` |

---

## 3. Frozen 10-Seed SMAX `2s3z` Confirmatory Comparison (`7684921_[10-19]`, Fresh Seeds `10–19`)

Primary endpoint: **complete-episode win rate** (`256` CRN eval envs per seed). Inference uses paired seed differences with Student's $t$ 95% CIs and Holm-adjusted $p$-values.

| Method | Exec Ep | Nom Win (`mean ± std`) | Nom Ret `[95% t-CI]` | Stress Win (`mean ± std`) | Stress Ret `[95% t-CI]` | Grid Mean / Worst |
|---|---:|---:|---:|---:|---:|---:|
| **`fixed_e2`** (tuned dev) | **`2`** | `94.02% ± 4.03%` | `1.935 [1.904, 1.967]` | **`94.45% ± 4.19%`** | **`1.940 [1.907, 1.973]`** | **`94.24% / 94.02%`** |
| **`fixed_e4_half_lr`** | `4` | **`95.16% ± 2.80%`** | **`1.947 [1.925, 1.969]`** | `92.70% ± 5.81%` | `1.919 [1.873, 1.965]` | `93.93% / 92.70%` |
| `fixed_e4` (nominal) | `4` | `95.12% ± 2.87%` | `1.946 [1.923, 1.969]` | `66.41% ± 11.75%` | `1.615 [1.519, 1.712]` | `80.76% / 66.41%` |
| `fixed_e1` | `1` | `68.09% ± 11.04%` | `1.638 [1.546, 1.731]` | `76.25% ± 8.17%` | `1.735 [1.667, 1.802]` | `72.17% / 68.09%` |
| `hybrid_refit` | **`16`** | `84.84% ± 7.98%` | `1.823 [1.754, 1.893]` | `89.88% ± 4.02%` | `1.887 [1.854, 1.921]` | `87.36% / 84.84%` |
| `hybrid_v25` | `8` | `79.34% ± 10.25%` | `1.758 [1.668, 1.849]` | `77.50% ± 9.01%` | `1.745 [1.670, 1.821]` | `78.42% / 77.50%` |
| `split_kl_rand_uniform` | `8` | `75.62% ± 6.45%` | `1.716 [1.661, 1.772]` | `74.30% ± 5.99%` | `1.705 [1.652, 1.758]` | `74.96% / 74.30%` |
| `kl_003` | `8` | `61.88% ± 11.17%` | `1.548 [1.453, 1.642]` | `71.88% ± 11.80%` | `1.678 [1.579, 1.777]` | `66.87% / 61.88%` |

### Key Confirmatory Paired Contrasts ($n = 10$ Paired Seeds, Primary Win Rate)

| Regime | Contrast | Mean ΔWin | 95% Student's $t$-CI | Raw $p$ | Holm $p$ |
|---|---|---:|---:|---:|---:|
| Nominal | `hybrid_refit` − `fixed_e2` | **`-9.18 pp`** | `[-15.75, -2.61] pp` | `0.0115` | **`0.0231`** |
| Nominal | `hybrid_refit` − `fixed_e4_half_lr` | **`-10.31 pp`** | `[-15.50, -5.12] pp` | `0.0015` | **`0.0075`** |
| Nominal | `hybrid_v25` − `split_kl_rand_uniform` | `+3.71 pp` | `[-2.01, +9.43] pp` | `0.1762` | `0.1762` |
| Stress | `hybrid_refit` − `fixed_e2` | **`-4.57 pp`** | `[-7.52, -1.62] pp` | `0.0067` | **`0.0202`** |
| Stress | `hybrid_refit` − `fixed_e4_half_lr` | `-2.81 pp` | `[-7.26, +1.64] pp` | `0.1867` | `0.3734` |
| Stress | `hybrid_v25` − `fixed_e2` | **`-16.95 pp`** | `[-25.24, -8.67] pp` | `0.0012` | **`0.0050`** |
| Stress | `hybrid_v25` − `split_kl_rand_uniform` | `+3.20 pp` | `[-4.77, +11.17] pp` | `0.3870` | `0.3870` |
| Stress | `hybrid_refit` − `fixed_e4` | `+23.48 pp` | `[+14.76, +32.19] pp` | `0.00018` | `0.0009` |

---

## 4. Causal Controls & Predictive Utility (Sections 4–5)

### 4A. PR #4.3 Validation-Cost Placebo (`7683883` & `7683884`, 5 Paired Seeds, `512k` Steps)
- **Nominal (`LR=0.002, CLIP=0.2, UPDATE_EPOCHS=4`):** `standard` = `93.0%` (`1.2722`), `validation_placebo` = `92.1%` (`1.2692`), `heldout_g1` = **`88.9%`** (`1.2332`); `heldout_g1 - validation_placebo = -3.20 pp [-7.34, +1.64] pp`.
- **Stress (`LR=0.006, CLIP=0.3, UPDATE_EPOCHS=4`):** `standard` = `49.2%` (`0.9311`), `validation_placebo` = `47.3%` (`0.9377`), `heldout_g1` = `48.2%` (`0.9234`, `+0.86 pp [-10.9, +10.5] pp`).

### 4B. 5-Seed Causal Factorial (`7683887_[0-4]`, 11 Arms, `256` Eval Envs)
- **Exp C (Split × Refit):** In stress, `12.5%` split + refit (`hybrid_refit_v125`, `89.9%`) and `12.5%` without refit (`hybrid_v125`, `84.4%`) beat `25%` without refit (`hybrid_v25`, `80.7%`), while in nominal `25%` (`89.1%`) leads `12.5%` (`80.9%`); **all four** still trail `fixed_e2` (`96.9%` nom / `95.4%` stress).
- **Exp D (KL Gating under matched 75/25 candidate construction):** On stress, `ungated_heldout` collapses (`38.8%`) and `split_rand_uniform` collapses (`30.1%`), whereas adding `TARGET_KL=0.03` jumps both (`split_kl_rand_uniform` = `75.1%`, `hybrid_v25` = `80.7%`, `split_kl_only` = `68.4%`).
- **Exp E (Epoch-0 handling):** Allowing `e=0` (`hybrid_kl_g1`) skips `8.6%` nom / `21.7%` stress updates and drops stress win rate (`67.3%` vs `80.7%` for `hybrid_v25`).

### 4C. 4-Stream Held-Out `G1` Predictive Utility & Winner's Curse (`7684066`, `432` Checkpoints)
- **Nominal SMAX `2s3z` (`24` diag updates, epochs `0..8`):** `final_suboptimal_c1 = 91.7%`, `earlier_beats_final_c2 = 79.2%`, `oracle_headroom_c2 = +0.02078`, **winner's curse `C1 - C2 = +0.02334`**. Within-update correlation `r(ho_gae_g1, ΔJ_C2) = +0.160`, and partial correlation controlling for `(epoch, reverse_kl, update_step)` is **`+0.061`** (`heldout_gae_g1` recovers `+14.5%` headroom vs `40.8%` for `oc_adam_precond`).
- **Stress SMAX `2s3z` (`24` diag updates):** `r(ho_gae_g1, ΔJ_C2) = -0.044`, partial correlation = **`-0.046`**, and `heldout_gae_g1` recovers **`-81.1%`** of oracle headroom (worse than `final_epoch` and `uncorrected_g1`).

---

## 5. Harder SMAX `3s5z` & Active Hanabi 10M Adam-OC (Sections 6 & 9)

- **SMAX `3s5z` Nominal (`7684067_[0-2]`, 3 Paired Seeds):** `fixed_e4` = **`85.2%`** (`1.837 ± 0.036`), outperforming `hybrid_v125` (`58.6%`, `-0.320 [-0.484, -0.208]`), `hybrid_refit` (`48.2%`, `-0.447`), `hybrid_v25` (`47.7%`, `-0.461`), and `kl_003` (`31.0%`, `-0.665`).
- **Hanabi 10M Active Adam-OC (`7683888_[0-2]`, 3 Paired Seeds × 8 Arms, paired deals):**

| Arm | Mode / Estimator | Mean Sel Ep | `e=0` Skip | Eval Score (mean ± std) `[95% t-CI]` | Contrast vs `std4` (`p_holm`) |
|---|---|---:|---:|---:|---:|
| **`oc_adam_arm1_std4`** | `standard` 4-ep | `4.00` | `0.0%` | **`4.770 ± 0.207`** `[4.254, 5.285]` | comparator |
| `oc_adam_arm7_kl012` | `kl_early_stop` (`0.012`) | `5.61` | `0.0%` | `4.673 ± 0.150` `[4.300, 5.046]` | `-0.096` (`0.3282`) |
| `oc_adam_arm2_std8` | `standard` 8-ep | `8.00` | `0.0%` | `4.512 ± 0.302` `[3.761, 5.262]` | `-0.258` (`0.3282`) |
| `oc_adam_arm4_sgd` | `sgd_trace_heuristic` | `8.00` | `0.0%` | `4.480 ± 0.248` `[3.864, 5.097]` | `-0.289` (`0.2907`) |
| `oc_adam_arm3_tuned2` | `standard` 2-ep | `2.00` | `0.0%` | `3.714 ± 0.084` `[3.506, 3.921]` | `-1.056` (`0.0343`) |
| **`oc_adam_arm5_adam1x`** | `adam_precond` ($\alpha=1$) | `0.39` | **`88.1%`** | **`3.324 ± 0.065`** `[3.164, 3.485]` | **`-1.445` (`0.0340`)** |
| `oc_adam_arm6_adam2x` | `adam_precond` ($\alpha=2$) | `0.09` | **`93.8%`** | `0.746 ± 0.042` `[0.641, 0.851]` | `-4.023` (`0.0065`) |
| `oc_adam_arm8_const` | `constant_per_epoch` (`0.004`) | `0.03` | **`97.5%`** | `0.639 ± 0.068` `[0.470, 0.809]` | `-4.130` (`0.0032`) |

Although `adam_precond_trace` correlates with empirical MC optimism across nonzero epochs within-arm ($r = 0.89\text{–}0.97$), the unscaled Adam trace penalty overestimates achieved surrogate gain under `MAX_GRAD_NORM=0.5` and PPO clipping (calibration OLS slopes `1.80–2.90`), triggering `88.1%–97.5%` epoch-0 skips and severe training collapse.
