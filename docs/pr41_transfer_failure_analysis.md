# PR #4.1: Diagnosing the Synthetic-to-MAPPO Transfer Failure & Gated SMAX `2s3z` Validation

- **Branch:** `research/pr4-passive-mappo` (fast-forwarded to upstream `d496065` with PR #4.1 methodology hardening, 3-stream RNG separation, fold-isolated episode cross-fitting, and transfer diagnostics)
- **Research Gate:** **`NO_INCREMENTAL_SIGNAL_OVER_M1_DO_NOT_BUILD_OPTIMIZER`**
- **Scope:** Standard JaxMARL MAPPO optimization (`ActorRNN`, `CriticRNN`, `ScannedRNN`, PPO clipping, GAE, Adam schedule, minibatch shuffling) preserved identically. Zero adaptive optimizer or update-rejection changes were implemented.

---

## 1. Executive Summary

PR #4 established that second-order interaction estimators (`G2`, `Cov-PP`) improve joint-surrogate estimation in synthetic single-step cooperative games, yet failed to improve out-of-sample policy improvement prediction over `KL + G1` (`M1`) across `1,400` real MPE MAPPO checkpoints.

PR #4.1 isolates **five verified structural and statistical mechanisms** behind that transfer failure across exact multi-step cooperative MDPs (`6,912` DP trials), controlled methodology hardening (on both preserved PR #4 MPE data and a corrected `1,400`-checkpoint MPE sweep with `eval_envs = 128`), MPE diagnostic interventions (`24` anchors / `144` matched-KL points), and a gated 5-seed validation on tightly coupled **`HeuristicEnemySMAX` (`2s3z`)** (`200` checkpoints + `12`-anchor / `72`-point matched-KL & MC subset):

1. **Multi-step state-visitation shift dominates interaction correction in additive/loosely coupled tasks (`Experiment A`):** Even with **zero sampling variance** and **exact Q-values** (`max |Delta J - (G1 + I2 + R3 + E_shift)| = 6.994e-15`), in `directional_chain` with `coupling = 0.0` (additive per-step rewards + state-steered transition shift, analogous to MPE), `|E_shift| / |I2| = 1.98x–4.19x` with negative correlation `corr(I2, E_shift) = -0.205 to -0.302`, causing `G2` to **degrade** actual return-change RMSE relative to `G1` (`d_RMSE = +0.00004` to `+0.00025`).
2. **In-sample PPO rollout overfitting dominates passive training-batch diagnostics (`SMAX 2s3z` & `MPE`):** Evaluating surrogates on the same rollout batch used by Adam (`e=0..3`) makes in-sample `raw_ep_g1` rise `~4×` across epochs on SMAX `2s3z` (`+0.00464 -> +0.01873`) while held-out `ho_gae_ep_g1` (`+0.00019..+0.00028`) and `ho_mc_ep_g1` (`-0.00006..+0.00011`) remain flat. Separating Stream B (held-out rollout) and Stream C (paired CRN evaluation) eliminates `+0.01166` mean train–held-out surrogate gap on SMAX `2s3z` (`+0.49527` on MPE) and drops confident false-alarm rate (`FAR_conf`) on harmful updates from **`100.0%` (`raw`) -> `25.0%` (`ho_mc` on SMAX `2s3z` return) and `43.5%` / `37.0%` (`ho_mc g1` / `g2` on corrected MPE)**.
3. **Critic/GAE estimation error masks underlying first-order policy signal (`Experiment C` & `SMAX`):** On MPE, centralized GAE (`lambda = 0.95`) correlates weakly with rollout-continuation Monte Carlo transition advantages (`r(A_gae, A_mc) = +0.126` overall, `+0.103` Reference, `+0.148` Spread) and inflates `|I2|` by `~4.7×` (`0.0244` vs `0.0052`). Replacing `A_gae` with `A_mc` lifts `Simple Spread` correlation with realized `\Delta J` to **`+0.707` (`mc_g1`)**; still, `mc_g2` (`+0.645`) trails `mc_g1` on Spread, and `G2` fails to beat `G1` on both MPE and SMAX `2s3z`.
4. **Paired CRN evaluation noise severely caps achievable `R²_OOS` and sign resolution (`Experiment D` & Reliability Audit):** CRN standard errors are well-calibrated (`Emp SD / Mean CRN SE = 0.87–1.31`), yet `eval_envs = 64–128` leaves **`86.1%` of corrected MPE checkpoints (`eval_envs = 128`)** and **`82.5%` (return) / `93.0%` (win rate) of SMAX `2s3z` checkpoints (`eval_envs = 64`)** statistically unresolved (`|eval_diff| <= 1.96 * SE`, `Implied SNR = 1.15–1.44`). Raising budget `16 -> 64 -> 256` lifts replicate correlation to `+0.570–+0.844` on MPE (`128` envs reaches `+0.367–+0.401` on SMAX `2s3z`), yet even against `1,536`-episode pooled CRN targets on MPE (`r = +0.624..+0.801`), `G2` does not outperform `G1`.
5. **Nominal PPO steps keep held-out `|I2|` negligible (`~10^-4` to `10^-3`) relative to first-order terms & noise:** Under nominal LR (`0.002`) and clipping (`0.2`), `team_kl_mean <= 0.081` (`mean = 0.0315` on SMAX `2s3z`). On SMAX `2s3z`, `ho_mc_ep_pair` has `std = 0.00015` (`max = 0.00062`). Matched-KL interpolation (`KL = 0.005..0.40`) confirms `I2` only reaches larger magnitude under catastrophic off-policy breakdown (`KL >= 0.20`, `ESS <= 0.604`).

---

## 2. Archive Verification, Upstream Reconciliation & Methodological Hardening

- Immutable PR #4 MPE artifacts (`29` SHA256-indexed files capturing [results/pr4_mpe_sweep](file:///Users/aaryasingh/Documents/drl-mappo/results/pr4_mpe_sweep) and [results/pr4_pilot](file:///Users/aaryasingh/Documents/drl-mappo/results/pr4_pilot) from `64cdd07`) are preserved untouched in [docs/archives/pr4_mpe/manifest_sha256.json](file:///Users/aaryasingh/Documents/drl-mappo/docs/archives/pr4_mpe/manifest_sha256.json) alongside [docs/pr4_passive_mappo.md](file:///Users/aaryasingh/Documents/drl-mappo/docs/pr4_passive_mappo.md).
- Branch `HEAD` was fast-forwarded to upstream PR #4 commit `d496065` and extended with PR #4.1 methodology fixes:
  - **Independent 3-stream RNG separation (`Stream A / B / C`):** [derive_stream_seeds](file:///Users/aaryasingh/Documents/drl-mappo/src/ia_mappo/mappo/eval.py) ensures training (`Stream A`), held-out old-policy diagnostic rollouts (`Stream B`, `diag_seed`), and paired CRN return evaluations (`Stream C`, `eval_seed`) share zero RNG keys or rollout noise, while preserving exact CRN pairing (`k_reset, k_env, k_act_old == k_act_cand`) within Stream C.
  - **Fold-isolated episode-segment cross-fitting:** [episode_segment_crossfit_folds](file:///Users/aaryasingh/Documents/drl-mappo/src/ia_mappo/mappo/diagnostics.py) splits parallel environments FIRST (`n_envs // 2`) before computing per-fold segment pseudo-values `(x_tilde, y_tilde)`, eliminating cross-fold mean/length leakage.
  - **Non-causal gap & residual naming:** [runner.py](file:///Users/aaryasingh/Documents/drl-mappo/src/ia_mappo/mappo/runner.py) and [mappo_analysis.py](file:///Users/aaryasingh/Documents/drl-mappo/src/ia_mappo/analysis/mappo_analysis.py) report `train_heldout_surrogate_gap_*`, `gae_mc_surrogate_gap_*`, and `return_surrogate_residual_*` with explicit non-causal caveats (since return scale, occupancy weighting, truncation, terminal bootstrapping, and sampling noise all contribute), reserving causal isolation of state-visitation shift strictly to Experiment A ([multistep_mdp.py](file:///Users/aaryasingh/Documents/drl-mappo/src/ia_mappo/multistep_mdp.py)).
- **Verification suite:** `uv run pytest -v` passed **`53/53`** tests (`0` failed, `0` skipped), including regression tests `test_stream_bc_rng_independence_and_gap_naming` and `test_episode_segment_crossfit_fold_isolation`.

---

## 3. Methodology Audit, Preserved Reanalysis & Corrected MPE Sweep

Re-analyzing the preserved `1,400`-checkpoint MPE dataset ([results/pr41_methodology_reanalysis](file:///Users/aaryasingh/Documents/drl-mappo/results/pr41_methodology_reanalysis/step/mappo_report.md)) and re-running the full 6-condition (`30`-group, `1,400`-checkpoint) MPE sweep with `eval_envs = 128`, `eval_steps = 36`, `require_complete_episodes = True`, Stream B/C separation, and fold-isolated cross-fitting ([configs/mappo/mpe_pr41_corrected_sweep.json](file:///Users/aaryasingh/Documents/drl-mappo/configs/mappo/mpe_pr41_corrected_sweep.json) -> [results/pr41_mpe_corrected_sweep](file:///Users/aaryasingh/Documents/drl-mappo/results/pr41_mpe_corrected_sweep/analysis_complete_disc/mappo_report.md)) establishes:

| Model (`all_marl`, `run_grouped`) | Preserved PR #4 `step` (`raw`) | Corrected MPE `complete_disc` (`ho_gae`) | Corrected MPE `complete_disc` (`ho_mc`) | Corrected MPE `step` (`ho_gae`) |
|---|---|---|---|---|
| `m0_intercept` RMSE (`d_RMSE vs M1`) | `0.01001` (`-0.00002`) | `0.24386` (`+0.00095`) | `0.24386` (`+0.00189`) | `0.00858` (`+0.00009`) |
| `m1_kl_g1` RMSE (`R²_OOS`, `r`) | `0.01002` (`-0.0136`, `0.039`) | `0.24291` (`+0.0018`, `0.110`) | `0.24197` (`+0.0095`, `0.135`) | `0.00850` (`+0.0157`, `0.142`) |
| `m2a_kl_g2` `d_RMSE vs M1` [Cond CI] | `+0.00000 [-0.00013, +0.00011]` | `+0.00198 [-0.00050, +0.00513]` | `+0.00240 [-0.00010, +0.00538]` | `+0.00005 [-0.00005, +0.00018]` |
| `m2_kl_g1_i2` `d_RMSE vs M1` [Cond CI] | `-0.00002 [-0.00007, +0.00002]` | `+0.00176 [-0.00025, +0.00408]` | `+0.00135 [-0.00031, +0.00321]` | `+0.00007 [-0.00001, +0.00017]` |
| `m3a_kl_cov_pp` `d_RMSE vs M1` [Cond CI] | `-0.00001 [-0.00017, +0.00009]` | `+0.00071 [-0.00086, +0.00283]` | `+0.00070 [-0.00120, +0.00307]` | `+0.00001 [-0.00006, +0.00009]` |
| `m3b_kl_cov_pp_var` `d_RMSE vs M1` | `+0.00042` (`Refit CI` up to `+0.194`) | `+0.00463` (`Refit CI` up to `+1.849`) | `+0.00653 [-0.00259, +0.01868]` | `+0.00018` (`Refit CI` up to `+0.068`) |
| `baseline_stage` (`log1p(steps), epoch`) | **`0.00984`** (`R²=+0.0224`, `r=0.155`) | **`0.23579`** (`R²=+0.0594`, `r=0.248`) | **`0.23579`** (`R²=+0.0594`, `r=0.248`) | **`0.00822`** (`R²=+0.0776`, `r=0.281`) |

Key methodological resolutions:
- **PR #4 `M3` degradation bug isolated:** Removing `sigma2_sq` and `sigma12` (`m3a_kl_cov_pp`) eliminates the heavy-tailed ridge refit instability (`m3b`, `m4`).
- **Held-out surrogate estimation reduces false alarms:** On the corrected MPE sweep (`eval_envs = 128`, `Implied SNR = 1.439`, `unresolved = 86.1%`), moving from in-sample `raw` (`r = +0.1435`, `FAR_conf = 100.0%`) to Stream B `ho_mc` lifts raw correlation (`r = +0.1969` `g1`, `FAR_conf = 43.5%` / `37.0%` `g2`), while `M2`/`M3` still fail to outperform `M1` (verdict: **`NO_INCREMENTAL_SIGNAL_OVER_M1_DO_NOT_BUILD_OPTIMIZER`**).
- **Interval calibration:** Properly constructed OOS 95% prediction intervals achieve `92.9%–95.1%` (normal) and `94.6%–95.1%` (conformal) coverage on the corrected MPE sweep (`93.8%–94.9%` / `94.6%–95.4%` on preserved PR #4 MPE data), resolving the `4.1%–5.4%` unscaled-SE artifact.

---

## 4. Experiment A: Exact Multi-Step Cooperative MDP ([multistep_report.md](file:///Users/aaryasingh/Documents/drl-mappo/results/pr41_multistep_mdp/multistep_report.md))

Across `6,912` exact dynamic-programming evaluations (`N=3`, horizons `H in {1, 4, 8}`, transition dependence `tau in {0, 0.25, 0.5, 1.0}`, reward coupling `in {0, 0.25, 1.0}`, `KL in {0.01, 0.05, 0.15, 0.40}`, identity residual `<= 6.994e-15`):

- **Against exact local old-occupancy `G*`:** Whenever `I2 != 0`, `G2 = G1 + I2` reduces RMSE vs `G*` in **100%** of multi-step settings (`d_RMSE` down to `-0.04411` at `H=4, tau=0.25`).
- **Against actual multi-step return change `\Delta J = G* + E_shift` under additive rewards (`coupling = 0`) + state steering (`directional_chain`):**

| Mode | `H` | `tau` | `coupling` | `|I2|` | `|E_shift|` | `Shift / I2` | `d_RMSE(G2-G1)` vs `G*` | **`d_RMSE(G2-G1)` vs `\Delta J`** | `corr(I2, E_shift)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `directional_chain` | 4 | 0.25 | 0.0 | 0.00070 | 0.00223 | **3.11x** | -0.00065 | **+0.00004** (worse) | -0.205 |
| `directional_chain` | 4 | 0.50 | 0.0 | 0.00128 | 0.00442 | **4.19x** | -0.00117 | **+0.00025** (worse) | -0.233 |
| `directional_chain` | 8 | 0.25 | 0.0 | 0.00104 | 0.00290 | **2.96x** | -0.00101 | **+0.00022** (worse) | -0.302 |
| `directional_chain` | 4 | 0.50 | `all` | 0.01492 | 0.00505 | 0.27x | -0.03607 | **-0.02767** (helps) | -0.082 |
| `random_softmax` | 8 | 1.00 | 0.0 | 0.00773 | 0.02236 | **3.19x** | -0.01308 | -0.00436 | +0.146 |

This proves that **even without critic error, RNN mismatch, or Monte Carlo noise**, second-order local advantage weighting `I2` degrades actual `\Delta J` prediction in long-horizon tasks where multi-agent coordination occurs primarily through future state transitions (`E_shift`) rather than instantaneous single-step reward coupling.

---

## 5. Corrected MPE Mechanistic Experiments B, C, D & Recurrent Audit ([results/pr41_transfer_mpe/transfer_report.md](file:///Users/aaryasingh/Documents/drl-mappo/results/pr41_transfer_mpe/transfer_report.md))

Across `24` anchor checkpoints (`MPE_simple_spread_v3` & `MPE_simple_reference_v3`, `3` seeds × `4` updates `[15, 45, 75, 110]`):

- **Recurrent conditioning convention is NOT the primary bottleneck:** Across `stored_carry`, `zero_carry`, `burnin`, and `post_reset_full_episode`, aggregate `KL` (`0.03370–0.03441`), `G1` (`0.25551–0.26734`), and `I2` (`-0.00606` to `-0.00557`) remain nearly invariant.
- **Experiment B — Matched-KL Interpolation (`KL in {0.005..0.40}`, `100%` reachable, `ESS = 0.988 -> 0.407`):**
  - On `Simple Spread`, `r(g1, dy_d)` strengthens to `+0.668`–`+0.697` at `KL = 0.05..0.20` (and Stream B `ho_mc` reaches `r(ho_mc_g2, dy_d) = +0.636` vs `r(ho_mc_g1) = +0.613` at `KL = 0.10`), yet pooled OOS `d_RMSE(M2 - M1)` stays non-negative across `KL` (`+0.00114` to `+0.03874` in-sample; `-0.01103` only at `KL = 0.20` under `ho_mc`, positive at all other `KL`).
- **Experiment C — Rollout-Continuation MC Reference (`72` anchor/KL evals, `16` MC states × `16` rollouts):**
  - `r(A_gae, A_mc) = +0.126` (`+0.103` Reference, `+0.148` Spread); GAE inflates `|I2|` `~4.7×` (`0.0244` vs `0.0052`).
  - Replacing `A_gae` with `A_mc` lifts `Simple Spread` correlation with `\Delta J` to **`+0.707` (`mc_g1`)**, isolating **critic/GAE error** as a major loss of signal on MPE; however, `mc_g2` (`+0.645`) still trails `mc_g1`.
- **Experiment D — Evaluation Budget Scaling (`16, 64, 256` eval envs × `6` replicates):**
  - CRN SE calibration `Emp SD / Mean CRN SE = 0.87–1.24`.
  - Raising `eval_envs = 16 -> 64 -> 256` increases inter-replicate correlation cleanly (`Simple Reference`: `-0.106 -> +0.131 -> +0.570`; `Simple Spread` `native_a1`: `+0.253 -> +0.396 -> +0.783`), confirming `eval_envs = 64` sits near the noise threshold for small nominal updates, yet even against `1,536`-episode pooled targets `r(g2, pool)` (`+0.600` / `+0.788`) does not surpass `r(g1, pool)` (`+0.624` / `+0.801`).

---

## 6. Corrected Gated `HeuristicEnemySMAX` (`2s3z`) Validation ([results/pr41_smax_2s3z](file:///Users/aaryasingh/Documents/drl-mappo/results/pr41_smax_2s3z/analysis_complete_disc/mappo_report.md) & [results/pr41_transfer_smax_2s3z](file:///Users/aaryasingh/Documents/drl-mappo/results/pr41_transfer_smax_2s3z/transfer_report.md))

Because `MPE` is near-additive (`coupling ~ 0`), we ran a gated `5`-seed nominal validation (`TOTAL_TIMESTEPS=524,288`, `256` updates, `10` diag updates × `4` epochs = `200` checkpoints, `eval_envs=64`, `eval_steps=128`, `require_complete_episodes=True`, `include_wins=True`, [smax_2s3z_pr41_validation.json](file:///Users/aaryasingh/Documents/drl-mappo/configs/mappo/smax_2s3z_pr41_validation.json)) plus a `3`-seed (`12`-anchor, `72`-point) matched-KL / MC-continuation / reliability subset on `HeuristicEnemySMAX` (`2s3z`, `5` active agents with `avail_actions` masking):

### 6.1 Environment & Evaluation Verification
- **Strong learning curve across all `5` seeds:** Training `mean_returned_episode_return` rises from `0.2067` (`u=0`) to **`1.9571`** (`u=255`, range `1.7856–2.0000`).
- **Uncensored evaluation & masking parity:** `eval_paired_complete_ep_frac = 1.00000` across all `200` checkpoints (`mean_episode_len = 64.90`, range `50.38–75.82 < 128`), `active_agent_frac = 0.7646`, replay error `9.537e-07` (train and held-out), latency `44.68 ms/ckpt`.

### 6.2 In-Sample Epoch Surrogate Inflation vs. Held-Out Stream B GAE/MC

| PPO Epoch | `team_kl_mean` | In-Sample `raw_ep_g1` | In-Sample `raw_ep_pair` | Held-Out `ho_gae_ep_g1` | Held-Out `ho_mc_ep_g1` | `eval_diff_complete_disc_ep_return` | `eval_diff_win_rate` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `e=0` | `0.0206` | `+0.00464` | `-0.00007` | `+0.00022` | `+0.00005` | `+0.00070` | `-0.00375` |
| `e=1` | `0.0276` | `+0.00964` | `-0.00020` | `+0.00019` | `-0.00006` | `+0.00708` | `+0.01156` |
| `e=2` | `0.0369` | `+0.01460` | `-0.00035` | `+0.00028` | `+0.00011` | `+0.01406` | `+0.01750` |
| `e=3` | `0.0410` | **`+0.01873`** | `-0.00051` | `+0.00026` | `+0.00007` | `+0.01110` | `+0.01719` |

- Across `e=0..3` on the `2,048`-step training batch, in-sample `raw_ep_g1` grows **`~4×`** while Stream B held-out `ho_gae_ep_g1` and `ho_mc_ep_g1` remain near `10^-4` (`Mean Train–HO Gap G1 = +0.01166`, `RMS Train–HO Gap G2 = 0.01491`, `RMS GAE–MC Gap G2 = 0.00091`, `RMS Return Residual vs MC G2 = 0.00132`).
- Replacing in-sample `raw` with Stream B `ho_mc` cuts `FAR_conf` on `eval_diff_complete_disc_ep_return` from **`100.0%` (`raw`) -> `75.0%–87.5%` (`ho_gae`) -> `25.0%` (`ho_mc`)**.

### 6.3 Predictive Gate & Matched-KL on `SMAX 2s3z`
- **H6 Gate (`all_marl`, `ho_gae`, `eval_diff_complete_disc_ep_return`):** `m1_kl_g1` `RMSE = 0.03959`; `m2a_kl_g2` `d_RMSE = -0.00001 [-0.00009, +0.00007]`; `m2_kl_g1_i2` `d_RMSE = +0.00052 [-0.00004, +0.00142]`; `m3a_kl_cov_pp` `d_RMSE = -0.00000 [-0.00009, +0.00010]` (and similarly null on `ho_mc`, `eval_diff_win_rate`, `eval_diff_complete_ep_return`, `eval_diff_step_return`, and `leave_one_seed_out`). Verdict: **`NO_INCREMENTAL_SIGNAL_OVER_M1_DO_NOT_BUILD_OPTIMIZER`**.
- **Why incremental `I2` signal stayed null even on coupled `2s3z`:**
  1. Nominal per-update KL stays small (`mean = 0.0315`, `max = 0.0809`), keeping held-out `|ho_mc_ep_pair|` tiny (`std = 0.00015`, `max = 0.00062`).
  2. Evaluation SNR at `eval_envs = 64` remains `1.201` (`82.5%` unresolved return) and `1.152` (`93.0%` unresolved win rate). Increasing `eval_envs = 16 -> 64 -> 128` in `Experiment D` (`native_a1`, `4` replicates) raises replicate `r` from `-0.007 -> +0.305 -> +0.367` (`r(g1, pool) = +0.498`, `r(g2, pool) = +0.540`).
  3. Along matched-KL rays (`0.005..0.40`, `72` evaluations), Stream B `ho_mc` correlations strengthen at `KL = 0.02..0.10` (`r_ho_mc_g2 = +0.611..+0.765` vs `r_ho_mc_g1 = +0.512..+0.753`), yet OOS `cv_drmse_ho_mc_m2_vs_m1_disc` stays negligible/non-significant (`-0.00001` to `-0.00008` at `KL <= 0.10`, degrading to `+0.00424` at `KL = 0.40` where `ESS = 0.395`).

---

## 7. Answers to PR #4.1 Decision-Gate Questions

1. **Were PR #4's negative MPE conclusions an artifact of methodology (SE pairing, regression spec, CRN horizon, RNN carry, Stream B/C RNG coupling, or 64-env eval noise)?**
   - **No for the core negative conclusion; yes for two secondary artifacts.** Standardizing ridge regression without variance covariates (`m3a`), calibrating OOS 95% intervals (`94.6%–95.1%`), separating Stream B/C RNGs, isolating cross-fitting folds, and testing `eval_envs = 128–256` / `1,536`-episode pools all confirm that second-order `I2` / `Cov-PP` still fail to add reliable out-of-sample accuracy over `KL + G1` (`M1`).
2. **Which dominant physical/statistical mechanism broke transfer (`A`: state shift, `B`: small `KL`, `C`: critic/GAE error, `D`: eval noise, `E`: reward coupling)?**
   - **All four non-coupling bottlenecks act together:** multi-step `E_shift` (`2x–4x` `|I2|` in additive chains), in-sample batch overfitting + critic/GAE error (`r(A_gae, A_mc) = +0.126` on MPE, `+0.039` on SMAX `2s3z`), small nominal step `KL` (`~0.03`), and `64–128`-env CRN label noise (`82.5%–93.0%` unresolved).
3. **Recommended Next Steps (Pending Explicit Approval):**
   - **Do NOT build an interaction-aware adaptive update-rejection optimizer (`PR #5` remains blocked)** from single-step passive `I2` / `Cov-PP` statistics.
   - Any future work should focus either on **held-out first-order rollout validation** (`ho_mc` / `ho_gae` early-epoch stopping) or **multi-step occupancy-shift / strongly coupled high-KL regimes** evaluated with `>= 128–256` CRN episodes.
