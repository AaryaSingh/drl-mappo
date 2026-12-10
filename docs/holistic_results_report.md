# IA-MAPPO / GA-MAPPO Holistic Results Report

- **Branch:** `research/pr4-passive-mappo`
- **Active Optimizer Gate:** **CLOSED** (no active optimizer implemented; all PR #4.1, PR #4.2, and PR #5 work to date is passive diagnostic and specification work).
- **Primary Sources Synthesized:**
  - PR #4.1 Transfer-Failure & SMAX `2s3z` Validation: [`docs/pr41_transfer_failure_analysis.md`](pr41_transfer_failure_analysis.md)
  - PR #4.2 Experiment E (32 seeds, `2,073,600` candidate rows, `code_version: 24d4864-pr42-hardened`): `results/pr42_temporal_32seed/temporal_report.md`
  - PR #4.2 Experiment F (32 seeds, `1,766,016` rows, `code_version: 24d4864-pr42-hardened`): `results/pr42_budget_32seed/budget_report.md`
  - PR #5 Passive Amendments (Sections A–I, Gates Q1–Q10): `results/pr5_amendments/pr5_report.md`, `results/pr5_amendments/pr5_summary.json`
  - PR #5 Early-Stopping Spec: [`docs/pr5_heldout_early_stopping_spec.md`](pr5_heldout_early_stopping_spec.md)
  - PR #5.1 Neural OC-MAPPO Stage A Pilot: [`docs/pr51_stage_a_pilot.md`](pr51_stage_a_pilot.md), `results/pr51_stage_a_pilot/neural_oc_report.md`
  - Hanabi Neural MAPPO Integration & Pilot: [`docs/hanabi_integration.md`](hanabi_integration.md), `results/hanabi_pilot/hanabi_report.md`

---

## 1. Executive Summary Across Research Stages

| Stage | Scope & Scale | Core Question | Outcome |
|---|---|---|---|
| **PR #1–#3 (Synthetic Cooperative Games)** | Single-step games, adaptive shrinkage (`Cov-PP`, `I2`) | Can second-order interaction corrections improve joint-surrogate estimation? | **Yes in synthetic single-step settings**, motivating transfer testing in MAPPO. |
| **PR #4 & #4.1 (MPE & SMAX `2s3z` + Exact Multi-Step DP)** | `1,400` MPE checkpoints (`eval_envs=128`), `200` SMAX `2s3z` checkpoints (`5` seeds), `6,912` DP trials | Does `I2` / `Cov-PP` improve OOS return prediction over `KL + G1` (`M1`) in real MAPPO? | **No (`NO_INCREMENTAL_SIGNAL_OVER_M1_DO_NOT_BUILD_OPTIMIZER`).** Identified state-visitation shift, in-sample overfitting, GAE error, small nominal KL, and CRN eval noise as bottlenecks. |
| **PR #4.2 Experiment E (Cross-Time `T2`, 32 Seeds)** | `32` seeds, `2,073,600` candidate rows (`3x4` & `5x16`, `H in {4..64}`, `B in {16..4096}`) | Does cross-time `T2` beat `G1` and shrunk `I2` (`cov_i2`) at `B <= 256`? | **Statistically yes, practically no.** Beats both with 95% CI excluding zero at `B=16`, but **0/6** primary cells reach the 10% practical RMSE threshold at `B <= 256`. |
| **PR #4.2 Experiment F (Error Budget, 32 Seeds)** | `32` seeds, `1,766,016` rows (`exact`, `mc`, `gae95`, `gae0`, `e0/e2/e8`) | How do critic error, same-batch optimism, and destructive interference limit `cov_i2`? | Critic error erodes `cov_i2` RMSE gains under `mc`/`gae95`; same-batch optimism reaches `+1.29` (`mc`) to `+5.02` (`gae95_e8`) in `5x16`; `cov_i2` cuts destructive-interference FAR by >=10 pt in coupled `3x4` (and `5x16` at `B=256` for `gae95`/`gae0`), but incidence is `0.3%` coupled / `0.0%` additive. |
| **PR #5 Passive Amendments (Gates Q1–Q10)** | Exact ceilings, SGD/Adam optimism scaling, gradient covariance, OC vs holdout vs CV-Refit | What drives optimization-induced optimism, and can zero-holdout OC / CV-Refit match or beat data-splitting holdout at equal budget? | **All 10 diagnostic gates verified.** Exact population `G1` ceiling regret is `0.0`; SGD optimism scales as `B^-1.023` and Adam step-1 as `B^-0.513`; at equal budget, `OC` and `CV-Refit` (`mean ΔJ = 0.478666`) outperform `holdout` (`0.392759`). |
| **PR #5.1 Neural OC Stage A Pilot** | `72` checkpoints across `gru64_shared`, `mlp64_shared`, `gru64_ind`, and 8-epoch stress `ref_gru64_stress` | Do matrix-free neural gradient covariance & Adam optimism estimators track empirical optimism in real MAPPO? | **Stage A passed (`76/76` tests).** Stress optimism jumps to `+0.20361`; `opt_adam_precond` (`r=+0.972`) and `opt_adam_influence` (`r=+0.961`) correlate strongly, though `opt_adam_precond` over-penalizes nominal runs (`+0.04009` bias). |
| **Hanabi Neural MAPPO Pilot** | 2-player 5x5 Hanabi (`w=128`, `202,389` params, `32` updates, `131,072` steps, `eval_steps=128`) | Does neural MAPPO learn Hanabi with acting-player masking, and does reuse induce optimism? | **Pilot passed (`79/79` tests).** `J00` rises `0.000 -> 2.4375` (`life_exhaustion_rate` drops `1.000 -> 0.1875`); `u=31` epoch-4 optimism reaches `+0.05622` (`train_g1=+0.05338` vs `ho_gae_g1=-0.00284`). |

---

## 2. PR #4.1: Why Synthetic Findings Did Not Transfer to MAPPO

Across `6,912` exact multi-step DP trials, `1,400` corrected MPE checkpoints (`eval_envs = 128`, `eval_steps = 36`), `24` MPE diagnostic anchors (`144` matched-KL points), and `200` `HeuristicEnemySMAX` (`2s3z`) checkpoints (`5` seeds, `eval_paired_complete_ep_frac = 1.00000`), PR #4.1 isolated five mechanisms:

1. **Multi-step state-visitation shift (`Experiment A`):** In `directional_chain` with `coupling = 0.0` (additive rewards + state steering), `|E_shift| / |I2| = 2.96x–4.19x` (`H=4..8`, `tau in {0.25, 0.50}`) with `corr(I2, E_shift) = -0.205 to -0.302`. Even with exact Q-values and zero sampling variance, `G2` degrades `Delta J` RMSE relative to `G1` (`d_RMSE = +0.00004` to `+0.00025`).
2. **In-sample PPO rollout overfitting:** On SMAX `2s3z`, evaluating on the training batch causes `raw_ep_g1` to inflate `~4x` across PPO epochs `e=0..3` (`+0.00464 -> +0.01873`) while Stream B held-out `ho_gae_ep_g1` (`+0.00019..+0.00028`) and `ho_mc_ep_g1` (`-0.00006..+0.00011`) stay flat. Using Stream B `ho_mc` cuts confident false-alarm rate (`FAR_conf`) on harmful updates from `100.0%` (`raw`) to `25.0%` on SMAX `2s3z` (`43.5%` / `37.0%` on corrected MPE).
3. **Critic/GAE error:** Centralized GAE (`lambda = 0.95`) correlates weakly with rollout-continuation MC advantages on MPE (`r = +0.126` overall) and inflates `|I2|` by `~4.7x` (`0.0244` vs `0.0052`). Replacing `A_gae` with `A_mc` lifts `Simple Spread` correlation with `Delta J` to `+0.707` (`mc_g1`), though `mc_g2` (`+0.645`) still trails `mc_g1`.
4. **CRN evaluation noise:** At `eval_envs = 64–128`, `86.1%` of corrected MPE checkpoints and `82.5%` (return) / `93.0%` (win rate) of SMAX `2s3z` checkpoints remain statistically unresolved (`|eval_diff| <= 1.96 * SE`, `Implied SNR = 1.15–1.44`).
5. **Small nominal PPO step sizes:** Under nominal LR (`0.002`), `team_kl_mean <= 0.0809` (`mean = 0.0315` on SMAX `2s3z`), keeping held-out `|ho_mc_ep_pair|` at `std = 0.00015` (`max = 0.00062`).

---

## 3. PR #4.2 Experiment E: Finite-Sample Cross-Time Second-Order Term `T2` (32 Seeds)

- **Scale:** `32` seeds pooled, `2,073,600` candidate rows, `500` MDP-clustered bootstrap resamples.
- **Primary slice:** Additive rewards, MC advantages, `KL = 0.03`, `H >= 16`, transition modes pooled.
- **Pre-specified decision:**
  - **Does a `T2` estimator beat both `G1` and shrunk-`I2` (`cov_i2`) at `B <= 256` in every primary cell (95% CI excluding zero)?** **YES.**
  - **By at least 10% (practical threshold)?** **NO** (0/6 primary cells reach `-10%` at `B <= 256`).

| Size | `H` | Smallest `B` (both CIs exclude zero) | Smallest `B` (>= 10% lower RMSE than both) |
|---|---:|---|---|
| `3x4` | 16 | `B=16` (`cov_s2_d50`: `-1.6%` vs `G1`, `-1.1%` vs `cov_i2`) | `B=4096` (`cov_s2_d90`: `-23.2%` vs `G1`, `-19.3%` vs `cov_i2`) |
| `3x4` | 32 | `B=16` (`cov_s2_d50`: `-1.3%` vs `G1`, `-0.9%` vs `cov_i2`) | `B=4096` (`cov_s2_d90`: `-21.7%` vs `G1`, `-18.4%` vs `cov_i2`) |
| `3x4` | 64 | `B=16` (`cov_s2_d50`: `-0.9%` vs `G1`, `-0.5%` vs `cov_i2`) | `B=4096` (`cov_s2_d90`: `-18.9%` vs `G1`, `-15.5%` vs `cov_i2`) |
| `5x16` | 16 | `B=16` (`cov_s2_d90`: `-3.6%` vs `G1`, `-2.3%` vs `cov_i2`) | `none` |
| `5x16` | 32 | `B=16` (`cov_s2_d90`: `-2.8%` vs `G1`, `-2.0%` vs `cov_i2`) | `none` |
| `5x16` | 64 | `B=16` (`cov_s2_d50`: `-1.0%` vs `G1`, `-0.6%` vs `cov_i2`) | `none` |

**Key structural takeaway:** Unshrunk `g2t` has a large exact-limit ceiling (`-79%` to `-93%` RMSE vs `G1` for additive `MC` at `H >= 16`), but its finite-sample variance explodes with horizon and team size (e.g., `+50%*` at `3x4, H=64, B=16`, `+43%*` at `5x16, H=64, B=16`, and `+289%*` with `exact` advantages at `3x4, H=64, B=16`). Lookback decay (`cov_s2_d50`) + shrinkage suppresses the variance spike, leaving only a `-0.9%` to `-3.6%` improvement at `B=16` and `-1%` to `0%` at `B=256`. Higher `KL = 0.1` worsens unshrunk/full-horizon `cov_s2` at realistic batch sizes (e.g., `+45%*` at `5x16, H=64, B=256`).

---

## 4. PR #4.2 Experiment F: Error Budget with Imperfect Critics & Same-Batch Candidates (32 Seeds)

- **Scale:** `32` seeds pooled, `1,766,016` rows, `500` MDP-clustered bootstrap resamples.

### 4.1 Critic Quality (`KL = 0.03`, `H = 32`, Coupled Rewards, Independent Candidates)
Pre-specified threshold: `cov_i2` achieves >= 10% RMSE reduction vs `G1` with 95% CI excluding zero:

| Size | Advantages | `corr(A, A_exact)` | `B=64` `cov_i2` | >=10%? | `B=256` `cov_i2` | >=10%? |
|---|---|---:|---:|---|---:|---|
| `3x4` | `exact` | `1.00` | `-23.4%*` | yes | `-41.6%*` | yes |
| `3x4` | `mc` | `0.25` | `-1.4%*` | no | `-6.9%*` | no |
| `3x4` | `gae95_e0` | `0.32` | `-2.5%*` | no | `-10.9%*` | yes |
| `3x4` | `gae95_e2` | `0.26` | `-1.9%*` | no | `-8.8%*` | no |
| `3x4` | `gae95_e8` | `0.11` | `-0.2%*` | no | `-1.9%*` | no |
| `3x4` | `gae0_e0` | `0.68` | `-12.1%*` | yes | `-30.0%*` | yes |
| `5x16` | `exact` | `1.00` | `-9.3%*` | no | `-26.5%*` | yes |
| `5x16` | `mc` | `0.25` | `-0.4%*` | no | `-1.5%*` | no |
| `5x16` | `gae95_e0` | `0.31` | `-0.6%*` | no | `-2.7%*` | no |
| `5x16` | `gae95_e2` | `0.26` | `-0.4%*` | no | `-2.2%*` | no |
| `5x16` | `gae95_e8` | `0.11` | `+0.1%*` | no | `-0.3%*` | no |
| `5x16` | `gae0_e0` | `0.67` | `-3.2%*` | no | `-11.9%*` | yes |

Adding `T2` (`cov_s2_d50`) does not change any practical pass/fail outcome in this slice.

### 4.2 Same-Batch Optimism vs. Held-Out Evaluation (`KL = 0.03`, `H = 32`, Coupled Rewards)
- **In-sample bias dominates held-out bias** when advantages are noisy and team size grows (`5x16`, `80` tabular policy parameters — a lower bound for neural policies):
  - At `3x4, B=64` (`1` step): in-sample `G1 bias / |Delta J|` is `+0.02` (`exact`), `+0.27` (`mc`), `+0.17` (`gae95_e0`), `+0.21` (`gae95_e2`), `+0.87` (`gae95_e8`), whereas held-out bias is `+0.01` across all five.
  - At `5x16, B=64` (`1` step / `8` steps): in-sample `G1 bias / |Delta J|` rises to `+0.08` (`exact`), **`+1.29` / `+1.31` (`mc`)**, `+0.81` / `+0.82` (`gae95_e0`), `+1.09` / `+1.10` (`gae95_e2`), and **`+4.98` / `+5.02` (`gae95_e8`)**, while held-out bias remains `+0.00` to `+0.01`.
  - At `5x16`, `cov_i2` fails the 10% RMSE threshold across all non-`exact` / non-`gae0_e0` rows at `B <= 256` (both in-sample and held-out).

### 4.3 Destructive Interference (`KL = 0.03`, `H = 32`, Independent Candidates with `G1 > 0` and `Delta J < 0`)
- **Incidence:** `0.3%` of random directions in coupled MDPs (`54/512` MDPs in `3x4`, `74/512` MDPs in `5x16`), and **`0.0%`** in additive `3x4` (`1/512` MDPs).
- **False-accept rate (FAR) reduction (>= 10 pt target vs `G1`):**
  - `3x4` coupled: `cov_i2` meets the 10-pt drop at both `B=64` and `B=256` for `exact` (`-53.3 pt` / `-77.8 pt`), `mc` (`-10.6 pt` / `-25.5 pt`), `gae95_e0` (`-15.8 pt` / `-33.7 pt`), `gae95_e2` (`-13.3 pt` / `-29.6 pt`), `gae0_e0` (`-36.3 pt` / `-61.0 pt`), `gae0_e2` (`-19.8 pt` / `-36.6 pt`), and at `B=256` for `gae95_e8` (`-14.3 pt`; `B=64` is `-6.4 pt`), with false-reject rate changes on beneficial candidates between `-0.7 pt` and `+0.0 pt`.
  - `5x16` coupled: `cov_i2` meets the 10-pt drop at `B=64` only for `exact` (`-30.0 pt`) and `gae0_e0` (`-14.6 pt`), and at `B=256` for `exact` (`-55.2 pt`), `gae95_e0` (`-13.3 pt`), `gae95_e2` (`-11.6 pt`), `gae0_e0` (`-29.7 pt`), and `gae0_e2` (`-16.2 pt`); `mc` (`-4.1 pt` at `B=64`, `-9.4 pt` at `B=256`) and `gae95_e8` (`-2.0 pt`, `-4.7 pt`) remain below 10 pt.

---

## 5. PR #5 Passive Amendments: Optimism, Covariance & Rollout Reuse (`Q1–Q10`)

Implementing PR #5 passive research amendments (`src/ia_mappo/pr5_diagnostics.py`, `pr5_covariance.py`, `pr5_optimism.py`, `pr5_selection.py`, `72/72` tests passing) produced the following confirmatory gate results (`results/pr5_amendments/pr5_summary.json`):

| Gate | Metric | Observed Value | Interpretation |
|---|---|---:|---|
| **Q1** | Population ceiling regret (`g1_exact_pop`) | `0.000000` (train regret: `0.000000`) | Exact population `G1` selects zero-regret candidates in this benchmark. |
| **Q2** | Fixed-`P` SGD optimism batch exponent | `1.023` (expected `~1.0`) | Confirms theoretical `O(1/B)` in-sample optimism scaling under SGD. |
| **Q3** | Additive shared-reward `Cov` outer-product max error | `1.857e-03` | Verifies shared-reward covariance decomposition. |
| **Q4** | Law of total covariance residual | `5.551e-17` | Machine-precision exactness of total covariance identity. |
| **Q5** | Independent-actor off-diagonal block contribution | `0.000e+00` | Confirms cross-agent gradient dependence vanishes under independent actors where applicable. |
| **Q6** | Step-1 Adam optimism batch exponent | `0.513` (expected `~0.5`) | Confirms `O(1/sqrt(B))` optimism scaling for adaptive first-step Adam updates. |
| **Q7** | Zero-holdout OC RMSE vs population | `0.002181` (uncorrected: `0.005596`) | Analytical optimism correction (`OC`, `LOCO` also `0.002181`) cuts RMSE vs population by `~61%` without holding out data (benchmark `held_out`: `0.001551`). |
| **Q8** | Confirmatory OC vs Standard regret | `OC=0.000000` vs `Std=0.000000` | Both achieve zero regret on the confirmatory gate. |
| **Q9** | Dev-selected paired incumbent `c` | `0.0` (`c=0.0: 0.4671`, `0.5: 0.4242`, `1.0: 0.3358`) | Penalizing uncertainty (`c > 0`) degraded dev performance, selecting `c = 0.0`. |
| **Q10** | Confirmatory equal-budget mean `Delta J` | `holdout=0.392759`, `OC=0.478666`, `CV-Refit=0.478666`, `Standard=0.478666`, `reduced_data=0.392759` | Splitting rollout data for held-out validation (`holdout`) loses `0.085908` mean `Delta J` (`regret = 0.085908`), whereas full-budget `OC` and `CV-Refit` preserve `0.478666` (`regret = 0.0`). |

---

## 6. PR #5.1 Neural OC-MAPPO Stage A Pilot (`results/pr51_stage_a_pilot`)

Moving from tabular/Gaussian experiments to actual neural MAPPO policies ([`docs/pr51_stage_a_pilot.md`](pr51_stage_a_pilot.md)):

| Run ID | Arch | Width | Shared | Actor Params | Epochs | LR | Final Optimism (GAE) | Final Optimism (MC) | Grad Noise Trace | Cross-Agent Cov Ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stage_a_spread_gru64_shared` | `gru` | 64 | 1 | 30,533 | 4 | 0.002 | +0.01336 | +0.01269 | 1.4960e-01 | -0.063 |
| `stage_a_spread_mlp64_shared` | `mlp` | 64 | 1 | 5,701 | 4 | 0.002 | +0.00951 | +0.00915 | 1.0954e-01 | -0.066 |
| `stage_a_spread_gru64_ind` | `gru` | 64 | 0 | 91,599 | 4 | 0.002 | +0.00533 | +0.00603 | 7.7232e-02 | +0.000 |
| `stage_a_ref_gru64_stress` | `gru` | 64 | 1 | 33,650 | 8 | 0.006 | +0.20361 | +0.20373 | 8.4970e-01 | +0.015 |

- **Optimism calibration (`epochs > 0`):** `opt_adam_precond` achieves `r = +0.972` vs empirical optimism (`GAE` & `MC`) with `+0.04009` bias (over-penalizing nominal updates, while recovering `+0.52812` on the 8-epoch stress run where `final_epoch` dropped to `-0.59692`). `opt_adam_influence` (`r = +0.961` vs GAE, `r = +0.941` vs LOGO ref) and `opt_sgd_heuristic` (`r = +0.927` vs GAE, `r = +0.996` vs LOGO ref) under-penalized (`-0.04989` and `-0.05680` bias).

---

## 7. Hanabi Neural MAPPO Integration & Pilot (`results/hanabi_pilot`)

Integrated 2-player, 5-color, 5-rank Hanabi ([`docs/hanabi_integration.md`](hanabi_integration.md)) with `HanabiWorldStateWrapper` (no actor observation leakage), legal-action masking, acting-player PPO loss masking (`MASK_INACTIVE_ACTOR_LOSS=True`), mixed-checkpoint contrast (`J00, J0k, Jk0, Jkk`), symmetric cross-play, and `OBLAgentR2D2` support:

- **Masking invariants verified (`79/79` tests passing):** Inactive players contribute zero action-ratio deviation (`|ratio - 1.0| < 1e-6`), and same-timestep pairwise interaction statistics vanish (`raw_trans_pair == raw_env_pair == raw_ep_pair == 0.0` at `atol=1e-7`).
- **Pilot (`hanabi_pilot_w128_e4`, `32` updates, `131,072` steps, `1650.1 steps/s` CPU):** Complete-episode evaluation score `J00` rose from `0.000` (`u=0`, `life_exhaustion_rate=1.000`) to `0.625` (`u=15`, `0.6875`) to `2.4375` (`u=31`, `0.1875`). At `u=31`, in-sample `train_g1` grew `+0.01126 -> +0.05338` across epochs `1..4` while held-out `ho_gae_g1` remained `-0.00064 -> -0.00284` (`optimism_gae = +0.05622`).
- **Audit Fixes & Matched-Budget Smoke Comparison ([`docs/hanabi_audit_and_experiments.md`](hanabi_audit_and_experiments.md), `results/hanabi_smoke_matched`, `results/hanabi_gpu_smoke`):** Fixed `MultiAgentEnv.step` auto-reset masking `out_of_lives` on terminal bombed steps, added `CRITIC_STATE_MODE="agent_specific"` for `N=2..5`, added `CRITIC_TYPE="decentralized"` (IPPO), and benchmarked GPU-resident active optimizer modes at `131k` steps on CPU and `NVIDIA L40S` (`7641330`, `559.14 MiB` peak GPU memory, `10m39s`).
- **Stage A 10M-Step H100 Results ([`docs/hanabi_stage_a_10m_report.md`](hanabi_stage_a_10m_report.md), `results/hanabi_stage_a_baselines`, `results/hanabi_matched_10m`):** Completed all `6` H100 array tasks (`7641331_[0-2]`, `7641332_[0-2]`, `68k–104k steps/s`):
  - **Width scaling (`w=128 -> 256 -> 512`):** `final_eval_score` improves `4.698 -> 5.566 -> 5.094`, while final-epoch empirical optimism grows **`3.70x`** (`+0.01928 -> +0.03236 -> +0.07125`), closely tracked by `adam_precond_trace` (`4.22x`: `866.6 -> 3659.3`) while raw `grad_noise_trace` barely shifts (`1.36x`: `1.069 -> 1.451`).
  - **Matched-budget 6-arm 10M comparison:** `arm1_standard_4ep` (`4.934 [4.844, 5.023]`, `AUC=3.937`, `5.6%` bomb rate) beat `arm2_standard_8ep` (`4.600`, `20.7%` bomb rate), `arm3_tuned_fixed_2ep` (`3.849`), `arm4_kl_early_stop` (`4.518`, `mean_sel_ep=8.00`), `arm5_heldout_g1` (`4.501`, `mean_sel_ep=3.82`, `9.1%` bomb rate, `-20%` update tax), and `arm6_oc_mappo` (`4.633`, `mean_sel_ep=8.00` because `sgd_trace_heuristic` is ~`1,600x` smaller than Adam optimism). Next test ([`configs/mappo/hanabi_stage_a_oc_adam.json`](../configs/mappo/hanabi_stage_a_oc_adam.json)) swaps in `adam_precond_heuristic`.

---

## 8. Synthesis & Next Research Gate

1. **Do NOT implement an interaction-aware (`I2` / `Cov-PP` / `T2`) active optimizer:**
   - PR #4.1 showed no OOS gain over `KL + G1` on MPE or SMAX `2s3z`, plus structural degradation from state-visitation shift `E_shift` in additive multi-step tasks.
   - PR #4.2 Experiment E (`32` seeds) showed `T2` fails the 10% practical RMSE threshold at `B <= 256` across all 6 primary cells.
   - PR #4.2 Experiment F (`32` seeds) showed critic error + same-batch optimism dominate finite-sample behavior, and `0.3%` / `0.0%` destructive-interference incidence does not justify global second-order gating.
2. **Active OC-MAPPO remains CLOSED pending GPU Stage B/C & Hanabi dev runs:**
   - Run PR #5.1 Stage B ([`configs/mappo/pr51_stage_b_mpe.json`](../configs/mappo/pr51_stage_b_mpe.json)) via [`scripts/pace_ice/pr51_neural_oc_gpu.sbatch`](../scripts/pace_ice/pr51_neural_oc_gpu.sbatch) and Hanabi dev/scaling ([`configs/mappo/hanabi_dev_baseline.json`](../configs/mappo/hanabi_dev_baseline.json), [`configs/mappo/hanabi_scaling.json`](../configs/mappo/hanabi_scaling.json)) via [`scripts/pace_ice/hanabi_h100.sbatch`](../scripts/pace_ice/hanabi_h100.sbatch) on PACE ICE H100 before any active OC-MAPPO decision.
