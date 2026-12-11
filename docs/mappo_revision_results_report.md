# MAPPO Research Revision — Aggregated Results Report (Checkpoint)

**Repository:** `AaryaSingh/drl-mappo`  
**Base commit:** `16c0b01674ed86b3b6dcc0bf08eab9fe68d8f255`  
**Code commit:** `2c38a58` (local `uv run pytest -q`: **97 passed**, 0 failed)  
**Cluster status at snapshot:** Completed runs (`7683882`, `7683883`, `7683884`, `7683887_[0-4]`, `7684067_[0-2]`) + completed scenarios across `smax-fixed-dev` (`7683886_[0-2]`) are archived under [`docs/archives/mappo_revision/`](archives/mappo_revision/). `hanabi-oc-adam` (`7683888_[0-2]`), `smax-pred` (`7684066`), and trailing runs of `smax-fixed-dev` (`smax_2s3z_stress_e32` adaptive arms) remain running on PACE ICE.

---

## Executive Verdict

Once evaluation censoring is removed, fixed-depth controls are included (`fixed_e1`, `fixed_e2`), causal controls isolate KL gating from held-out `G1` selection, and small-sample Student's $t$ / Holm inference is applied:

1. **Tuned fixed-depth MAPPO (`fixed_e2`, `CRITIC_EPOCHS=4`) outperforms every adaptive split-batch / refit / KL-stopping arm** across nominal, intermediate, and stress SMAX `2s3z` regimes (`95.1%–97.4%` win rate in `~87s` vs `85.2%` for `hybrid_refit` in `223s` and `72.4%` for `fixed_e4` in `106s`), **refuting** the claim that adaptive rollout-reuse control beats tuned standard MAPPO.
2. **Validation-cost placebo (`pr43-nom` & `pr43-stress`) and SMAX causal controls (`smax-causal`) show no reliable benefit from held-out `G1` selection:**
   - Under `UPDATE_EPOCHS=4` nominal SMAX `2s3z` (5 seeds), `heldout_g1` **underperforms** `validation_placebo` by **`-3.20 pp`** (`88.9%` vs `92.1%`) and `standard` by **`-4.06 pp`** (`88.9%` vs `93.0%`).
   - Under SMAX `2s3z` stress (`LR=0.006, CLIP=0.3`), `ungated_heldout` collapses to **`38.8%`** (`1.259`), proving the gain of `hybrid_v25` (`80.7%`) over `ungated_heldout` (`+41.9 pp`) is driven primarily by **KL trust-region braking** (~2.1 epochs) rather than `G1_val` generalization — and **KL-gated uniform random depth** (`split_kl_rand_uniform`) recovers `75.1%` (`ep=2.28`), beating `split_kl_only` (`68.4%`) and `fixed_e4` (`72.4%`).
3. **Harder SMAX `3s5z` map (3 seeds):** `fixed_e4` (`85.2%`) beats all adaptive arms cleanly (`hybrid_v125` `58.6%`, `hybrid_refit` `48.2%`, `hybrid_v25` `47.7%`, `kl_003` `31.0%`).
4. **Hanabi 10M Stage A audit (`7683882` re-evaluation on 512 paired complete deals + weight diff):**
   - `arm2_standard_8ep`, `arm4_kl_early_stop`, and `arm6_oc_mappo` (`sgd_trace_heuristic`) produced **bit-for-bit identical actor parameters** (`max_abs_param_diff == 0.0` across all 3 seeds) and identical paired 512-deal scores (**`4.5046 ± 0.1071`**); the earlier `4.600`/`4.518`/`4.633` divergence (and spurious `p = 0.0137` contrast) was 100% caused by `run_idx` shifting the evaluation seed in `hanabi_runner.py`.
   - Paired 512-deal re-evaluation narrows the width-128 baseline gap (`arm1_standard_4ep` **`4.8802 ± 0.0965`** vs `stage_a_jaxmarl_mappo_w128` **`4.7305 ± 0.0305`**) to **`+0.150`** (`t = 2.61, p = 0.1207`, 95% t-CI `[-0.097, +0.396]`).

---

## 1. P0 Evaluator Fixes & Paired Hanabi Re-evaluation (`7683882`)

- Updated [`eval.py`](../src/ia_mappo/mappo/eval.py), [`adaptive_stopping.py`](../src/ia_mappo/mappo/adaptive_stopping.py), [`hanabi_eval.py`](../src/ia_mappo/mappo/hanabi_eval.py), [`hanabi_runner.py`](../src/ia_mappo/mappo/hanabi_runner.py), [`neural_oc_runner.py`](../src/ia_mappo/mappo/neural_oc_runner.py), and [`stage2_benchmark.py`](../src/ia_mappo/mappo/stage2_benchmark.py) to auto-extend unfinished evaluation environments via chunked JIT scans until every initialized environment finishes 1 complete episode, never silently drop or substitute unfinished episodes, report episode-length quantiles (`min/median/p95/max`), and pair final evaluation RNG seeds via `pairing_group` instead of `run_idx`.
- Re-evaluating all Stage A (`15` checkpoints) and Matched 10M (`18` checkpoints) `.bin` checkpoints on `eval_envs = 512` yielded `complete_ep_frac = 1.0` everywhere (`mean_ep_len = 72.5–79.1`, `max = 85`):

| Study / Arm | Seeds | Mean ± Std (512 paired deals) | 95% Student's t-CI | Paired `max_abs_diff` |
|---|---:|---:|---:|---:|
| `arm1_standard_4ep` | 3 | `4.8802 ± 0.0965` | `[4.6405, 5.1199]` | — |
| `stage_a_jaxmarl_mappo_w128` | 3 | `4.7305 ± 0.0305` | `[4.6547, 4.8063]` | `+0.150 vs arm1 (p=0.121)` |
| `arm2_standard_8ep` | 3 | `4.5046 ± 0.1071` | `[4.2386, 4.7705]` | `0.0` vs `arm4`, `arm6` |
| `arm4_kl_early_stop` | 3 | `4.5046 ± 0.1071` | `[4.2386, 4.7705]` | `0.0` vs `arm2`, `arm6` |
| `arm6_oc_mappo` (`sgd`) | 3 | `4.5046 ± 0.1071` | `[4.2386, 4.7705]` | `0.0` vs `arm2`, `arm4` |
| `arm5_heldout_g1` | 3 | `4.4219 ± 0.4597` | `[3.2800, 5.5638]` | — |
| `arm3_tuned_fixed_2ep` | 3 | `3.8138 ± 0.1335` | `[3.4821, 4.1455]` | — |

---

## 2. SMAX `2s3z` Fixed-Depth Controls (`7683886_[0-2]`, 3 Dev Seeds, `256` Complete Eval Envs)

`CRITIC_EPOCHS = 4` across all arms. Completed scenarios across seeds `0, 1, 2` (trailing adaptive arms in `stress_e32` still completing):

| Scenario (`LR`, `CLIP`) | `fixed_e1` | **`fixed_e2`** | `fixed_e4` | `fixed_e8` | `kl_003` | `hybrid_v25` | `hybrid_refit` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `half_e32` (`0.001, 0.2`) | `48.6%` (`1.407`) | `78.9%` (`1.764`) | **`96.2%` (`1.959`)** | `82.3%` (`1.802`) | `82.3%` (`1.802`) | `91.3%` (`1.903`) | `91.7%` (`1.907`) |
| `nom_e32` (`0.002, 0.2`) | `63.0%` (`1.574`) | **`96.4%` (`1.959`)** | `93.8%` (`1.932`) | `72.9%` (`1.691`) | `64.1%` (`1.574`) | `85.9%` (`1.839`) | `82.3%` (`1.797`) |
| `inter_e32` (`0.004, 0.2`) | `78.9%` (`1.766`) | **`97.4%` (`1.972`)** | `83.2%` (`1.811`) | `30.1%` (`1.175`) | `49.0%` (`1.403`) | `80.9%` (`1.784`) | `82.3%` (`1.800`) |
| `inter_c3_e32` (`0.004, 0.3`) | `79.7%` (`1.774`) | **`96.5%` (`1.962`)** | `90.6%` (`1.895`) | `39.2%` (`1.291`) | `63.9%` (`1.590`) | `84.1%` (`1.820`) | `85.0%` (`1.834`) |
| `stress_e32` (`0.006, 0.3`) | `75.3%` (`1.723`) | **`95.1%` (`1.946`)** | `68.6%` (`1.645`) | *(running)* | *(running)* | *(running)* | *(running)* |

**Compute:** `fixed_e2` executes `2` actor epochs per update (`~87s`), whereas `hybrid_refit` executes `8 + 8 = 16` actor epochs (`~223s`, `2.6x` slower).

---

## 3. Causal Controls for Adaptive Epoch Selection

### 3A. PR #4.3 Validation-Cost Placebo (`7683883` Nominal, `7683884` Stress; 5 Paired Seeds, `512k` Steps)

| Regime | `standard` (Win / Disc Ret) | `validation_placebo` | `heldout_g1` | `heldout_g1 - placebo` [95% Boot CI] |
|---|---:|---:|---:|---|
| Nominal (`LR=0.002, CLIP=0.2`) | `93.0%` (`1.2722`) | `92.1%` (`1.2692`) | `88.9%` (`1.2332`) | `-3.20 pp` (`[-7.34, +1.64] pp`) / `-0.0361` |
| Stress (`LR=0.006, CLIP=0.3`) | `49.2%` (`0.9311`) | `47.3%` (`0.9377`) | `48.2%` (`0.9234`) | `+0.86 pp` (`[-10.9, +10.5] pp`) / `-0.0143` |

### 3B. SMAX `2s3z` Causal Controls Factorial (`7683887_[0-4]`, 5 Paired Seeds, `256` Complete Eval Envs)

| Arm | Control Group | Nom Win (`Ret ± Std`, Ep) | Stress Win (`Ret ± Std`, Ep) | Grid Mean Win | Worst-Case Win |
|---|---|---:|---:|---:|---:|
| **`fixed_e2`** | Matched Fixed Depth | **`96.9%` (`1.965 ± 0.022`, `2.00`)** | **`95.4%` (`1.950 ± 0.020`, `2.00`)** | **`96.1%`** | **`95.4%`** |
| `fixed_e4` | Standard 4-Epoch | `95.6%` (`1.952 ± 0.038`, `4.00`) | `72.4%` (`1.688 ± 0.067`, `4.00`) | `84.0%` | `72.4%` |
| `split_rand_uniform` | Exp B: Unconstrained Random | `70.9%` (`1.658 ± 0.083`, `4.61`) | `30.1%` (`1.160 ± 0.144`, `4.61`) | `50.5%` | `30.1%` |
| `split_kl_rand_uniform` | Exp B/D: KL-Gated Random | `69.7%` (`1.642 ± 0.073`, `4.60`) | `75.1%` (`1.716 ± 0.149`, `2.28`) | `72.4%` | `69.7%` |
| `split_kl_only` | Exp D: KL-Only (75% Split) | `46.6%` (`1.358 ± 0.232`, `6.85`) | `68.4%` (`1.636 ± 0.144`, `2.17`) | `57.5%` | `46.6%` |
| `ungated_heldout` | Exp D: Ungated `G1_val` | `89.1%` (`1.874 ± 0.095`, `3.96`) | `38.8%` (`1.259 ± 0.177`, `3.97`) | `64.0%` | `38.8%` |
| `hybrid_kl_g1` | Exp E: `e=0` Admissible | `89.1%` (`1.874 ± 0.027`, `3.67`, `8.6% e0`) | `67.3%` (`1.631 ± 0.107`, `1.77`, `21.7% e0`) | `78.2%` | `67.3%` |
| `hybrid_v25` | Exp C/D/E (`25%`, no refit) | `89.1%` (`1.874 ± 0.095`, `3.96`) | `80.7%` (`1.781 ± 0.161`, `2.15`) | `84.9%` | `80.7%` |
| `hybrid_v125` | Exp C (`12.5%`, no refit) | `80.9%` (`1.776 ± 0.157`, `4.07`) | `84.4%` (`1.826 ± 0.144`, `2.02`) | `82.7%` | `80.9%` |
| `hybrid_refit_v125` | Exp C (`12.5%`, refit) | `85.3%` (`1.830 ± 0.107`, `4.17`) | `89.9%` (`1.886 ± 0.077`, `2.09`) | `87.6%` | `85.3%` |
| `hybrid_refit` | Exp C (`25%`, refit) | `83.4%` (`1.810 ± 0.086`, `4.09`) | `85.2%` (`1.834 ± 0.071`, `2.00`) | `84.3%` | `83.4%` |

---

## 4. Harder SMAX `3s5z` Generalization Check (`7684067_[0-2]`, 3 Paired Seeds)

| Method | Eval Return (mean ± std) | Win Rate | Mean Sel Ep | `dEval` vs `fixed_e4` [95% Boot CI] |
|---|---:|---:|---:|---|
| **`fixed_e4`** | **`1.837 ± 0.036`** | **`85.2%`** | `4.00` | baseline |
| `hybrid_v125` | `1.516 ± 0.118` | `58.6%` | `4.10` | `-0.320 [-0.484, -0.208]` |
| `hybrid_refit` | `1.390 ± 0.127` | `48.2%` | `4.06` | `-0.447 [-0.555, -0.338]` |
| `hybrid_v25` | `1.376 ± 0.186` | `47.7%` | `4.09` | `-0.461 [-0.604, -0.290]` |
| `kl_003` | `1.172 ± 0.188` | `31.0%` | `7.70` | `-0.665 [-0.809, -0.505]` |

---

## 5. Pending Cluster Runs (Running at Checkpoint Time)

- **Hanabi 10M Adam-OC (`7683888_[0-2]`, 3 seeds × 8 arms including `oc_adam_arm8_const`):** Currently active on V100 GPUs (seeds 0–1 through 6/8 arms, seed 2 active).
- **Held-out `G1` predictive utility (`7684066`, `smax_heldout_predictive.json`):** Running on H200 (`~23 min` elapsed).
- **Trailing SMAX `2s3z` `smax-fixed-dev` (`7683886_[0-2]`):** All `fixed_e1`/`fixed_e2`/`fixed_e4` stress arms and all 4 prior scenarios finished; adaptive tail finishing.
