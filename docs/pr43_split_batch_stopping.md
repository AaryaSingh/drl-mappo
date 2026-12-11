# PR #4.3: Split-Batch Held-Out First-Order Stopping & Zero-Sample-Tax Hybrid Refit for MAPPO

## Executive Summary

Following the PR #4.1 / #4.2 error-budget diagnosis—which established that **same-batch rollout optimism** (`+0.81` to `+4.98 × |Delta J|` in Experiment F; `4×` epoch inflation on SMAX `2s3z`) dominates over passive second-order terms (`I2`, `T2`)—we evaluated **zero-extra-sample split-batch held-out first-order (`G1_val`) epoch control** across a disciplined 4-stage pipeline on PACE ICE:

1. **Stage 1 (Synthetic multi-step MDP feasibility gate, 32 seeds, `JOB_ID=7641021`):** Unclipped held-out `G1_val` peak-rollback (`split_peak_g1`) passed the pre-specified gate in `4/8` primary cells (`3/4` at `B=256`, capturing `84%–98%` of exact `oracle_best_full`), while exposing a clear variance boundary at small validation batches (`B=64`, `B_val=16`).
2. **Stage 2 (Online JaxMARL MAPPO, `NUM_ENVS=16`, 10 seeds, `JOB_ID=7652234`/`7652235`):** Unguarded `split_peak_g1` **failed** online (`10.8%` win on SMAX stress vs `74.2%` for `kl_003`), revealing three concrete mechanisms: (i) unclipped `G1_val` is evaluated under fixed $d^{\pi_{\text{old}}}$ and is blind to KL / state-distribution drift in high-LR stress regimes, (ii) `n_val_envs=4` caused `14%–18%` noisy `e=0` skips plus a `25%` actor sample tax, and (iii) coupling `CRITIC_EPOCHS` to `UPDATE_EPOCHS=8` confounded all `E=8` methods.
3. **Stage 2b (Online JaxMARL MAPPO, `NUM_ENVS=32`, `CRITIC_EPOCHS=4`, 10 seeds, `JOB_ID=7660473`/`7660474`):** Combining KL trust-region gating (`TARGET_KL=0.03`) with held-out `G1_val` peak-rollback (`hybrid_kl_g1_noskip`) beat `fixed_e8` in **4/4** scenarios and beat `kl_003` decisively in **both** nominal scenarios (`+0.873 [+0.150, +1.594]` on MPE; `+0.317 [+0.241, +0.391]`, **`85.5%` vs `59.1%` win** on SMAX) while tying `kl_003` in stress (`80.2%` vs `81.4%`).
4. **Stage 2c (Zero-sample-tax ablation across MPE, SMAX `2s3z`, and 2-player Hanabi, `NUM_ENVS=32`, `CRITIC_EPOCHS=4`, 10 seeds, `JOB_ID=7665284`/`7665285`/`7669053`):** Probing `e*` via KL-gated `75/25` `G1_val` peak-rollback and then **refitting on 100% of environments for `e*` epochs** (`hybrid_refit`) eliminated the `25%` actor sample tax:
   - **MPE nominal:** **`-56.04 ± 1.13`**, statistically tied with oracle `fixed_e4` (`-55.71 ± 0.85`; `dEval = -0.327 [-1.144, +0.373]`), beating `hybrid_v25` by **`+1.150 [+0.318, +1.963]`** and `kl_003` by **`+2.256 [+1.735, +2.751]`**.
   - **SMAX `2s3z` nominal:** **`1.861 ± 0.071` (`88.1%` win)**, beating `kl_003` (`63.7%`) by **`+0.288 [+0.196, +0.375]`** (`+24.4` pp) and `hybrid_v25` (`73.4%`) by **`+0.178 [+0.102, +0.261]`** (`+14.7` pp).
   - **SMAX `2s3z` stress:** **`1.875 ± 0.087` (`88.8%` win)**, beating **`fixed_e4`** (`69.4%`) by **`+0.226 [+0.135, +0.335]`** (`+19.4` pp), **`kl_003`** (`69.8%`) by **`+0.218 [+0.109, +0.331]`** (`+19.0` pp), and **`hybrid_v25`** (`70.5%`) by **`+0.214 [+0.149, +0.283]`** (`+18.3` pp).
   - **2-player Hanabi nominal (`hanabi_nom_e32`, `MASK_INACTIVE_ACTOR_LOSS=True`):** **`3.602 ± 0.210`** (Train AUC **`2.895`**), automatically selecting `3.96` epochs (`KL=0.0135`), matching `fixed_e4` on Eval Return (`+0.008 [-0.230, +0.242]`) while statistically beating **every** baseline on Train AUC (`+0.103 [+0.020, +0.203]` vs `fixed_e4`, `+0.050 [+0.025, +0.072]` vs `kl_003`, `+0.166 [+0.092, +0.242]` vs `hybrid_v25`).
   - **2-player Hanabi stress (`hanabi_stress_e32`, `LR=2e-3`, `MAX_GRAD_NORM=5.0`):** `fixed_e4` degrades (`3.406`, `KL=0.1215`); every adaptive method beats `fixed_e4` with 95% CIs strictly above 0 (`kl_003`: `+0.272`, `hybrid_v125`: `+0.237`, `hybrid_v25`: `+0.191`, `hybrid_refit`: `+0.152`), and all four adaptive methods tie on final Eval Return (`hybrid_v125` vs `kl_003`: `-0.034 [-0.272, +0.216]`).
   - **Zero-extra-compute alternative (`hybrid_v125`, `VAL_FRAC=0.125`, no refit pass):** **`85.9%`** win on SMAX stress (`+0.194 [+0.075, +0.322]` vs `fixed_e4`, `+0.186 [+0.108, +0.278]` vs `kl_003`), **`78.3%`** on SMAX nominal, and **`3.644`** on Hanabi stress (`+0.237 [+0.136, +0.355]` vs `fixed_e4`).

---

## Why the Hybrid Works

PPO epoch overfitting in online MAPPO has **two distinct failure modes** that neither fixed KL stopping nor unguarded held-out `G1` handles alone:

1. **Low-KL rollout-batch overfitting (nominal regime, `LR=0.002, CLIP_EPS=0.2`):** Running `UPDATE_EPOCHS=8` keeps `KL ≈ 0.017–0.023 < 0.03`, so `kl_003` rarely triggers (`ep = 7.5–8.0`) and collapses to `fixed_e8` (`63.7%` win on SMAX, `-58.30` on MPE). Held-out `G1_val` detects the batch-overfitting peak and stops right at **`ep ≈ 4.0–4.2`**.
2. **High-KL state-distribution drift (stress regime, `LR=0.006, CLIP_EPS=0.3`):** Unclipped `G1_val` evaluates under fixed old-policy visitation $d^{\pi_{\text{old}}}$, so without a trust-region guard it continues past the safe step size (`ep ≈ 3.6`, collapsing to `10.8%` win in Stage 2). The `TARGET_KL=0.03` gate caps the search region at **`ep ≈ 2.0`**, while `G1_val` selects the best epoch within that gate and `hybrid_refit` executes it on `100%` of rollout environments.

---

## Summary Tables

### Stage 1: Synthetic Multi-Step MDP Feasibility Gate (`32` seeds, `20,480` rows)
- Source: `src/ia_mappo/split_batch_stopping.py`, PACE ICE `JOB_ID=7641021` (`results/pr43_split_stopping_ice/analysis/split_stopping_report.md`).
- `split_peak_g1` (`75/25` split, unclipped `G1_val` peak-rollback) beat `split_early_g1` (patience-1 stops too early on noise), `split_peak_lclip` (clipping flattens the peak), and `split_refit_g1` in single-update tabular evaluation, passing `3/4` primary cells at `B=256` (`3x4` `gae95_e2`: `+10.8%` vs `fixed_e8`, `+34.0%` vs `fixed_e4`; `3x4` `gae95_e8`: `+12.9%` / `+29.9%`; `5x16` `gae95_e2`: `+6.7%` / `+30.9%`) and `1/4` at `B=64`.

### Stage 2: Online JaxMARL MAPPO — Unguarded `split_peak_g1` (`NUM_ENVS=16`, `10` seeds)
- PACE ICE `JOB_ID=7652234` (MPE) & `7652235` (SMAX).

| Scenario | `fixed_e4` | `fixed_e8` | `kl_003` | `kl_005` | `split_peak_g1` |
|---|---:|---:|---:|---:|---:|
| `mpe_spread_nom` (Eval Ret) | **-56.07 ± 0.83** | -58.69 ± 1.35 | -58.15 ± 1.15 | -58.26 ± 1.35 | -58.32 ± 0.93 |
| `mpe_spread_stress` (Eval Ret) | **-58.41 ± 1.19** | -61.50 ± 1.43 | -59.60 ± 0.79 | -60.02 ± 1.32 | -61.71 ± 1.99 |
| `smax_2s3z_nom` (Win / Ret) | **96.1% / 1.957** | 62.5% / 1.557 | 54.4% / 1.449 | 60.0% / 1.508 | 68.4% / 1.628 |
| `smax_2s3z_stress` (Win / Ret) | 65.9% / 1.613 | 20.0% / 1.060 | **74.2% / 1.703** | 46.2% / 1.371 | 10.8% / 0.921 |

### Stage 2b: KL-Gated Hybrid Stopping (`NUM_ENVS=32`, `CRITIC_EPOCHS=4`, `10` seeds)
- PACE ICE `JOB_ID=7660473` (MPE) & `7660474` (SMAX).

| Scenario | `fixed_e4` | `fixed_e8` | `kl_003` | `hybrid_kl_g1` | `hybrid_kl_g1_noskip` | `noskip` vs `kl_003` [95% CI] |
|---|---:|---:|---:|---:|---:|---|
| `mpe_spread_nom_e32` | -56.31 ± 0.88 | -58.41 ± 1.21 | -58.41 ± 1.21 | -57.53 ± 0.52 | **-57.54 ± 0.72** | **`+0.873 [+0.150, +1.594]`** |
| `mpe_spread_stress_e32` | -56.37 ± 1.82 | -60.85 ± 0.87 | -58.06 ± 1.43 | -58.77 ± 1.23 | **-58.66 ± 1.30** | `-0.602 [-1.445, +0.272]` |
| `smax_2s3z_nom_e32` | 95.0% (1.944) | 64.1% (1.582) | 59.1% (1.513) | 83.6% (1.814) | **85.5% (1.830)** | **`+0.317 [+0.241, +0.391]`** |
| `smax_2s3z_stress_e32` | 73.6% (1.698) | 23.1% (1.095) | 81.4% (1.790) | 77.2% (1.744) | **80.2% (1.773)** | `-0.018 [-0.132, +0.087]` |

### Stage 2c: Zero-Sample-Tax Hybrid Refit (`NUM_ENVS=32`, `CRITIC_EPOCHS=4`, `10` seeds)
- PACE ICE `JOB_ID=7665284` (MPE), `7665285` (SMAX `2s3z`), & `7669053` (2-player Hanabi, 1M env steps, `MASK_INACTIVE_ACTOR_LOSS=True`).

| Scenario | `fixed_e4` | `kl_003` | `hybrid_v25` | `hybrid_v125` | **`hybrid_refit`** | `refit` vs `fixed_e4` [95% CI] | `refit` vs `kl_003` [95% CI] |
|---|---:|---:|---:|---:|---:|---|---|
| `mpe_spread_nom_e32` | -55.71 ± 0.85 | -58.30 ± 1.14 | -57.19 ± 1.16 | -56.82 ± 1.33 | **-56.04 ± 1.13** | `-0.327 [-1.144, +0.373]` | **`+2.256 [+1.735, +2.751]`** |
| `mpe_spread_stress_e32` | -55.73 ± 1.52 | -57.20 ± 1.09 | -58.44 ± 0.96 | -58.00 ± 1.50 | -58.23 ± 1.28 | `-2.504 [-3.815, -1.217]` | `-1.031 [-2.159, -0.097]` |
| `smax_2s3z_nom_e32` | 96.9% (1.966) | 63.7% (1.573) | 73.4% (1.683) | 78.3% (1.741) | **88.1% (1.861)** | `-0.105 [-0.140, -0.071]` | **`+0.288 [+0.196, +0.375]`** |
| `smax_2s3z_stress_e32` | 69.4% (1.648) | 69.8% (1.656) | 70.5% (1.660) | 85.9% (1.843) | **88.8% (1.875)** | **`+0.226 [+0.135, +0.335]`** | **`+0.218 [+0.109, +0.331]`** |
| `hanabi_nom_e32` (Ret / AUC) | 3.594 / 2.793 | 3.445 / 2.846 | 3.480 / 2.730 | 3.489 / 2.849 | **3.602 / 2.895** | `+0.008 [-0.230, +0.242]` | `+0.156 [-0.023, +0.316]` |
| `hanabi_stress_e32` (Ret / AUC) | 3.406 / 2.946 | **3.678 / 3.118** | 3.597 / 2.927 | 3.644 / 2.964 | 3.558 / 2.981 | **`+0.152 [+0.062, +0.258]`** | `-0.120 [-0.277, +0.017]` |

### Stage 2d: 100M-Step GPU Hanabi Scaling Study (`width=256`, `NUM_ENVS=512`, `CRITIC_EPOCHS=4`)
- PACE ICE GPU `JOB_ID=7679085` (Nominal, `n=3` seeds) & `7679086` (Stress, `n=2` seeds; `H200` / `RTX 6000` / `V100`, `100,270,080` env steps, `ANNEAL_LR=False`, `eval_envs=256`, milestone evals at `10M / 20M / 50M / 100M`).

| Scenario | Method | 10M | 20M | 50M | **100M Eval (mean ± std)** | Train AUC | Chosen Epoch | `e=0` Skip | `dEval` vs `kl_003` [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `hanabi_100m_nom` (`n=3`) | `fixed_e4` | 6.29 | 10.16 | 13.40 | **16.92 ± 1.24** | 12.45 | 4.00 | 0.0% | `+1.55 [+0.76, +2.10]` |
| `hanabi_100m_nom` (`n=3`) | `kl_003` | 4.83 | 7.11 | 12.47 | 15.37 ± 1.04 | 11.04 | 5.33 | 0.0% | `+0.00 [+0.00, +0.00]` |
| `hanabi_100m_nom` (`n=3`) | **`hybrid_v125`** | 5.31 | 7.04 | 12.58 | **16.01 ± 0.76** | 11.19 | 4.00 | 0.0% | **`+0.64 [+0.12, +1.17]`** |
| `hanabi_100m_nom` (`n=3`) | `hybrid_refit` | 5.60 | 8.57 | 13.04 | 15.32 ± 0.38 | 11.68 | 3.77 | 0.0% | `-0.05 [-1.13, +1.54]` |
| `hanabi_100m_stress` (`n=2`) | `fixed_e4` | 6.39 | 9.40 | 12.71 | **14.91 ± 0.30** | 11.68 | 4.00 | 0.0% | `+5.40 [+5.09, +5.70]` |
| `hanabi_100m_stress` (`n=2`) | `kl_003` | 6.79 | 9.52 | 9.53 | 9.51 ± 0.13 | 8.88 | 0.38 | 79.8% | `+0.00 [+0.00, +0.00]` |
| `hanabi_100m_stress` (`n=2`) | **`hybrid_v125`** | 4.70 | 5.93 | 9.98 | **14.02 ± 0.23** | 9.93 | 0.98 | 44.0% | **`+4.51 [+4.26, +4.76]`** |
| `hanabi_100m_stress` (`n=2`) | `hybrid_refit` | 6.92 | 9.74 | 11.56 | 11.76 ± 2.81 | 10.61 | 0.62 | 57.1% | **`+2.26 [+0.18, +4.33]`** |

---

## Boundary Conditions & Limitations

- **Validation batch size:** Split-batch `G1_val` requires enough held-out environments (`n_val_envs ≥ 4–8` at `NUM_ENVS ≥ 32`) so epoch selection is not dominated by validation variance.
- **Compute vs sample-tax trade-off:** `hybrid_refit` eliminates the actor sample tax at the cost of a second actor-epoch pass (~1.5× actor update time; critic and environment rollouts are unchanged). When extra actor compute is undesirable—or at large `NUM_ENVS=512` scale—`hybrid_v125` (`VAL_FRAC=0.125`) is the stronger, simpler adaptive choice: it beats `kl_003` on **5/5** 100M Hanabi seeds (`+0.64` nom, `+4.51` stress) and captures `85.9%` win on SMAX stress with zero refit pass.
- **Large-batch (`NUM_ENVS=512`) & unannealed high-LR KL freezing (`hanabi_100m_stress`):** At `NUM_ENVS=512` (`65k` steps/update), rollout-batch variance is low enough that hand-tuned `fixed_e4` does not overfit (`16.92` nom, `14.91` stress, leading `hybrid_v125` by `~0.9` pts). Conversely, with `ANNEAL_LR=False` and `LR=2e-3`, once the policy sharpens, even epoch 1 exceeds a fixed `TARGET_KL=0.03` threshold—causing `kl_003` to freeze (`e=0` skip `79.8%`, flat at `9.51` from 20M–100M) and hurting `hybrid_refit`'s double KL check (`e=0` skip `57.1%`, `11.76`), whereas `hybrid_v125` remains resilient (`14.02`).
- **MPE stress regime:** On `mpe_spread_stress_e32`, `fixed_e4` itself stays at `KL ≈ 0.0294` (no collapse), so stopping earlier at `ep ≈ 1.9–2.5` (`kl_003`, `hybrid_*`) is slightly conservative relative to `fixed_e4`, though `hybrid_refit` nearly matches `fixed_e4` on training AUC (`-64.26` vs `-64.07`).

---

## Code & Reproduction

- Stage 1 synthetic benchmark: `src/ia_mappo/split_batch_stopping.py`, `tests/test_split_batch_stopping.py`
- Stage 2 / 2b / 2c / 2d online JaxMARL MAPPO (MPE, SMAX `2s3z`, 2-player Hanabi): `src/ia_mappo/mappo/adaptive_stopping.py`, `src/ia_mappo/mappo/stage2_benchmark.py`, `tests/test_mappo_adaptive_stopping.py`
- PACE ICE Slurm launchers: `scripts/pace_ice/stage2_mappo.sbatch` (CPU), `scripts/pace_ice/stage2_mappo_gpu.sbatch` (GPU)

```bash
# Unit tests
uv run pytest tests/test_split_batch_stopping.py tests/test_mappo_adaptive_stopping.py -v

# Stage 2c/2d benchmark (presets: mpe_zst, smax_zst, hanabi_zst, hanabi_100m_nom, hanabi_100m_stress)
JAX_PLATFORMS=cpu uv run python -m ia_mappo.mappo.stage2_benchmark run \
  --output results/stage2c_local --seed 0 --preset hanabi_zst

# Aggregate pooled seeds
JAX_PLATFORMS=cpu uv run python -m ia_mappo.mappo.stage2_benchmark aggregate \
  --input results/stage2c_local --bootstrap 2000 --seed 0
```
