# PR #5.1 Stage A Neural OC-MAPPO Pilot Report

- **Branch:** `research/pr4-passive-mappo`
- **Active OC-MAPPO Gate:** **CLOSED (`DO_NOT_IMPLEMENT_ACTIVE_OPTIMIZER_YET`)** — Stage A establishes passive neural instrumentation and baseline parity; Stage B GPU runs (`3` seeds, widths `64` and `256`, nominal vs stress) are required before any active optimizer decision.
- **Verification:** `uv run pytest -q` passed **`76/76`** tests (`0` failed, `0` skipped), including `tests/test_pr51_neural_oc.py`:
  - `test_configurable_neural_architectures_and_param_counts` (`mlp` vs `gru`, widths `32/64/128/256`, shared vs independent actors).
  - `test_baseline_trajectory_equivalence_preserved` (`run_mappo_instrumented` vs `run_upstream_scan_baseline`, `atol=1e-6`).
  - `test_matrix_free_gradient_covariance_matches_exact_dense` (exact match to dense `D x D` covariance for total trace, Adam-preconditioned trace, directional variance, and cross-agent covariance).
  - `test_neural_oc_runner_smoke_and_epoch_zero_invariants` (epoch-0 optimism strictly `0.0`, independent `Stream C1` / `Stream C2`, LOGO refits).

---

## 1. Stage A Pilot Summary (`configs/mappo/pr51_stage_a_pilot.json`)

Executed locally via `uv run python -m ia_mappo.mappo.neural_oc_runner --config configs/mappo/pr51_stage_a_pilot.json --output-dir results/pr51_stage_a_pilot` (`72` checkpoints logged including epoch `0`):

| Run ID | Arch | Width | Shared | Actor Params | Envs | Epochs | LR | Final Optimism (GAE) | Final Optimism (MC) | Grad Noise Trace | Cross-Agent Cov Ratio | Grad-Cov Wall (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stage_a_spread_gru64_shared` | `gru` | 64 | 1 | 30,533 | 16 | 4 | 0.002 | +0.01336 | +0.01269 | 1.4960e-01 | -0.063 | 2399.8 |
| `stage_a_spread_mlp64_shared` | `mlp` | 64 | 1 | 5,701 | 16 | 4 | 0.002 | +0.00951 | +0.00915 | 1.0954e-01 | -0.066 | 647.4 |
| `stage_a_spread_gru64_ind` | `gru` | 64 | 0 | 91,599 | 16 | 4 | 0.002 | +0.00533 | +0.00603 | 7.7232e-02 | +0.000 | 4800.4 |
| `stage_a_ref_gru64_stress` | `gru` | 64 | 1 | 33,650 | 16 | 8 | 0.006 | +0.20361 | +0.20373 | 8.4970e-01 | +0.015 | 1643.2 |

## 2. Optimism Estimator Calibration (Epochs > 0)

| Estimator | vs Emp GAE (Bias / RMSE / r) | vs Emp MC (Bias / RMSE / r) | vs LOGO Ref (Bias / RMSE / r) |
|---|---|---|---|
| `opt_sgd_heuristic` | -0.05680 / 0.10374 / +0.927 | -0.05716 / 0.10379 / +0.925 | -0.07203 / 0.10456 / +0.996 |
| `opt_adam_precond` | +0.04009 / 0.12076 / +0.972 | +0.04009 / 0.12111 / +0.972 | — |
| `opt_adam_influence` | -0.04989 / 0.09202 / +0.961 | -0.05024 / 0.09208 / +0.960 | -0.06652 / 0.09769 / +0.941 |

## 3. Preliminary Candidate-Selection Headroom (`Stream C1` Oracle -> `Stream C2` Eval)

- **Nominal 4-epoch MPE Spread (`n=3` diag updates per run):** `oc_adam_precond` over-penalized (`+0.04009` overall bias), degrading mean `ΔJ (C2)` relative to `final_epoch` (`-0.12283` on `gru64_shared`, `-0.19181` on `mlp64_shared`, `-0.28575` on `gru64_ind`), whereas `heldout_gae_g1` recovered `+75.6%` (`+0.08576`) on `gru64_shared`. `opt_sgd_heuristic` and `opt_adam_influence` under-penalized and matched `final_epoch`.
- **Stress 8-epoch MPE Reference (`stage_a_ref_gru64_stress`, `LR=0.006`, `n=3`):** `final_epoch` had negative mean `ΔJ (C2) = -0.59692` (`100%` suboptimal); `heldout_gae_g1` (`+0.59692` gain), `heldout_mc_g1` (`+0.47106` gain), and `oc_adam_precond` (`+0.52812` gain) all avoided the harmful late-epoch updates.

## 4. Next Step: Stage B on PACE ICE GPU

Run `configs/mappo/pr51_stage_b_mpe.json` via `scripts/pace_ice/pr51_neural_oc_gpu.sbatch` (`3` seeds, widths `64` and `256`, `eval_envs = 128`, nominal `4`-epoch vs stress `8`-epoch) to test architecture scaling and calibrate Adam optimism estimation before deciding on Stage C or active OC-MAPPO.
