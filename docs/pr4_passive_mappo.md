# PR #4: Passive JaxMARL MAPPO Instrumentation & MPE Evaluation (Negative Result)

- **Branch:** `research/pr4-passive-mappo` (base target: `research/pr3-adaptive-shrinkage` at `34295e8`, passive sweep source commit: `64cdd07`)
- **Research Gate:** **`NO_INCREMENTAL_SIGNAL_OVER_M1_DO_NOT_BUILD_OPTIMIZER`**
- **Scope:** Standard recurrent JaxMARL MAPPO (`ScannedRNN`, `ActorRNN`, `CriticRNN`, centralized GAE, PPO clipping, entropy bonus, Adam schedule, actor-minibatch permutation) was preserved with zero optimization edits. Diagnostics and paired common-random-number (CRN) evaluations run read-only from snapshotted trajectories.

## 1. Key Findings Summary

Across `30` independent `(run_id, seed)` MPE training runs (`1,400` checkpoint evaluations; `6` conditions × `5` seeds; `eval_envs=64`), synthetic estimation gains from Phase 0 / 0.5 did **not** transfer to held-out prediction of actual policy improvement:

- **Instrumentation parity passed:** Unshuffled behavior `log_prob` replay error was bounded at `9.537e-07` max (`37.78 ms` mean diagnostic overhead per checkpoint), and Stage A exact cooperative matrix parity (`144` checkpoints in `results/pr4_pilot`) achieved `r(oracle, passive G2) = 0.9898` (`MAE = 0.01938`).
- **Incremental prediction over `KL + G1` (`M1`) failed on MPE (`eval_diff_step_return`, `raw` advantages):**
  - `all_marl` (`30` groups / `1,400` ckpts): `m0_kl` `RMSE = 0.01002`, `m1_kl_g1` `0.01002`, `m2_kl_g1_i2` `0.01000` (`d_RMSE vs M1 = -0.00002`, `95% CI [-0.00007, +0.00002]`), `m3_kl_cov_pp` `0.01040` (`d_RMSE = +0.00038`, `[+0.00000, +0.00098]`).
  - `env:MPE_simple_reference_v3` (`5` groups / `200` ckpts): `G1` materially improved prediction over `M0` (`0.00567` vs `0.00600`, `R²_OOS = 0.1193` vs `0.0130`, raw `r(g1, dy_s) = +0.404`), yet adding `I2` (`0.00575`) or `cov_pp` (`0.00569`) yielded no incremental improvement.
  - `env:MPE_simple_spread_v3` (`25` groups / `1,200` ckpts): none of `M0`–`M3` achieved positive `R²_OOS` (`-0.0123` to `-0.0163`).
- **Secondary discounted episode-return check (`eval_diff_disc_ep_return`):** Re-running predictive CV on `eval_diff_disc_ep_return` reproduced `NO_INCREMENTAL_SIGNAL_OVER_M1_DO_NOT_BUILD_OPTIMIZER` (`all_marl` `M2 d_RMSE = -0.00215`, `95% CI [-0.00454, +0.00006]`). Note that this check initially left `target_se_col` at its default (`eval_diff_step_se`), which only affects SE-thresholded harmful/beneficial counts and is corrected in PR #4.1.
- **KL regimes & variance:** Nominal MPE runs remained within `team_kl_mean <= 0.075` with small pairwise interaction terms (`|I2| <= 0.038` for `N=3`, up to `-0.232` for `N=6`). Aggressive stress updates (`LR=0.006`, `UPDATE_EPOCHS=8`, `CLIP_EPS=0.3`, max `KL = 1.4484`) produced large `I2` (`[-1.055, +1.074]`) that degraded unshrunk raw correlation (`r = +0.084` for `G2` vs `+0.138` for `G1`, partially stabilized to `+0.093` by `cov_pp`).
- **Trajectory autocorrelation & interval scale mismatch:** Trajectory-grouped (`env_grouped`) SEs were `~1.4x`–`1.7x` larger than `transition_naive` SEs (`g1`: `0.08325` vs `0.04819`; `g2`: `0.09406` vs `0.06525`; `cov_pp`: `0.07853` vs `0.05038`), while uncalibrated raw intervals contained realized step-return diffs only `4.1%`–`5.4%` of the time due to scale/estimand mismatch.

## 2. Methodological Caveats Deferred to PR #4.1

Per research review, no adaptive optimizer (`PR #5`) is justified. Before running broader MARL environments (such as `SMAX`), PR #4.1 addresses six methodological gaps identified in this PR:

1. Automatic `target_col -> target_se_col` coupling and strict separation of surrogate sampling SE vs evaluation SE vs OOS calibrated prediction intervals.
2. Controlled predictive model comparisons (`M0` intercept-only, `M1`, `M2a` `KL+G2`, `M2b` `KL+G1+I2`, `M3a` `KL+Cov-PP`, `M3b` with variance covariates, `M4` `KL+G1` with variance covariates) with standardized ridge features plus training-progress baselines.
3. Conservative leave-one-seed-out CV sensitivity alongside `(run_id, seed)` grouping and refit uncertainty reporting.
4. Recurrent state conditioning audit comparing `stored_carry`, `zero_carry`, and burn-in / post-reset full-episode reevaluation.
5. Consistent complete-episode and fixed-horizon CRN evaluation semantics for variable-length episodes.
6. Isolation of transfer-failure causes via exact multi-step DP cooperative MDPs, matched-KL policy interpolation, rollout-continuation advantage references, and repeated-evaluation label reliability checks.

## 3. Archived Artifacts & Reproduction Commands

Compact summaries, configurations, training curves (`mpe_training_curves_summary.csv`), per-condition tables (`mpe_condition_summary.csv`), analysis outputs (`mpe_predictive.csv`, `mpe_raw_scores.csv`, `mpe_uncertainty.csv`, `mpe_report.md`), Stage A/B pilot metadata, and SHA256 checksums of all raw local CSVs are preserved under [docs/archives/pr4_mpe](file:///Users/aaryasingh/Documents/drl-mappo/docs/archives/pr4_mpe/manifest_sha256.json).

```bash
# 1. Verify unit and parity test suite (42/42 passing on commit 64cdd07)
uv run pytest -v

# 2. Reproduce Stage A + B pilot (exact matrix parity + MPE pilot)
uv run python -m ia_mappo.mappo --config configs/mappo/pilot_stage_ab.json
uv run python -m ia_mappo.analysis.mappo_analysis \
  --input results/pr4_pilot --output results/pr4_pilot/analysis --bootstrap 1000 --seed 0

# 3. Reproduce targeted MPE sweep (30 runs, 1,400 checkpoints)
uv run python -m ia_mappo.mappo --config configs/mappo/mpe_targeted_sweep.json
uv run python -m ia_mappo.analysis.mappo_analysis \
  --input results/pr4_mpe_sweep --output results/pr4_mpe_sweep/analysis --bootstrap 1000 --seed 0
```
