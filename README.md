# DRL MAPPO — interaction-aware policy optimization

Research question: when do independent simultaneous PPO updates cease to approximate joint policy improvement, and can inexpensive interaction diagnostics detect those cases beyond team KL?

## Phase 0: exact games (implemented)

CPU-only, binary-action, cooperative one-step games with additive, pairwise and optional three-way reward terms. We compare an additive importance-ratio surrogate (G1), its second-order correction (G2), and the full joint importance-ratio estimator against an exact expected-return oracle. Candidate policies are generated at matched old-to-new team KL. Both random and old-policy gradient-aligned proposals are included; these are not trained PPO policies.

```bash
uv sync
uv run pytest -q
uv run python -m ia_mappo.sweep --output results/smoke --agents 2 4 --topologies chain --couplings 0 1 --kl 0.02 0.1 --trials 4 --samples 512 --repeats 3
uv run python -m ia_mappo.sweep --output results/phase0
uv run python -m ia_mappo.phase05 --output results/phase05
uv run python -m ia_mappo.analysis --input results/phase0 --phase05 results/phase05 --output results/phase0/analysis
```

Outputs: config.json (including seed), trials.csv (one row per candidate and independent MC batch), summary.csv (grouped RMSE, bias, sign errors, false-accept rates and sampling uncertainty). The Phase 0.5 sweep adds sample-size sweeps (`128..16384`), large teams (`N=32,64`), and an expanded gradient-overshoot replication with separate `train`/`eval` candidate splits. The analysis command writes fail-fast validation checks, stratified bootstrap tables, BH-FDR cell tests, candidate-grouped held-out CV metrics, shrinkage comparisons, PDF/PNG figures, and a data-driven `report.md` to `results/phase0/analysis/` without modifying the sweep outputs (see [Phase 0 & 0.5 analysis guide](docs/phase0_analysis.md)). Results are generated locally, not committed. Use the same seed/config for reproducibility. All rewards and advantages are unnormalized; the exact old expected reward is the baseline. A positive exact gain is an improvement; zero is treated as non-harmful, with a configurable numerical tolerance.

## PR #3: Adaptive Shrinkage, Additive Covariance Control Variates, & Scaling

Config-driven staged experimental suites (`configs/phase05/`), polynomial-time centered-spin reward normalization (`Var_old(A) = 1`), analytical additive covariance oracle, fold-size-aware cross-fitting, functional ANOVA remainder diagnostics, and train/val/test held-out evaluation (see [PR #3 protocol](docs/phase05_protocol.md)):

```bash
# Stage B: CPU pilot + benchmarks
uv run python -m ia_mappo.phase05 --config configs/phase05/pilot.json

# Stage C & D: Targeted analytical, sample-scaling, higher-order, & N<=64 suites
uv run python -m ia_mappo.phase05 --config configs/phase05/additive_covariance.json
uv run python -m ia_mappo.phase05 --config configs/phase05/sample_scaling.json
uv run python -m ia_mappo.phase05 --config configs/phase05/higher_order.json
uv run python -m ia_mappo.phase05 --config configs/phase05/team_scaling.json

# Unified PR #3 analysis, 6 PDF+PNG figures, & 14-section dynamic report
uv run python -m ia_mappo.analysis \
  --input results/phase0 \
  --pr3-suites pilot=results/pr3_pilot additive_covariance=results/pr3_additive_cov sample_scaling=results/pr3_sample_scaling higher_order=results/pr3_higher_order team_scaling=results/pr3_team_scaling \
  --output results/pr3_analysis \
  --bootstrap 2000 --seed 0
```

## PR #4.2: cross-time second-order term T2 (Experiment E)

In a multi-step MDP the return change expands as `ΔJ = G1 + I2 + T2 + O(δ³)`, where `T2 = E_old[Σ_t γ^t A_t U_t Σ_{k<t} U_k]` (`U_t = Σ_i u_{i,t}`) is the pair term across timesteps that I2 omits. `ia_mappo.multistep_temporal` checks this exactly and tests whether T2 is estimable from finite old-policy rollouts, including shrunk and lookback-decayed variants. Candidates are independent of the batch, so same-batch optimisation bias is out of scope.

```bash
# Exact comparison against ΔJ, replicated over seeds (seconds)
uv run python -m ia_mappo.multistep_temporal exact --output results/pr42_temporal_exact

# Finite-sample sweep: one seed per call (job array on PACE ICE: scripts/pace_ice/temporal_t2.sbatch)
uv run python -m ia_mappo.multistep_temporal run --output results/pr42_temporal --seed 0
uv run python -m ia_mappo.multistep_temporal aggregate --input results/pr42_temporal
```

## PR #4.3: validation-cost control for held-out G1 selection

Compare standard PPO, a validation-cost placebo that always keeps the final epoch, and held-out G1 epoch selection on SMAX `2s3z`. Five paired seeds receive exactly `512,000` simulator interactions per arm; all arms use the same final paired evaluation budget.

```bash
RUN_DIR=$HOME/scratch/drl-mappo-runs/pr43_smax_validation_cost_$(date +%Y%m%d_%H%M%S)
mkdir -p "$RUN_DIR/logs"
sbatch --output="$RUN_DIR/logs/%j.out" --export=ALL,RUN_DIR="$RUN_DIR" \
  scripts/pace_ice/pr43_smax_validation_cost.sbatch

# Or run directly on a machine with JAX/JaxMARL available:
uv run --extra mappo python -m ia_mappo.mappo \
  --config configs/mappo/pr43_smax_validation_cost.json
uv run python -m ia_mappo.mappo.pr43_analysis \
  --input results/pr43_smax_validation_cost \
  --output results/pr43_smax_validation_cost/analysis
```

See [PR #4.3 experiment protocol](docs/pr43_smax_validation_cost.md) for the arm definitions, outcomes, and interpretation.

## Research gates

1. Exact algebra: additive games have no higher-order correction; pairwise games have zero expected order >=3 residual. Three-way games are a deliberate negative control.
2. Statistical utility: at matched KL and rollout budgets, G2 must reduce error or harmful-update prediction failures relative to G1, not merely outperform it with oracle expectations.
3. Real training: instrument recurrent MAPPO without changing the actor, critic or update; preserve joint transition alignment and evaluate candidate checkpoints on paired independent rollouts.
4. Intervention: compare identical candidate updates and retry budgets with first-order/ KL-only acceptance versus interaction-aware acceptance.

See [research protocol](docs/research.md). No MAPPO performance claims are made by Phase 0.
