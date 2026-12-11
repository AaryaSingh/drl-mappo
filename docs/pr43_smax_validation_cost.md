# PR #4.3: Validation-Cost Control for Held-Out G1 Selection

## Question

At equal total environment interactions, does choosing a PPO epoch by held-out first-order gain (`G1`) improve policy quality beyond the cost of reserving environments for validation?

## Arms

All arms use `HeuristicEnemySMAX` `2s3z`, five paired training seeds, identical MAPPO hyperparameters, and `512,000` optimization-plus-selector simulator interactions per seed. The validation arms reserve four environments per update in addition to sixteen training environments. The budget yields exactly 250 standard updates or 200 validation-arm updates; each arm uses exactly 512,000 training plus validation interactions in total.

The passive held-out diagnostics and paired evaluation run at two checkpoints with the same 256-environment budget in every arm. Those diagnostic interactions are an additional, equal evaluation budget and are recorded separately from the 512,000 training/selector interactions.

1. **Standard:** 16 training environments; retain the final PPO epoch.
2. **Validation placebo:** 16 training and 4 validation environments; compute the held-out rollout but always retain the final PPO epoch.
3. **Held-out G1:** same rollout allocation as the placebo; retain the epoch with the highest held-out `G1` score.

The placebo versus held-out G1 contrast isolates the selector at equal training and validation cost. Placebo versus standard measures the effect of reserving interactions for validation. The held-out selector has no KL cutoff in this study, so the comparison isolates G1-based epoch choice from an additional KL rule.

## Outcomes

- **Primary:** final paired complete-episode discounted return, evaluated on 256 common-random-number environments with complete episodes required.
- **Secondary:** win rate, training-return AUC over cumulative simulator interactions, selected epoch, rejected/rolled-back updates, and wall time.
- Pair treatment arms by training seed. Stream B and Stream C evaluation keys are also shared across arms at corresponding diagnostic ordinals.
- Report paired seed differences with percentile-bootstrap intervals. With five seeds, treat intervals as descriptive and the study as a pilot.

## Reproduction

On PACE ICE (recommended for the full five-seed run), install the optional GPU dependencies once and submit the Slurm job:

```bash
uv sync --frozen --extra mappo --extra cuda
RUN_DIR=$HOME/scratch/drl-mappo-runs/pr43_smax_validation_cost_$(date +%Y%m%d_%H%M%S)
mkdir -p "$RUN_DIR/logs"
sbatch --output="$RUN_DIR/logs/%j.out" \
  --export=ALL,RUN_DIR="$RUN_DIR" \
  scripts/pace_ice/pr43_smax_validation_cost.sbatch
```

For a machine with the JAX/JaxMARL dependencies already installed, run directly:

```bash
uv sync --extra mappo
uv run python -m ia_mappo.mappo --config configs/mappo/pr43_smax_validation_cost.json
uv run python -m ia_mappo.mappo.pr43_analysis \
  --input results/pr43_smax_validation_cost \
  --output results/pr43_smax_validation_cost/analysis
```

The training runner writes seed-level histories, checkpoint diagnostics, and the effective config under the raw output directory. The analysis command writes `seed_results.csv`, `arm_summary.csv`, `paired_differences.csv`, and `report.md`. Large result files remain local because `results/` is gitignored; commit the config, analysis code, and a concise report with the numerical findings.
