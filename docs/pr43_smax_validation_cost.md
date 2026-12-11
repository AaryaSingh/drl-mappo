# PR #4.3: CPU Pilot for Validation-Cost Control of Held-Out G1

## Question

At equal total environment interactions, does choosing a PPO epoch by held-out first-order gain (`G1`) improve policy quality beyond the cost of reserving environments for validation?

## Arms

This is a fast CPU pilot, not a full-scale training study. All arms use `HeuristicEnemySMAX` `2s3z`, three paired training seeds, 64-wide actor/critic networks, and `25,600` optimization-plus-selector simulator interactions per seed. The standard arm uses 8 environments × 64 steps for 50 updates. The validation arms reserve 2 environments per update in addition to 8 training environments; each therefore runs 40 updates. Every arm uses exactly 25,600 training plus validation interactions per seed.

The passive held-out diagnostics and paired evaluation run at two checkpoints with the same 16-environment budget in every arm. Those diagnostic interactions are an additional, equal evaluation budget and are recorded separately from the 25,600 training/selector interactions. Three seeds and 16 evaluation environments provide a smoke-level comparison; the results are too small to support a strong performance claim.

## CPU pilot results

The complete nine-run pilot finished locally in about 7 minutes. Mean per-seed training wall time was `34.8s` for standard PPO, `50.0s` for the validation placebo, and `53.7s` for held-out G1. Each arm used exactly `25,600` training-plus-selector interactions per seed.

| Contrast | Mean paired difference in final complete discounted return | 95% percentile-bootstrap interval |
|---|---:|---:|
| Validation placebo − standard | `-0.0390` | `[-0.0953, +0.0044]` |
| Held-out G1 − validation placebo | `+0.0037` | `[-0.0682, +0.0634]` |
| Held-out G1 − standard | `-0.0354` | `[-0.0639, -0.0104]` |

All arms had zero wins in the 16-environment final evaluation. The pilot does not show a clear held-out G1 benefit over the validation placebo; its uncertainty is large, and the small model, short budget, and small evaluation set limit interpretation. Full seed-level results and analysis tables are generated under the gitignored `results/pr43_smax_validation_cost/` directory.

1. **Standard:** 16 training environments; retain the final PPO epoch.
2. **Validation placebo:** 16 training and 4 validation environments; compute the held-out rollout but always retain the final PPO epoch.
3. **Held-out G1:** same rollout allocation as the placebo; retain the epoch with the highest held-out `G1` score.

The placebo versus held-out G1 contrast isolates the selector at equal training and validation cost. Placebo versus standard measures the effect of reserving interactions for validation. The held-out selector has no KL cutoff in this study, so the comparison isolates G1-based epoch choice from an additional KL rule.

## Outcomes

- **Primary:** final paired complete-episode discounted return, evaluated on 256 common-random-number environments with complete episodes required.
- **Secondary:** win rate, training-return AUC over cumulative simulator interactions, selected epoch, rejected/rolled-back updates, and wall time.
- Pair treatment arms by training seed. Stream B and Stream C evaluation keys are also shared across arms at corresponding diagnostic ordinals.
- Report paired seed differences with percentile-bootstrap intervals. With three seeds, treat intervals as descriptive and the study as a pilot.

## Reproduction

Run locally on CPU:

```bash
uv sync --extra mappo
JAX_PLATFORM_NAME=cpu uv run python -m ia_mappo.mappo --config configs/mappo/pr43_smax_validation_cost.json
uv run python -m ia_mappo.mappo.pr43_analysis \
  --input results/pr43_smax_validation_cost \
  --output results/pr43_smax_validation_cost/analysis
```

The training runner writes seed-level histories, checkpoint diagnostics, and the effective config under `results/pr43_smax_validation_cost/`. The analysis command writes `seed_results.csv`, `arm_summary.csv`, `paired_differences.csv`, and `report.md`. Large result files remain local because `results/` is gitignored; commit the config, analysis code, and a concise report with the numerical findings.
