# Phase 0 & Phase 0.5 Statistical Analysis & Figure Reproduction

This document describes the modular statistical analysis package under `src/ia_mappo/analysis/` and the Phase 0.5 sweep in `src/ia_mappo/phase05.py`.

## Package Structure

```text
src/ia_mappo/analysis/
├── __init__.py     # Public API and run_analysis() orchestrator
├── __main__.py     # CLI entrypoint (`python -m ia_mappo.analysis`)
├── data.py         # TrialTable, CandidateTable, and CSV I/O
├── validation.py   # Fail-fast structural, metadata, summary, and analytical checks
├── bootstrap.py    # Cell-stratified candidate-cluster bootstrap weights and CIs
├── statistics.py   # Error decomposition, paired tests, BH-FDR correction, support flags
├── heldout.py      # Candidate-grouped K-fold CV: M1 (G1 + KL) vs. M2 (G1 + KL + pair)
├── shrinkage.py    # Fixed & adaptive shrinkage estimators evaluated on disjoint candidates
├── figures.py      # Publication-quality PDF + PNG figure generation
└── report.py       # Data-driven Markdown report generator
```

## Reproducing All Tables, Report, and Figures

From the repository root:

```bash
uv sync
uv run pytest -v
uv run python -m ia_mappo.sweep --output results/phase0
uv run python -m ia_mappo.phase05 --output results/phase05
uv run python -m ia_mappo.analysis \
  --input results/phase0 \
  --phase05 results/phase05 \
  --output results/phase0/analysis \
  --bootstrap 2000 \
  --folds 5 \
  --seed 0 \
  --tol 1e-10
```

Running `ia_mappo.analysis` never modifies `results/phase0/` or `results/phase05/` inputs. All analysis outputs are written under `results/phase0/analysis/`:

| Output file | Contents |
|---|---|
| `validation.json` | Analytical invariant checks, `summary.csv` exact cross-check (`1,440` rows), Phase 0.5 checks |
| `stratified_metrics.csv` | RMSE, exact oracle approx. RMSE, finite-sample RMSE, MAE, bias, FAR, FRR, unique harmful/beneficial candidate counts, low-support flags, and 95% cluster bootstrap CIs |
| `paired_comparisons.csv` | Paired differences (`d_mae`, `d_mse`, `d_rmse`, `d_far`, `d_frr`), candidate-cluster p-values, McNemar counts, pairwise SNR, exploratory within-cell partial `r` and raw `within_cell_skill` |
| `cell_comparisons.csv` | All `288` experimental cells with exploratory pointwise CIs, candidate-cluster paired t-test p-values, and Benjamini–Hochberg FDR `q_value_mae` / `q_value_mse` |
| `heldout_metrics.csv` & `heldout_paired.csv` | Candidate-grouped 5-fold CV comparing `M0 (KL)`, `M1 (G1 + KL)`, and `M2 (G1 + KL + pair)` on held-out RMSE, $R^2_{\mathrm{OOS}}$, linear calibration slope/intercept, FAR/FRR, AUROC, AUPRC, Brier score, log-loss, and ECE |
| `phase05_shrinkage.csv` & `phase05_overshoot.csv` | Held-out comparison of fixed (`0, 0.25, 0.50, 0.75, 1.0`), adaptive (`adaptive_eb`, `adaptive_learned`), and oracle-fitted shrinkage across sample sizes `128..16384`, team sizes `2..64`, and the expanded gradient-overshoot replication |
| `report.md` | Data-driven Markdown research report generated dynamically from the computed tables |

## Reproducing Every Figure

Figures are emitted as both vector `.pdf` and 300-DPI `.png` under `results/phase0/analysis/figures/`:

1. **`fig1_error_decomposition.{pdf,png}`** — Total RMSE vs. exact oracle approximation RMSE across game regimes and KL budgets.
2. **`fig2_team_size_coupling_crossover.{pdf,png}`** — Paired `RMSE(G2) - RMSE(G1)` with 95% cluster bootstrap CIs and exploratory cell counts across `agents x coupling`.
3. **`fig3_decision_error_rates.{pdf,png}`** — FAR and FRR across team size and candidate direction, annotated with distinct candidate support counts and `[LOW SUPPORT]` flags when `harmful_candidates < 20`.
4. **`fig4_matched_kl_utility.{pdf,png}`** — Panel A: exploratory within-cell partial correlation vs. pairwise SNR; Panel B: candidate-grouped held-out `RMSE(M2) - RMSE(M1)` across regimes and team sizes.
5. **`fig5_topology_and_threeway_control.{pdf,png}`** — Topology (`chain` vs. `dense`) and three-way negative control (`N=2` empty triples vs. `N>=4` active three-way residuals).
6. **`fig6_phase05_sample_and_team_scaling.{pdf,png}`** — Phase 0.5 held-out RMSE across Monte Carlo batch sizes (`128, 512, 1024, 4096, 16384`) and team sizes (`2, 4, 8, 16, 32, 64`).
7. **`fig7_phase05_shrinkage_and_overshoot.{pdf,png}`** — Phase 0.5 held-out shrinkage tradeoff across game regimes and expanded gradient-aligned overshoot replication FAR.
