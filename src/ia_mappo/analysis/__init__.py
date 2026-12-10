"""Reproducible statistical analysis package for IA-MAPPO Phase 0 and Phase 0.5."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .bootstrap import ci_bounds, make_bootstrap_weights, safe_div
from .data import (
    ESTIMATORS,
    KEYS,
    METHODS,
    ORACLE_FOR,
    CandidateTable,
    TrialTable,
    load_summary,
    load_trials,
    write_csv,
)
from .figures import generate_figures, generate_phase05_figures
from .heldout import evaluate_heldout_models, make_candidate_folds
from .pr3_figures import generate_pr3_figures
from .pr3_report import render_pr3_report
from .pr3_stats import CANONICAL_PR3_SUITES, analyze_additive_cov_suite, run_pr3_analysis, validate_pr3_table
from .report import render_report

def __getattr__(name: str) -> Any:
    if name in ("TARGET_TO_SE_COL", "analyze_passive_mappo", "render_mappo_report", "resolve_target_se_col"):
        from . import mappo_analysis

        return getattr(mappo_analysis, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
from .shrinkage import (
    SHRINKAGE_ESTIMATORS,
    evaluate_shrinkage_split,
    fit_eb_shrinkage,
    fit_learned_gate,
    predict_eb_shrinkage,
    predict_learned_gate,
)
from .statistics import (
    analyze_stratum,
    benjamini_hochberg,
    build_candidate_table,
    build_strata_specs,
    compute_matched_kl_utility,
    evaluate_cells,
    paired_cluster_ttest_pvalue,
    regularized_betainc,
)
from .validation import (
    compute_analytical_checks,
    validate_all,
    validate_policy_probs,
    validate_trials,
    verify_summary_consistency,
)

__all__ = [
    "CANONICAL_PR3_SUITES",
    "ESTIMATORS",
    "KEYS",
    "METHODS",
    "ORACLE_FOR",
    "SHRINKAGE_ESTIMATORS",
    "TARGET_TO_SE_COL",
    "CandidateTable",
    "TrialTable",
    "analyze_passive_mappo",
    "analyze_stratum",
    "benjamini_hochberg",
    "build_candidate_table",
    "build_strata_specs",
    "ci_bounds",
    "compute_analytical_checks",
    "compute_matched_kl_utility",
    "evaluate_cells",
    "evaluate_heldout_models",
    "evaluate_shrinkage_split",
    "fit_eb_shrinkage",
    "fit_learned_gate",
    "generate_figures",
    "generate_phase05_figures",
    "generate_pr3_figures",
    "load_summary",
    "load_trials",
    "make_bootstrap_weights",
    "make_candidate_folds",
    "paired_cluster_ttest_pvalue",
    "predict_eb_shrinkage",
    "predict_learned_gate",
    "regularized_betainc",
    "render_mappo_report",
    "render_pr3_report",
    "render_report",
    "resolve_target_se_col",
    "run_analysis",
    "run_pr3_all",
    "run_pr3_analysis",
    "analyze_additive_cov_suite",
    "validate_pr3_table",
    "safe_div",
    "validate_all",
    "validate_policy_probs",
    "validate_trials",
    "verify_summary_consistency",
    "write_csv",
]


def run_analysis(
    input_dir: Path,
    output_dir: Path,
    n_boot: int = 2000,
    n_folds: int = 5,
    seed: int = 0,
    tol: float = 1e-10,
    phase05_dir: Path | None = None,
) -> dict[str, Any]:
    """Run full fail-fast Phase 0 (and optional Phase 0.5) analysis without modifying inputs."""
    trials = load_trials(input_dir / "trials.csv")
    summary_path = input_dir / "summary.csv"
    config_path = input_dir / "config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else None
    summary_rows = load_summary(summary_path) if summary_path.exists() else None

    # Fail-fast validation before computing statistics or rendering plots
    checks, summary_check = validate_all(trials, summary_rows=summary_rows, check_invariants=True, tol=tol)
    cand = build_candidate_table(trials, tol=tol)
    boot_weights = make_bootstrap_weights(cand.cell_ids, n_boot=n_boot, seed=seed, stratify_by_cell=True)
    strata_specs = build_strata_specs(cand, trials)

    stratified_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    for s_name, s_val, cm, rm in strata_specs:
        m_rows, p_rows = analyze_stratum(s_name, s_val, cand, cm, boot_weights, trials=trials, row_mask=rm)
        stratified_rows.extend(m_rows)
        paired_rows.extend(p_rows)

    cell_rows = evaluate_cells(cand, trials, boot_weights)
    heldout_metrics, heldout_paired = evaluate_heldout_models(
        trials, cand, boot_weights, strata_specs, n_folds=n_folds, seed=seed, tol=tol
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = output_dir / "figures"
    fig_manifest = generate_figures(
        stratified_rows, paired_rows, cell_rows, trials, fig_dir, heldout_paired=heldout_paired
    )

    phase05_rows: list[dict[str, Any]] | None = None
    phase05_overshoot: list[dict[str, Any]] | None = None
    phase05_meta: dict[str, Any] | None = None
    phase05_checks: dict[str, Any] | None = None
    if phase05_dir is not None:
        p05_trials = load_trials(phase05_dir / "trials.csv")
        if p05_trials.split is None:
            raise ValueError("Phase 0.5 trials.csv must include a 'split' ('train'/'eval') column")
        phase05_checks = validate_trials(p05_trials, check_invariants=True, tol=tol)
        train_mask = p05_trials.split == "train"
        eval_mask = p05_trials.split == "eval"
        if not train_mask.any() or not eval_mask.any():
            raise ValueError("Phase 0.5 trials.csv must have both 'train' and 'eval' candidates")
        phase05_rows, phase05_meta = evaluate_shrinkage_split(
            p05_trials, train_mask, eval_mask, n_boot=min(n_boot, 1000), seed=seed, tol=tol
        )
        phase05_overshoot = [
            r for r in phase05_rows if r["stratum"] == "suite" and r["value"] == "gradient_overshoot"
        ]
        write_csv(output_dir / "phase05_shrinkage.csv", phase05_rows)
        if phase05_overshoot:
            write_csv(output_dir / "phase05_overshoot.csv", phase05_overshoot)
        fig_manifest.extend(generate_phase05_figures(phase05_rows, phase05_overshoot or [], fig_dir))

    report_text = render_report(
        config,
        checks,
        summary_check,
        stratified_rows,
        paired_rows,
        cell_rows,
        n_boot,
        heldout_metrics=heldout_metrics,
        heldout_paired=heldout_paired,
        phase05_rows=phase05_rows,
        phase05_overshoot=phase05_overshoot,
        phase05_meta=phase05_meta,
    )

    write_csv(output_dir / "stratified_metrics.csv", stratified_rows)
    write_csv(output_dir / "paired_comparisons.csv", paired_rows)
    write_csv(output_dir / "cell_comparisons.csv", cell_rows)
    write_csv(output_dir / "heldout_metrics.csv", heldout_metrics)
    write_csv(output_dir / "heldout_paired.csv", heldout_paired)
    (output_dir / "validation.json").write_text(
        json.dumps(
            {
                "analytical_checks": checks,
                "summary_consistency": summary_check,
                "phase05_checks": phase05_checks,
                "phase05_meta": phase05_meta,
                "figures": fig_manifest,
            },
            indent=2,
        )
        + "\n"
    )
    (output_dir / "report.md").write_text(report_text)

    return {
        "n_stratified_rows": len(stratified_rows),
        "n_paired_rows": len(paired_rows),
        "n_cell_rows": len(cell_rows),
        "n_heldout_rows": len(heldout_metrics),
        "n_phase05_rows": len(phase05_rows) if phase05_rows else 0,
        "figures": fig_manifest,
        "output_dir": str(output_dir),
    }


def run_pr3_all(
    suite_dirs: dict[str, Path],
    output_dir: Path,
    phase0_dir: Path | None = None,
    n_boot: int = 2000,
    seed: int = 0,
    tol: float = 1e-10,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Run full PR #3 statistical analysis, Section 23 PDF/PNG figures, and Section 27D report."""
    phase0_checks = None
    if phase0_dir is not None and (phase0_dir / "trials.csv").is_file():
        p0_trials = load_trials(phase0_dir / "trials.csv")
        p0_sum = load_summary(phase0_dir / "summary.csv") if (phase0_dir / "summary.csv").is_file() else None
        phase0_checks, _ = validate_all(p0_trials, summary_rows=p0_sum, check_invariants=True, tol=tol)

    res = run_pr3_analysis(
        suite_dirs=suite_dirs,
        output_dir=output_dir,
        n_boot=n_boot,
        seed=seed,
        tol=tol,
        allow_partial=allow_partial,
    )
    fig_manifest = generate_pr3_figures(res, output_dir / "figures")
    report_text = render_pr3_report(res, phase0_checks=phase0_checks)
    (output_dir / "report.md").write_text(report_text)
    meta_path = output_dir / "pr3_meta.json"
    meta_json = json.loads(meta_path.read_text())
    meta_json["figures"] = fig_manifest
    if phase0_checks is not None:
        meta_json["phase0_checks"] = phase0_checks
    meta_path.write_text(json.dumps(meta_json, indent=2) + "\n")
    return {"output_dir": str(output_dir), "figures": fig_manifest, "meta": meta_json}
