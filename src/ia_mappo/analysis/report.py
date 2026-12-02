"""Data-driven Markdown research report generation (no hardcoded empirical conclusions)."""
from __future__ import annotations

from typing import Any

import numpy as np

from .data import METHODS


def _index_rows(rows: list[dict[str, Any]], key_fields: tuple[str, ...]) -> dict[tuple[Any, ...], dict[str, Any]]:
    return {tuple(r[k] for k in key_fields): r for r in rows}


def _fmt(v: float | None, digits: int = 4, signed: bool = False) -> str:
    if v is None or not np.isfinite(v):
        return "—"
    fmt_spec = f"{{:{'+' if signed else ''}.{digits}f}}"
    return fmt_spec.format(v)


def _fmt_ci(val: float | None, lo: float | None, hi: float | None, digits: int = 4, signed: bool = False, scale: float = 1.0) -> str:
    if val is None or not np.isfinite(val):
        return "—"
    v = val * scale
    if lo is None or hi is None or not (np.isfinite(lo) and np.isfinite(hi)):
        return _fmt(v, digits=digits, signed=signed)
    return f"{_fmt(v, digits=digits, signed=signed)} [{_fmt(lo * scale, digits=digits, signed=signed)}, {_fmt(hi * scale, digits=digits, signed=signed)}]"


def _direction_word(delta: float | None, tol: float = 1e-12) -> str:
    if delta is None or not np.isfinite(delta):
        return "leaves unchanged"
    if delta < -tol:
        return "reduces"
    if delta > tol:
        return "increases"
    return "leaves unchanged"


def _ci_excludes_zero_sign(lo: float | None, hi: float | None) -> str:
    if lo is None or hi is None:
        return "unknown"
    if hi < 0.0:
        return "negative"
    if lo > 0.0:
        return "positive"
    return "includes_zero"


def render_report(
    config: dict[str, Any] | None,
    checks: dict[str, Any],
    summary_check: dict[str, Any],
    stratified_rows: list[dict[str, Any]],
    paired_rows: list[dict[str, Any]],
    cell_rows: list[dict[str, Any]],
    n_boot: int,
    heldout_metrics: list[dict[str, Any]] | None = None,
    heldout_paired: list[dict[str, Any]] | None = None,
    phase05_rows: list[dict[str, Any]] | None = None,
    phase05_overshoot: list[dict[str, Any]] | None = None,
    phase05_meta: dict[str, Any] | None = None,
    fdr_alpha: float = 0.05,
) -> str:
    """Render a fully data-driven Markdown report without hardcoded empirical conclusions."""
    s_idx = _index_rows(stratified_rows, ("stratum", "value", "method"))
    p_idx = _index_rows(paired_rows, ("stratum", "value", "comparison"))
    ho_m_idx = _index_rows(heldout_metrics, ("fit_scope", "stratum", "value", "model")) if heldout_metrics else {}
    ho_p_idx = _index_rows(heldout_paired, ("fit_scope", "stratum", "value", "comparison")) if heldout_paired else {}

    ov = {m: s_idx[("overall", "all", m)] for m in METHODS}
    ov_p = p_idx[("overall", "all", "g2_vs_g1")]
    ov_pj = p_idx[("overall", "all", "g2_vs_joint_is")]

    worse_rmse_cells = [r for r in cell_rows if r["g2_worse_rmse"]]
    worse_mae_cells = [r for r in cell_rows if r["g2_worse_mae"]]
    exp_worse_mae_cells = [r for r in cell_rows if r["d_mae_ci_lo"] is not None and r["d_mae_ci_lo"] > 0.0]
    exp_better_mae_cells = [r for r in cell_rows if r["d_mae_ci_hi"] is not None and r["d_mae_ci_hi"] < 0.0]
    fdr_worse_mae_cells = [r for r in cell_rows if r.get("fdr_sig_worse_mae")]
    fdr_better_mae_cells = [r for r in cell_rows if r.get("fdr_sig_better_mae")]

    rmse_dir = _direction_word(ov_p["d_rmse"])
    far_dir = _direction_word(ov_p["d_far"])
    far_clause = (
        f"Overall False Acceptance Rate (FAR, across {ov['g1']['harmful_candidates']} harmful candidates / "
        f"{ov['g1']['harmful_batches']} batches) {far_dir} from **{_fmt(ov['g1']['far'] * 100, 2)}%** to "
        f"**{_fmt(ov['g2']['far'] * 100, 2)}%** (`d_FAR` = {_fmt_ci(ov_p['d_far'], ov_p['d_far_ci_lo'], ov_p['d_far_ci_hi'], digits=2, signed=True, scale=100.0)} pp)."
        if ov["g1"]["far"] is not None and ov["g2"]["far"] is not None
        else "Overall FAR is undefined because the supplied dataset contains no harmful candidates."
    )

    lines = [
        "# IA-MAPPO Statistical Analysis Report",
        "",
        "> **Scope & Non-Claims**: This report summarizes automated statistical checks on synthetic single-step binary-action games (`Phase 0` and optional `Phase 0.5`). These experiments test ratio-estimator behavior under exact expected-return centering and do **not** establish actual MAPPO training performance improvements.",
        "",
        "## 1. Automated Statistical Summary",
        "",
        f"Across **{checks['n_candidates']:,} candidate policies** (**{checks['n_batches']:,} Monte Carlo batches**, "
        f"{config.get('repeats', 'N/A') if config else 'N/A'} replicates per candidate, "
        f"{config.get('samples', 'N/A') if config else 'N/A'} samples per batch), replacing `G1` with `G2` "
        f"{rmse_dir} overall RMSE from **{_fmt(ov['g1']['rmse'])}** (95% cluster CI [{_fmt(ov['g1']['rmse_ci_lo'])}, {_fmt(ov['g1']['rmse_ci_hi'])}]) "
        f"to **{_fmt(ov['g2']['rmse'])}** (95% CI [{_fmt(ov['g2']['rmse_ci_lo'])}, {_fmt(ov['g2']['rmse_ci_hi'])}]), "
        f"with paired `d_MAE(G2 - G1)` = **{_fmt_ci(ov_p['d_mae'], ov_p['d_mae_ci_lo'], ov_p['d_mae_ci_hi'], signed=True)}** "
        f"and `d_RMSE(G2 - G1)` = **{_fmt_ci(ov_p['d_rmse'], ov_p['d_rmse_ci_lo'], ov_p['d_rmse_ci_hi'], signed=True)}**. "
        f"{far_clause}",
        "",
        "**Observed stratum and cell patterns (computed directly from the supplied data):**",
        f"- **Cell-level heterogeneity (`{len(cell_rows)}` cells)**: `G2` exhibits higher RMSE than `G1` in **{len(worse_rmse_cells)} / {len(cell_rows)}** cells "
        f"({100.0 * len(worse_rmse_cells) / max(len(cell_rows), 1):.1f}%) and higher MAE in **{len(worse_mae_cells)} / {len(cell_rows)}** cells. "
        f"After Benjamini–Hochberg FDR adjustment across all cells (`q < {fdr_alpha}`), `G2` has significantly lower MAE in **{len(fdr_better_mae_cells)}** cells "
        f"and significantly higher MAE in **{len(fdr_worse_mae_cells)}** cells (exploratory unadjusted 95% CIs exclude zero in {len(exp_better_mae_cells)} better / {len(exp_worse_mae_cells)} worse cells).",
    ]

    # Dynamic team-size summary (smallest vs largest N present)
    n_vals = sorted({int(r["value"]) for r in stratified_rows if r["stratum"] == "agents"})
    if len(n_vals) >= 2:
        n_lo, n_hi = str(n_vals[0]), str(n_vals[-1])
        r_lo_1, r_lo_2 = s_idx[("agents", n_lo, "g1")], s_idx[("agents", n_lo, "g2")]
        r_hi_1, r_hi_2 = s_idx[("agents", n_hi, "g1")], s_idx[("agents", n_hi, "g2")]
        p_lo, p_hi = p_idx[("agents", n_lo, "g2_vs_g1")], p_idx[("agents", n_hi, "g2_vs_g1")]
        far_hi_str = (
            f"and {_direction_word(p_hi['d_far'])} FAR from **{_fmt(r_hi_1['far'] * 100, 2)}%** to **{_fmt(r_hi_2['far'] * 100, 2)}%** "
            f"(`d_FAR` = {_fmt_ci(p_hi['d_far'], p_hi['d_far_ci_lo'], p_hi['d_far_ci_hi'], digits=2, signed=True, scale=100.0)} pp)"
            if (r_hi_1["far"] is not None and r_hi_2["far"] is not None)
            else "with undefined FAR"
        )
        lines.append(
            f"- **Observed team-size trend (`N={n_lo}` vs `N={n_hi}`)**: At `N={n_lo}`, `G2` {_direction_word(p_lo['d_rmse'])} RMSE from "
            f"**{_fmt(r_lo_1['rmse'])}** to **{_fmt(r_lo_2['rmse'])}** (`oracle_g1` RMSE = **{_fmt(s_idx[('agents', n_lo, 'oracle_g1')]['rmse'])}**). "
            f"At `N={n_hi}`, `G2` {_direction_word(p_hi['d_rmse'])} RMSE from **{_fmt(r_hi_1['rmse'])}** to **{_fmt(r_hi_2['rmse'])}** "
            f"(`oracle_g1` RMSE = **{_fmt(s_idx[('agents', n_hi, 'oracle_g1')]['rmse'])}**, `G2` sampling RMSE = **{_fmt(r_hi_2['sample_rmse'])}**) {far_hi_str}."
        )

    # Dynamic additive summary
    if ("regime", "additive (c=0,t=0)", "g1") in s_idx:
        ad1 = s_idx[("regime", "additive (c=0,t=0)", "g1")]
        ad2 = s_idx[("regime", "additive (c=0,t=0)", "g2")]
        adp = p_idx[("regime", "additive (c=0,t=0)", "g2_vs_g1")]
        lines.append(
            f"- **Additive games (`c=0, t=0`)**: `oracle_g1` RMSE is **{_fmt(ad1['oracle_rmse'])}**, while `G2` {_direction_word(adp['d_rmse'])} RMSE "
            f"from **{_fmt(ad1['rmse'])}** to **{_fmt(ad2['rmse'])}** (`d_MAE` = {_fmt_ci(adp['d_mae'], adp['d_mae_ci_lo'], adp['d_mae_ci_hi'], signed=True)})."
        )

    # Dynamic gradient direction summary with candidate support flagging
    if ("direction", "gradient", "g1") in s_idx:
        gr1 = s_idx[("direction", "gradient", "g1")]
        gr2 = s_idx[("direction", "gradient", "g2")]
        gro2 = s_idx[("direction", "gradient", "oracle_g2")]
        grp = p_idx[("direction", "gradient", "g2_vs_g1")]
        if gr1["far"] is not None and gr2["far"] is not None:
            sup_note = (
                f" (**LOW SUPPORT: only {gr1['harmful_candidates']} distinct harmful candidates across {gr1['harmful_batches']} batches — treat as exploratory/fragile**)"
                if gr1["far_low_support"]
                else f" ({gr1['harmful_candidates']} distinct harmful candidates / {gr1['harmful_batches']} batches)"
            )
            lines.append(
                f"- **Gradient-aligned direction**: `G2` {_direction_word(grp['d_far'])} harmful-candidate FAR from "
                f"**{_fmt(gr1['far'] * 100, 2)}%** to **{_fmt(gr2['far'] * 100, 2)}%** (`oracle_g2` FAR = **{_fmt(gro2['far'] * 100, 2)}%**){sup_note}."
            )
        else:
            lines.append("- **Gradient-aligned direction**: Zero harmful candidates observed (`FAR` undefined).")

    lines.extend([
        "",
        "### Methodological Note on Observed Scaling",
        "- In this synthetic benchmark, policy candidates match a fixed **team** KL budget (`KL(old || new)`) and edge weights scale by $1/\\sqrt{|E|}$ (`chain`: $|E|=N-1$, `dense`: $|E|=N(N-1)/2$). Under homogeneous updates $u_i = O(N^{-1/2})$, individual pairwise products scale as $u_i u_j = O(N^{-1})$, whereas aggregate interaction magnitude depends on topology, coefficient normalization, update alignment, and sign cancellation—so any observed decrease in `oracle_g1` error with $N$ is specific to this construction rather than a universal $O(1/N)$ theorem.",
        "- In additive games (`oracle_pair = 0`), $\\mathrm{MSE}(\\hat{G}_2) - \\mathrm{MSE}(\\hat{G}_1) = \\mathrm{Var}(\\hat{P}) + 2\\,\\mathrm{Cov}(\\hat{G}_1 - G_{\\text{true}}, \\hat{P})$ depends on both pairwise sampling variance and correlation with $\\hat{G}_1$.",
        "",
        "---",
        "",
        "## 2. Fail-Fast Validation & Analytical Invariants",
        "",
        f"- `summary.csv` completeness & value cross-check: **{summary_check['checked_summary_rows']}** rows verified, max absolute difference = `{summary_check['max_abs_diff']:.3e}`.",
        f"- Team KL matching error: `max |team_kl - kl_target|` = `{checks['max_abs_kl_error']:.3e}`.",
        f"- Additive games (`c=0, t=0`): `max |oracle_pair|` = `{_fmt(checks['additive_max_abs_oracle_pair'], 6)}`, `max |oracle_remainder|` = `{_fmt(checks['additive_max_abs_oracle_remainder'], 6)}`.",
        f"- Pairwise games (`t=0`): `max |oracle_remainder|` = `{_fmt(checks['pairwise_max_abs_oracle_remainder'], 6)}`.",
        f"- Three-way games (`t=1, N>=4`): `max |oracle_remainder|` = `{_fmt(checks['threeway_ge4_max_abs_oracle_remainder'], 5)}` (nonzero fraction = `{_fmt(checks['threeway_ge4_nonzero_remainder_frac'], 3)}`).",
        f"- Three-way `N=2` note: `max |oracle_remainder|` = `{_fmt(checks['threeway_n2_max_abs_oracle_remainder'], 6)}` (sliding triples `(i,i+1,i+2)` are empty at $N=2$).",
        "",
        "---",
        "",
        "## 3. Error Decomposition & Paired Comparisons",
        "",
        f"Confidence intervals use **{n_boot:,} cell-stratified candidate-cluster bootstrap replicates**, resampling unique candidates (`trial`) with replacement while preserving all Monte Carlo replicates per candidate.",
        "",
        "| Method | Total RMSE [95% CI] | Oracle Approx. RMSE | Finite-Sample RMSE | MAE [95% CI] | Bias [95% CI] | FAR (%) [95% CI] | FRR (%) [95% CI] |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for m in METHODS:
        r = ov[m]
        lines.append(
            f"| `{m}` | {_fmt_ci(r['rmse'], r['rmse_ci_lo'], r['rmse_ci_hi'])} | "
            f"{_fmt(r['oracle_rmse'])} | {_fmt(r['sample_rmse'])} | "
            f"{_fmt_ci(r['mae'], r['mae_ci_lo'], r['mae_ci_hi'])} | "
            f"{_fmt_ci(r['bias'], r['bias_ci_lo'], r['bias_ci_hi'], signed=True)} | "
            f"{_fmt_ci(r['far'], r['far_ci_lo'], r['far_ci_hi'], digits=2, scale=100.0)} | "
            f"{_fmt_ci(r['frr'], r['frr_ci_lo'], r['frr_ci_hi'], digits=2, scale=100.0)} |"
        )

    lines.extend([
        "",
        f"- **MSE decomposition**: `G1` (`mse_oracle`=`{checks['mse_decomposition']['g1']['mse_oracle']:.6f}`, `mse_sample`=`{checks['mse_decomposition']['g1']['mse_sample']:.6f}`) vs. `G2` (`mse_oracle`=`{checks['mse_decomposition']['g2']['mse_oracle']:.6f}`, `mse_sample`=`{checks['mse_decomposition']['g2']['mse_sample']:.6f}`).",
        f"- **`G2` vs. `Joint IS`**: `d_RMSE` = {_fmt_ci(ov_pj['d_rmse'], ov_pj['d_rmse_ci_lo'], ov_pj['d_rmse_ci_hi'], signed=True)}, `d_MAE` = {_fmt_ci(ov_pj['d_mae'], ov_pj['d_mae_ci_lo'], ov_pj['d_mae_ci_hi'], signed=True)}.",
        f"- **McNemar decision agreement (`G2` vs `G1`)**: harmful (`both_FA`={ov_p['harm_both_fa']}, `G1_only_FA`={ov_p['harm_b_only_fa']}, `G2_only_FA`={ov_p['harm_a_only_fa']}, `both_rej`={ov_p['harm_both_rej']}); beneficial (`both_FR`={ov_p['ben_both_fr']}, `G1_only_FR`={ov_p['ben_b_only_fr']}, `G2_only_FR`={ov_p['ben_a_only_fr']}, `both_acc`={ov_p['ben_both_acc']}).",
        "",
        "![Error decomposition across game families and KL budgets](figures/fig1_error_decomposition.png)",
        "",
        "---",
        "",
        "## 4. Stratified Metrics & Exploratory Within-Cell Association",
        "",
        "Note: `within_cell_skill` measures raw uncalibrated estimator skill $1 - \\mathrm{MSE}_{\\text{raw}} / \\mathrm{Var}_{\\text{within-cell}}(G_{\\text{true}})$ rather than fitted regression $R^2$. See Section 5 for strict candidate-grouped held-out evaluation.",
        "",
        "| Stratum | Value | Harm Cands (Batches) | G1 RMSE | G2 RMSE | d_RMSE (G2-G1) [95% CI] | G1 FAR (%) | G2 FAR (%) | Support | Pair SNR | Exploratory Partial r |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ])

    for s_name in ("regime", "agents", "coupling", "topology", "kl_target", "direction"):
        vals = sorted({r["value"] for r in stratified_rows if r["stratum"] == s_name}, key=lambda x: float(x) if x.replace(".", "", 1).isdigit() else x)
        for v in vals:
            g1r = s_idx[(s_name, v, "g1")]
            g2r = s_idx[(s_name, v, "g2")]
            pr = p_idx[(s_name, v, "g2_vs_g1")]
            sup = "LOW" if g1r["far_low_support"] else "ok"
            lines.append(
                f"| `{s_name}` | `{v}` | {g1r['harmful_candidates']} ({g1r['harmful_batches']}) | "
                f"{_fmt(g1r['rmse'])} | {_fmt(g2r['rmse'])} | "
                f"{_fmt_ci(pr['d_rmse'], pr['d_rmse_ci_lo'], pr['d_rmse_ci_hi'], signed=True)} | "
                f"{_fmt(g1r['far'] * 100 if g1r['far'] is not None else None, 2)} | "
                f"{_fmt(g2r['far'] * 100 if g2r['far'] is not None else None, 2)} | "
                f"{sup} | {_fmt(pr['pair_snr'], 2)} | {_fmt(pr['within_cell_partial_r_pair'], 3, signed=True)} |"
            )

    lines.extend([
        "",
        "![Team size and coupling crossover](figures/fig2_team_size_coupling_crossover.png)",
        "",
        "![Decision error rates across team size and direction](figures/fig3_decision_error_rates.png)",
        "",
        "---",
        "",
        "## 5. Candidate-Grouped Held-Out Evaluation (`M1: G1 + KL` vs. `M2: G1 + KL + pair`)",
        "",
    ])

    if ("global", "overall", "all", "m1_g1_kl") in ho_m_idx and ("global", "overall", "all", "m2_g1_kl_pair") in ho_m_idx:
        hm0 = ho_m_idx.get(("global", "overall", "all", "m0_kl"))
        hm1 = ho_m_idx[("global", "overall", "all", "m1_g1_kl")]
        hm2 = ho_m_idx[("global", "overall", "all", "m2_g1_kl_pair")]
        hp = ho_p_idx[("global", "overall", "all", "m2_vs_m1")]

        lines.extend([
            "5-fold cross-validation grouped strictly by candidate ID (`trial`) and stratified by cell (zero candidate leakage between train and evaluation folds):",
            "",
            "| Scope / Stratum | Model | Held-Out RMSE [95% CI] | Held-Out R² | Cal. Slope | Held-Out FAR (%) | AUROC | Brier | Log-Loss | ECE |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for m_lbl, mr in ([("M0 (KL only)", hm0)] if hm0 else []) + [("M1 (G1 + KL)", hm1), ("M2 (G1 + KL + pair)", hm2)]:
            lines.append(
                f"| Global overall | {m_lbl} | {_fmt_ci(mr['rmse'], mr['rmse_ci_lo'], mr['rmse_ci_hi'])} | "
                f"{_fmt(mr['r2_oos'])} | {_fmt(mr['cal_slope'], 3)} | "
                f"{_fmt(mr['far'] * 100 if mr['far'] is not None else None, 2)} | "
                f"{_fmt(mr['auroc'])} | {_fmt(mr['brier'])} | {_fmt(mr['log_loss'])} | {_fmt(mr['ece'])} |"
            )

        lines.extend([
            "",
            f"- **Global paired `M2 - M1` out-of-sample delta**: `d_RMSE` = **{_fmt_ci(hp['d_rmse'], hp['d_rmse_ci_lo'], hp['d_rmse_ci_hi'], signed=True)}**, "
            f"`d_MAE` = **{_fmt_ci(hp['d_mae'], hp['d_mae_ci_lo'], hp['d_mae_ci_hi'], signed=True)}**, "
            f"`d_FAR` = **{_fmt_ci(hp['d_far'], hp['d_far_ci_lo'], hp['d_far_ci_hi'], digits=2, signed=True, scale=100.0)} pp**, "
            f"`d_AUROC` = **{_fmt(hp['d_auroc'], signed=True)}**, `d_Brier` = **{_fmt_ci(hp['d_brier'], hp['d_brier_ci_lo'], hp['d_brier_ci_hi'], signed=True)}**, "
            f"`d_LogLoss` = **{_fmt_ci(hp['d_log_loss'], hp['d_log_loss_ci_lo'], hp['d_log_loss_ci_hi'], signed=True)}**.",
            "",
            "### Within-Stratum Candidate-Grouped CV (`M2` vs. `M1`)",
            "",
            "| Stratum | Value | M1 RMSE | M2 RMSE | d_RMSE (M2-M1) [95% CI] | M1 AUROC | M2 AUROC | M2 Cal. Slope |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        for (fs, sn, sv, comp), pr in sorted(ho_p_idx.items()):
            if fs != "within_stratum" or comp != "m2_vs_m1":
                continue
            m1r = ho_m_idx[(fs, sn, sv, "m1_g1_kl")]
            m2r = ho_m_idx[(fs, sn, sv, "m2_g1_kl_pair")]
            lines.append(
                f"| `{sn}` | `{sv}` | {_fmt(m1r['rmse'])} | {_fmt(m2r['rmse'])} | "
                f"{_fmt_ci(pr['d_rmse'], pr['d_rmse_ci_lo'], pr['d_rmse_ci_hi'], signed=True)} | "
                f"{_fmt(m1r['auroc'])} | {_fmt(m2r['auroc'])} | {_fmt(m2r['cal_slope'], 3)} |"
            )
    else:
        lines.append("Held-out evaluation was skipped or had insufficient samples.")

    lines.extend([
        "",
        "![Pairwise SNR and held-out M2 vs M1 comparison](figures/fig4_matched_kl_utility.png)",
        "",
        "![Topology and three-way negative control](figures/fig5_topology_and_threeway_control.png)",
        "",
        "---",
        "",
        "## 6. Cells Where `G2` Exceeds `G1` Error (Exploratory & FDR-Adjusted)",
        "",
        "| Cell (`N, topo, c, t, kl, dir`) | G1 RMSE | G2 RMSE | d_RMSE | d_MAE [95% CI] | p_MAE | q_MAE (BH-FDR) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])

    for r in sorted(cell_rows, key=lambda x: x["d_rmse_g2_g1"], reverse=True)[:10]:
        cell_lbl = f"({r['agents']}, {r['topology']}, {r['coupling']}, {r['triple']}, {r['kl_target']}, {r['direction']})"
        lines.append(
            f"| `{cell_lbl}` | {_fmt(r['g1_rmse'], 5)} | {_fmt(r['g2_rmse'], 5)} | "
            f"{_fmt(r['d_rmse_g2_g1'], 5, signed=True)} | "
            f"{_fmt_ci(r['d_mae_g2_g1'], r['d_mae_ci_lo'], r['d_mae_ci_hi'], digits=5, signed=True)} | "
            f"{_fmt(r.get('p_value_mae'), 4)} | {_fmt(r.get('q_value_mae'), 4)} |"
        )

    # Optional Phase 0.5 section
    if phase05_rows:
        p05_idx = _index_rows(phase05_rows, ("stratum", "value", "estimator"))
        lines.extend([
            "",
            "---",
            "",
            "## 7. Phase 0.5: Adaptive Shrinkage, Sample-Size Sweep, Large Teams (`N<=64`), & Overshoot Replication",
            "",
        ])
        if phase05_meta:
            lines.append(
                f"Train/Eval split: **{phase05_meta['n_train_candidates']:,}** training candidates vs. "
                f"**{phase05_meta['n_eval_candidates']:,}** strictly disjoint evaluation candidates "
                f"(EB $\\alpha$={phase05_meta['eb_alpha']:.3f}; global diagnostic $\\lambda^*$={phase05_meta['oracle_global_lambda']:.3f})."
            )
            lines.append("")

        lines.extend([
            "| Estimator | Mean lambda | Held-Out RMSE [95% CI] | d_RMSE vs G1 [95% CI] | d_RMSE vs G2 [95% CI] | Held-Out MAE | Held-Out FAR (%) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for est in ("g1", "shrink_025", "shrink_050", "shrink_075", "g2", "adaptive_eb", "adaptive_learned", "oracle_fitted"):
            if ("overall", "all", est) not in p05_idx:
                continue
            r = p05_idx[("overall", "all", est)]
            lines.append(
                f"| `{est}` | {_fmt(r['mean_lambda'], 3)} | {_fmt_ci(r['rmse'], r['rmse_ci_lo'], r['rmse_ci_hi'])} | "
                f"{_fmt_ci(r['d_rmse_vs_g1'], r['d_rmse_vs_g1_ci_lo'], r['d_rmse_vs_g1_ci_hi'], signed=True)} | "
                f"{_fmt_ci(r['d_rmse_vs_g2'], r['d_rmse_vs_g2_ci_lo'], r['d_rmse_vs_g2_ci_hi'], signed=True)} | "
                f"{_fmt(r['mae'])} | {_fmt(r['far'] * 100 if r['far'] is not None else None, 2)} |"
            )

        if phase05_overshoot:
            ov_map = {r["estimator"]: r for r in phase05_overshoot}
            g1o = ov_map.get("g1")
            if g1o:
                lines.extend([
                    "",
                    f"### Expanded Gradient-Overshoot Replication ({g1o['harmful_candidates']} distinct harmful candidates / {g1o['harmful_batches']} batches)",
                    "",
                    "| Estimator | Held-Out FAR (%) [95% CI] | Held-Out RMSE | Mean lambda |",
                    "|---|---:|---:|---:|",
                ])
                for est in ("g1", "shrink_025", "shrink_050", "shrink_075", "g2", "adaptive_eb", "adaptive_learned", "oracle_fitted"):
                    if est in ov_map:
                        r = ov_map[est]
                        lines.append(
                            f"| `{est}` | {_fmt_ci(r['far'], r['far_ci_lo'], r['far_ci_hi'], digits=2, scale=100.0)} | "
                            f"{_fmt(r['rmse'])} | {_fmt(r['mean_lambda'], 3)} |"
                        )

        lines.extend([
            "",
            "![Phase 0.5 sample-size sweep and N=2..64 scaling](figures/fig6_phase05_sample_and_team_scaling.png)",
            "",
            "![Phase 0.5 shrinkage tradeoff and overshoot replication](figures/fig7_phase05_shrinkage_and_overshoot.png)",
        ])

    # Explicit automated criterion checklist (non-prescriptive: decision remains human)
    ho_m2_beats_m1 = False
    if ("global", "overall", "all", "m2_vs_m1") in ho_p_idx:
        hp_ov = ho_p_idx[("global", "overall", "all", "m2_vs_m1")]
        ho_m2_beats_m1 = _ci_excludes_zero_sign(hp_ov["d_rmse_ci_lo"], hp_ov["d_rmse_ci_hi"]) == "negative"

    lines.extend([
        "",
        "---",
        "",
        "## 8. Programmatic Diagnostic Criteria Checklist (Non-Prescriptive)",
        "",
        "These binary checks summarize numerical outcomes on the supplied dataset; deciding whether to proceed to real MAPPO instrumentation remains a human research decision:",
        f"- Analytical & summary invariants enforced cleanly: **PASS** (`summary max_abs_diff = {summary_check['max_abs_diff']:.3e}`).",
        f"- Overall paired `G2 - G1` RMSE CI strictly < 0: **{'PASS' if _ci_excludes_zero_sign(ov_p['d_rmse_ci_lo'], ov_p['d_rmse_ci_hi']) == 'negative' else 'FAIL'}**.",
        f"- Held-out global `M2 (G1+KL+pair)` beats `M1 (G1+KL)` RMSE (CI < 0): **{'PASS' if ho_m2_beats_m1 else 'FAIL'}**.",
        f"- Negative control / variance degradation observed (`G2` RMSE > `G1` RMSE in >= 1 cell): **{'YES' if len(worse_rmse_cells) > 0 else 'NO'}** ({len(worse_rmse_cells)}/{len(cell_rows)} cells).",
        "",
        "---",
        "",
        "## 9. Reproducibility",
        "",
        "```bash",
        "uv sync",
        "uv run pytest -v",
        "uv run python -m ia_mappo.sweep --output results/phase0",
        "uv run python -m ia_mappo.phase05 --output results/phase05",
        "uv run python -m ia_mappo.analysis --input results/phase0 --phase05 results/phase05 --output results/phase0/analysis",
        "```",
        "",
    ])
    return "\n".join(lines)
