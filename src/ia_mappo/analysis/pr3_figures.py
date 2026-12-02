"""Publication-quality PDF and PNG figures for PR #3 (Section 23, Figures 1-6)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .figures import _configure_mpl, _save_fig, _yerr_bounds


_PR3_COLORS = {
    "g1": "#0072B2",
    "shrink_050": "#CC79A7",
    "g2": "#D55E00",
    "naive": "#7F7F7F",
    "pp": "#E69F00",
    "cov_pp": "#009E73",
    "cf_half_cov_pp": "#56B4E9",
    "cf_half_cov": "#56B4E9",
    "cf_full_cov_pp": "#1B9E77",
    "cf_full_cov": "#1B9E77",
    "fit_global": "#8C564B",
    "adaptive_learned": "#9467BD",
    "eb_tuned": "#2CA02C",
    "oracle_approx": "#222222",
    "oracle_cov": "#222222",
}

_EST_LABELS = {
    "g1": "G1 (first-order)",
    "shrink_050": "Fixed λ=0.50",
    "g2": "G2 (full pair)",
    "naive": "Naive plug-in",
    "pp": "Positive-part (PP)",
    "cov_pp": "Cov-aware PP",
    "cf_half_cov_pp": "CF-half Cov PP",
    "cf_half_cov": "CF-half Cov PP",
    "cf_full_cov_pp": "CF-full Cov PP",
    "cf_full_cov": "CF-full Cov PP",
    "fit_global": "Global fitted λ",
    "adaptive_learned": "Learned gate",
    "eb_tuned": "Val-tuned EB",
    "oracle_approx": "Approx. oracle (ref)",
    "oracle_cov": "Exact cov oracle (ref)",
}


def generate_pr3_figures(results: dict[str, Any], fig_dir: Path) -> list[dict[str, str]]:
    """Generate the 6 PR #3 PDF+PNG figures directly from analyzed experimental outputs."""
    _configure_mpl()
    manifest: list[dict[str, str]] = []
    strat = results["stratified"]
    s_idx = {(r["stratum"], r["value"], r["estimator"]): r for r in strat}

    # ---- Figure 1: Bias-Variance Crossover across Sample Budget B & Game Regimes ----
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4), gridspec_kw={"width_ratios": [1.15, 1.0]})
    ax = axes[0]
    sample_stratum = "samples_matched" if any(r["stratum"] == "samples_matched" for r in strat) else "samples"
    sample_vals = sorted({int(r["value"]) for r in strat if r["stratum"] == sample_stratum})
    if sample_vals:
        x = np.arange(len(sample_vals))
        for est, marker, ls in [
            ("g1", "o", "-"),
            ("shrink_050", "v", "-."),
            ("g2", "s", "-"),
            ("cov_pp", "D", "-"),
            ("fit_global", "^", "-"),
            ("oracle_approx", "*", "--"),
        ]:
            rows_e = [s_idx[(sample_stratum, str(b), est)] for b in sample_vals if (sample_stratum, str(b), est) in s_idx]
            if len(rows_e) != len(sample_vals):
                continue
            vals = [r["rmse"] for r in rows_e]
            yerr = _yerr_bounds(rows_e, "rmse", "rmse_ci_lo", "rmse_ci_hi")
            ax.errorbar(
                x, vals, yerr=yerr if est != "oracle_approx" else None,
                marker=marker, linestyle=ls, linewidth=1.8, capsize=3,
                color=_PR3_COLORS[est], label=_EST_LABELS[est],
            )
        ax.set_xticks(x)
        ax.set_xticklabels([str(b) for b in sample_vals])
    ax.set_xlabel("Monte Carlo Batch Size B")
    ax.set_ylabel("Untouched Test RMSE")
    ax.set_title("A. Bias-Variance Crossover vs. Sample Budget B")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.8, ncol=2)

    ax = axes[1]
    reg_defs = [("additive", "Additive"), ("pairwise", "Pairwise"), ("threeway", "Three-way"), ("fourway", "Four-way")]
    regs = [(k, lbl) for k, lbl in reg_defs if ("game_regime", k, "g1") in s_idx]
    if regs:
        xr = np.arange(len(regs))
        w = 0.24
        for off, est in [(-w, "g1"), (0.0, "g2"), (w, "cov_pp")]:
            rows_r = [s_idx[("game_regime", rk, est)] for rk, _ in regs]
            tot = [r["rmse"] for r in rows_r]
            st = [r["struct_rmse"] for r in rows_r]
            yerr = _yerr_bounds(rows_r, "rmse", "rmse_ci_lo", "rmse_ci_hi")
            ax.bar(xr + off, tot, width=w * 0.9, color=_PR3_COLORS[est], alpha=0.88, label=f"{_EST_LABELS[est]} (total)")
            ax.errorbar(xr + off, tot, yerr=yerr, fmt="none", ecolor="#222222", capsize=2.5, elinewidth=0.9)
            ax.bar(xr + off, st, width=w * 0.9, color="none", edgecolor="#111111", hatch="///", linewidth=0.6)
        ax.bar([0], [0], color="white", edgecolor="#111111", hatch="///", label="Hatched: structural error")
        ax.set_xticks(xr)
        ax.set_xticklabels([lbl for _, lbl in regs])
    ax.set_ylabel("Untouched Test RMSE")
    ax.set_title("B. Total vs. Structural Error by Interaction Regime")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.6)

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig1_bias_variance_crossover")
    manifest.append({"figure": "fig1_bias_variance_crossover", "pdf": "figures/fig1_bias_variance_crossover.pdf", "png": "figures/fig1_bias_variance_crossover.png"})

    # ---- Figure 2: Additive Control-Variate Proposition ----
    add_sum = results.get("add_cov_summary", [])
    add_cur = results.get("add_cov_curves", [])
    if add_sum and add_cur:
        fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
        reg_order = [("uniform", "Uniform\n(p=0.5)"), ("reward_aligned", "Reward-\nAligned"), ("reward_opposed", "Reward-\nOpposed"), ("mixed", "Mixed\nSkew")]
        add_idx = {(r["norm_mode"], r["regime"], r["estimator"]): r for r in add_sum}
        ax = axes[0]
        x = np.arange(len(reg_order))
        w = 0.34
        ana_vals = [float(add_idx[("all", rk, "g1")]["mean_c12_analytical"]) for rk, _ in reg_order]
        emp_vals = [float(add_idx[("all", rk, "g1")]["mean_c12_empirical"]) for rk, _ in reg_order]
        ax.bar(x - w / 2, ana_vals, width=w, color="#0072B2", alpha=0.88, label="Analytical E[Cov(AU1, AU2)]")
        ax.bar(x + w / 2, emp_vals, width=w, color="#009E73", alpha=0.88, label="Empirical sample c12")
        ax.axhline(0.0, color="#222222", linewidth=0.9, linestyle="--")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in reg_order])
        ax.set_ylabel("Per-Transition Covariance c12")
        ax.set_title("A. Analytical vs. Empirical Additive Covariance")
        ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.0)

        ax = axes[1]
        reg_colors = {"uniform": "#4D4D4D", "reward_aligned": "#009E73", "reward_opposed": "#D55E00", "mixed": "#CC79A7"}
        for rk, lbl in reg_order:
            pts = sorted([r for r in add_cur if r["norm_mode"] == "all" and r["regime"] == rk], key=lambda r: float(r["lambda"]))
            ls_grid = [float(p["lambda"]) for p in pts]
            rel_mse = [float(p["rel_mse_to_g1"]) for p in pts]
            lbl_clean = lbl.replace("-\n", "-").replace("\n", " ")
            ax.plot(ls_grid, rel_mse, linewidth=2.0, color=reg_colors[rk], label=lbl_clean)
            # Mark empirical cov_pp operating point
            rcov = add_idx[("all", rk, "cov_pp")]
            mse_g1_r = float(add_idx[("all", rk, "g1")]["mse"])
            ax.scatter(
                [float(rcov["mean_lambda"])],
                [float(rcov["mse"]) / max(mse_g1_r, 1e-18)],
                color=reg_colors[rk], edgecolor="#111111", marker="D", s=48, zorder=5,
            )
        ax.axhline(1.0, color="#222222", linewidth=0.9, linestyle="--", label="G1 baseline (ratio=1.0)")
        ax.scatter([], [], color="white", edgecolor="#111111", marker="D", s=45, label="Cov-aware PP (mean λ, MSE)")
        ax.set_xlabel("Shrinkage Coefficient λ")
        ax.set_ylabel("Estimator MSE / MSE(G1)")
        ax.set_title("B. Additive MSE Curve vs. λ (I2 = R3 = 0)")
        ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.6, loc="upper left")

        fig.tight_layout()
        _save_fig(fig, fig_dir, "fig2_additive_control_variate")
        manifest.append({"figure": "fig2_additive_control_variate", "pdf": "figures/fig2_additive_control_variate.pdf", "png": "figures/fig2_additive_control_variate.png"})

    # ---- Figure 3: Adaptive Coefficient Reliability Across SNR ----
    snr_bins = [
        ("low_snr (<1)", "Low SNR (<1)"),
        ("mid_snr (1..3)", "Mid SNR (1..3)"),
        ("high_snr (>=3)", "High SNR (>=3)"),
    ]
    snr_avail = [(k, lbl) for k, lbl in snr_bins if ("snr_bin", k, "cov_pp") in s_idx]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    ests_3 = ["naive", "pp", "cov_pp", "cf_half_cov_pp", "cf_full_cov_pp", "fit_global", "adaptive_learned"]
    if snr_avail:
        xs = np.arange(len(snr_avail))
        bw = 0.11
        ax = axes[0]
        offsets = np.linspace(-(len(ests_3) - 1) / 2, (len(ests_3) - 1) / 2, len(ests_3)) * bw
        for off, est in zip(offsets, ests_3):
            vals = [s_idx[("snr_bin", k, est)]["mae_lambda_vs_oracle"] for k, _ in snr_avail]
            ax.bar(xs + off, vals, width=bw * 0.9, color=_PR3_COLORS[est], label=_EST_LABELS[est])
        ax.set_xticks(xs)
        ax.set_xticklabels([lbl for _, lbl in snr_avail])
        ax.set_ylabel("Mean |λ_hat - λ_oracle|")
        ax.set_title("A. Shrinkage Coefficient Error Across SNR")
        ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.3, ncol=2)

        ax = axes[1]
        for off, est in zip(offsets, ests_3):
            rows_s = [s_idx[("snr_bin", k, est)] for k, _ in snr_avail]
            vals = [r["d_rmse_vs_g1"] for r in rows_s]
            yerr = _yerr_bounds(rows_s, "d_rmse_vs_g1", "d_rmse_vs_g1_ci_lo", "d_rmse_vs_g1_ci_hi")
            ax.bar(xs + off, vals, width=bw * 0.9, color=_PR3_COLORS[est], label=_EST_LABELS[est])
            ax.errorbar(xs + off, vals, yerr=yerr, fmt="none", ecolor="#222222", capsize=1.5, elinewidth=0.7)
        ax.axhline(0.0, color="#222222", linestyle="--", linewidth=0.9)
        ax.set_xticks(xs)
        ax.set_xticklabels([lbl for _, lbl in snr_avail])
        ax.set_ylabel("d_RMSE vs. G1 (negative = better)")
        ax.set_title("B. Estimator Risk Change Relative to G1 Across SNR")

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig3_adaptive_coefficient_reliability")
    manifest.append({"figure": "fig3_adaptive_coefficient_reliability", "pdf": "figures/fig3_adaptive_coefficient_reliability.pdf", "png": "figures/fig3_adaptive_coefficient_reliability.png"})

    # ---- Figure 4: Destructive Interference & Risk-Coverage ----
    rc_rows = results.get("risk_coverage", [])
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    ax = axes[0]
    for est in ("g1", "g2", "cov_pp", "cf_full_cov_pp", "fit_global"):
        pts = sorted([r for r in rc_rows if r["estimator"] == est and r["far"] is not None], key=lambda r: float(r["coverage"]))
        if not pts:
            continue
        ax.plot(
            [100.0 * float(p["coverage"]) for p in pts],
            [100.0 * float(p["far"]) for p in pts],
            marker="o", markersize=3.5, linewidth=1.8,
            color=_PR3_COLORS[est], label=_EST_LABELS[est],
        )
    ax.set_xlabel("Acceptance Coverage (%)")
    ax.set_ylabel("False Acceptance Rate (%)")
    ax.set_title("A. Risk-Coverage Tradeoff (Untouched Test)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=8.0)

    ax = axes[1]
    dec_subsets = [
        ("overall", "all", "All Test\nCandidates"),
        ("game_regime", "destructive_interference", "Destructive\n(G1>0, G*<0)"),
        ("suite", "gradient_overshoot_stress", "Gradient Stress\nTest"),
    ]
    sub_avail = [(sn, sv, lbl) for sn, sv, lbl in dec_subsets if (sn, sv, "g1") in s_idx and s_idx[(sn, sv, "g1")]["far"] is not None]
    if sub_avail:
        xd = np.arange(len(sub_avail))
        ests_4 = ["g1", "g2", "pp", "cov_pp", "cf_full_cov_pp", "fit_global"]
        bw = 0.12
        offs = np.linspace(-(len(ests_4) - 1) / 2, (len(ests_4) - 1) / 2, len(ests_4)) * bw
        for off, est in zip(offs, ests_4):
            rows_d = [s_idx[(sn, sv, est)] for sn, sv, _ in sub_avail]
            vals = [100.0 * float(r["far"]) for r in rows_d]
            yerr = _yerr_bounds(rows_d, "far", "far_ci_lo", "far_ci_hi", scale=100.0)
            ax.bar(xd + off, vals, width=bw * 0.9, color=_PR3_COLORS[est], label=_EST_LABELS[est])
            ax.errorbar(xd + off, vals, yerr=yerr, fmt="none", ecolor="#222222", capsize=2.0, elinewidth=0.8)
        xlabels = []
        for sn, sv, lbl in sub_avail:
            hc = s_idx[(sn, sv, "g1")]["harmful_candidates"]
            low_tag = " [LOW]" if s_idx[(sn, sv, "g1")]["far_low_support"] else ""
            xlabels.append(f"{lbl}\n(n_harm={hc}{low_tag})")
        ax.set_xticks(xd)
        ax.set_xticklabels(xlabels, fontsize=8.2)
        ax.set_ylabel("False Acceptance Rate (%)")
        ax.set_title("B. Ordinary vs. Destructive-Interference FAR")
        ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.5)

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig4_destructive_interference")
    manifest.append({"figure": "fig4_destructive_interference", "pdf": "figures/fig4_destructive_interference.pdf", "png": "figures/fig4_destructive_interference.png"})

    # ---- Figure 5: Higher-Order Truncation & ANOVA Bound ----
    trunc_rows = results.get("truncation", [])
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    ax = axes[0]
    t_regimes = [("pairwise", "Pairwise"), ("threeway (t=1)", "Three-way\n(t=1)"), ("strong_threeway (t>1)", "Strong 3-way\n(t>1)"), ("fourway (q>0)", "Four-way\n(q>0)")]
    t_idx = {(r["regime"], r["topology"]): r for r in trunc_rows}
    avail_tr = [(rk, lbl) for rk, lbl in t_regimes if any((rk, tp) in t_idx for tp in ("chain", "clusters", "dense"))]
    if avail_tr:
        xt = np.arange(len(avail_tr))
        topos = [tp for tp in ("chain", "clusters", "dense") if any((rk, tp) in t_idx for rk, _ in avail_tr)]
        bw = 0.25
        offs = np.linspace(-(len(topos) - 1) / 2, (len(topos) - 1) / 2, len(topos)) * bw
        t_colors = {"chain": "#0072B2", "clusters": "#E69F00", "dense": "#009E73"}
        for off, tp in zip(offs, topos):
            obs = [float(t_idx[(rk, tp)]["mean_abs_r3"]) if (rk, tp) in t_idx else 0.0 for rk, _ in avail_tr]
            bnd = [float(t_idx[(rk, tp)]["mean_anova_bound"]) if (rk, tp) in t_idx else 0.0 for rk, _ in avail_tr]
            ax.bar(xt + off, obs, width=bw * 0.9, color=t_colors.get(tp, "#555555"), label=f"{tp}: mean |R3|")
            ax.plot(xt + off, bnd, marker="_", markersize=11, markeredgewidth=2.0, linestyle="none", color="#D55E00")
        ax.plot([], [], marker="_", markersize=11, markeredgewidth=2.0, linestyle="none", color="#D55E00", label="Mean ANOVA bound")
        ax.set_xticks(xt)
        ax.set_xticklabels([lbl for _, lbl in avail_tr])
    ax.set_ylabel("Remainder |R3| & ANOVA Bound")
    ax.set_title("A. Higher-Order Remainder vs. ANOVA Bound by Regime")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.8)

    ax = axes[1]
    kl_rows = [r for r in trunc_rows if "|kl=" in str(r["regime"])]
    kl_by_reg: dict[str, list[tuple[float, float, float]]] = {}
    for r in kl_rows:
        r_base, kl_part = str(r["regime"]).split("|kl=")
        kl_by_reg.setdefault(r_base, []).append((float(kl_part), float(r["mean_abs_r3"]), float(r["mean_anova_bound"])))
    for rk, pts in kl_by_reg.items():
        pts.sort()
        ks = [p[0] for p in pts]
        ax.plot(ks, [p[1] for p in pts], marker="o", linewidth=1.8, label=f"{rk}: |R3|")
        ax.plot(ks, [p[2] for p in pts], marker="d", markersize=4, linestyle="--", linewidth=1.3, label=f"{rk}: bound")
    ax.set_xlabel("Team KL Budget")
    ax.set_ylabel("Magnitude")
    ax.set_title("B. Truncation Remainder & Bound vs. Team KL")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.4, ncol=2)

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig5_higher_order_truncation")
    manifest.append({"figure": "fig5_higher_order_truncation", "pdf": "figures/fig5_higher_order_truncation.pdf", "png": "figures/fig5_higher_order_truncation.png"})

    # ---- Figure 6: Team-Size (N=2..64) & KL Scaling ----
    scaling_rows = results.get("scaling", [])
    bench_rows = results.get("benchmarks", [])
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))
    ax = axes[0]
    sc_idx = {(r["kl_regime"], r["norm_mode"], int(r["agents"])): r for r in scaling_rows}
    ns_sc = sorted({int(r["agents"]) for r in scaling_rows})
    if ns_sc:
        xs = np.arange(len(ns_sc))
        regime_styles = [
            ("fixed_team", "unit_var", "o", "-", "#0072B2", "Fixed team KL (α=0, unit var)"),
            ("sqrt_n", "unit_var", "s", "-", "#E69F00", "Sqrt-N KL (α=0.5, unit var)"),
            ("mean_agent", "unit_var", "^", "-", "#D55E00", "Fixed mean-agent KL (α=1, unit var)"),
            ("fixed_team", "coeff", "o", "--", "#56B4E9", "Fixed team KL (α=0, coeff norm)"),
            ("mean_agent", "coeff", "^", "--", "#CC79A7", "Fixed mean-agent KL (α=1, coeff norm)"),
        ]
        for kr, nm, mk, ls, col, lbl in regime_styles:
            pts = [sc_idx[(kr, nm, n)] for n in ns_sc if (kr, nm, n) in sc_idx]
            if len(pts) != len(ns_sc):
                continue
            vals = [p["cov_pp_rmse"] for p in pts]
            if pts[0].get("cov_pp_rmse_ci_lo") is not None:
                yerr = _yerr_bounds(pts, "cov_pp_rmse", "cov_pp_rmse_ci_lo", "cov_pp_rmse_ci_hi")
                ax.errorbar(xs, vals, yerr=yerr, marker=mk, linestyle=ls, linewidth=1.8, capsize=2.5, color=col, label=lbl)
            else:
                ax.plot(xs, vals, marker=mk, linestyle=ls, linewidth=1.8, color=col, label=lbl)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(n) for n in ns_sc])
    ax.set_xlabel("Team Size N")
    ax.set_ylabel("Cov-Aware PP RMSE")
    ax.set_title("A. Team-Size Scaling Across KL Regimes & Normalization")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.6)

    ax = axes[1]
    if bench_rows:
        # Plot median compute ms at B=4096 (or max available B <= 4096) across N
        avail_bs = sorted({int(r["samples"]) for r in bench_rows})
        target_b = 4096 if 4096 in avail_bs else avail_bs[-1]
        b_sub = sorted([r for r in bench_rows if int(r["samples"]) == target_b], key=lambda r: int(r["agents"]))
        xn = np.arange(len(b_sub))
        for col_k, lbl, mk, clr in [
            ("g1_ms", "G1 only", "o", "#0072B2"),
            ("g2_ms", "G1 + G2 prefix", "s", "#D55E00"),
            ("cov_shrink_ms", "+ Cov & Adaptive Shrinkage", "D", "#009E73"),
            ("crossfit_ms", "+ Two-fold Cross-fit", "^", "#1B9E77"),
            ("norm_unit_var_ms", "Exact Unit-Var Norm.", "v", "#8C564B"),
        ]:
            ax.plot(xn, [float(r[col_k]) for r in b_sub], marker=mk, linewidth=1.8, color=clr, label=lbl)
        ax.set_xticks(xn)
        ax.set_xticklabels([str(r["agents"]) for r in b_sub])
        ax.set_xlabel(f"Team Size N (batch B={target_b})")
        ax.set_ylabel("Median Wall-Clock Time (ms)")
        ax.set_title("B. Computational Overhead Scaling with Team Size N")
        ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.6)
    elif ns_sc:
        pts_ma = [sc_idx[("mean_agent", "unit_var", n)] for n in ns_sc if ("mean_agent", "unit_var", n) in sc_idx]
        if pts_ma:
            ax.plot(np.arange(len(pts_ma)), [p["mean_ess_fraction"] for p in pts_ma], marker="o", linewidth=1.8)
            ax.set_title("B. Joint-IS Effective Sample Size Fraction")

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig6_team_size_kl_scaling")
    manifest.append({"figure": "fig6_team_size_kl_scaling", "pdf": "figures/fig6_team_size_kl_scaling.pdf", "png": "figures/fig6_team_size_kl_scaling.png"})

    return manifest
