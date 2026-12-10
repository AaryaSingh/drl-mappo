"""Publication-quality PDF and PNG figure generation for Phase 0 and Phase 0.5."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import TrialTable

_PALETTE = {
    "g1": "#0072B2",
    "g2": "#D55E00",
    "joint_is": "#009E73",
    "oracle_g1": "#56B4E9",
    "oracle_g2": "#E69F00",
    "shrink_025": "#8C564B",
    "shrink_050": "#CC79A7",
    "shrink_075": "#E69F00",
    "adaptive_eb": "#009E73",
    "adaptive_learned": "#1B9E77",
    "oracle_fitted": "#333333",
    "neutral": "#4D4D4D",
}


def _configure_mpl() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 150,
        "savefig.dpi": 300,
    })


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, bbox_inches="tight", dpi=300)
        paths.append(p)
    plt.close(fig)
    return paths


def _index_rows(rows: list[dict[str, Any]], key_fields: tuple[str, ...]) -> dict[tuple[Any, ...], dict[str, Any]]:
    return {tuple(r[k] for k in key_fields): r for r in rows}


def _yerr_bounds(rows: list[dict[str, Any]], val_key: str, lo_key: str, hi_key: str, scale: float = 1.0) -> list[list[float]]:
    lo_err, hi_err = [], []
    for r in rows:
        v = r[val_key] * scale
        lo = v if r[lo_key] is None else r[lo_key] * scale
        hi = v if r[hi_key] is None else r[hi_key] * scale
        lo_err.append(max(0.0, v - lo))
        hi_err.append(max(0.0, hi - v))
    return [lo_err, hi_err]


def generate_figures(
    stratified_rows: list[dict[str, Any]],
    paired_rows: list[dict[str, Any]],
    cell_rows: list[dict[str, Any]],
    trials: TrialTable,
    fig_dir: Path,
    heldout_paired: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    """Generate publication-quality PDF and PNG figures for Phase 0."""
    _configure_mpl()
    s_idx = _index_rows(stratified_rows, ("stratum", "value", "method"))
    p_idx = _index_rows(paired_rows, ("stratum", "value", "comparison"))
    h_idx = _index_rows(heldout_paired, ("fit_scope", "stratum", "value", "comparison")) if heldout_paired else {}
    manifest: list[dict[str, str]] = []

    ns = sorted({int(r["value"]) for r in stratified_rows if r["stratum"] == "agents"})
    coups = sorted({float(r["value"]) for r in stratified_rows if r["stratum"] == "coupling"})
    kls = [str(k) for k in sorted({float(r["value"]) for r in stratified_rows if r["stratum"] == "kl_target"})]
    topos = sorted({str(r["value"]) for r in stratified_rows if r["stratum"] == "topology"})
    dirs = sorted({str(r["value"]) for r in stratified_rows if r["stratum"] == "direction"})

    palette_c = ["#0072B2", "#E69F00", "#D55E00", "#CC79A7"]
    markers_c = ["o", "s", "^", "D"]

    # ---- Figure 1: Exact Oracle Approximation vs Finite-Sample Error Decomposition ----
    regime_candidates = [
        ("additive (c=0,t=0)", "Additive\n(c=0, t=0)"),
        ("pairwise (c>0,t=0)", "Pairwise\n(c>0, t=0)"),
        ("threeway_n>=4 (t>0,N>=4)", "Three-way\n(t=1, N>=4)"),
    ]
    regimes = [(rk, lbl) for rk, lbl in regime_candidates if ("regime", rk, "g1") in s_idx]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3), gridspec_kw={"width_ratios": [1.15, 1.0]})
    ax = axes[0]
    if regimes:
        x = np.arange(len(regimes))
        width = 0.25
        for offset, m, label in [(-width, "g1", "G1"), (0.0, "g2", "G2"), (width, "joint_is", "Joint IS")]:
            rows_m = [s_idx[("regime", rk, m)] for rk, _ in regimes]
            tot = [r["rmse"] for r in rows_m]
            ora = [r["oracle_rmse"] for r in rows_m]
            yerr = _yerr_bounds(rows_m, "rmse", "rmse_ci_lo", "rmse_ci_hi")
            ax.bar(x + offset, tot, width=width * 0.9, color=_PALETTE[m], alpha=0.88, label=f"{label} total RMSE")
            ax.errorbar(x + offset, tot, yerr=yerr, fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.5)
            ax.bar(x + offset, ora, width=width * 0.9, color="none", edgecolor="#111111", hatch="///", linewidth=0.6)
            for xi, r, t_val in zip(x + offset, rows_m, tot):
                hi_y = t_val + (0.0 if r["rmse_ci_hi"] is None else max(0.0, r["rmse_ci_hi"] - t_val))
                ax.text(xi, hi_y + 0.0018, f"{t_val:.3f}", ha="center", va="bottom", fontsize=7.0)
        ax.bar([0], [0], color="white", edgecolor="#111111", hatch="///", label="Hatched: exact oracle RMSE")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in regimes])
        ymax = max((s_idx[("regime", rk, "g1")]["rmse_ci_hi"] or s_idx[("regime", rk, "g1")]["rmse"]) for rk, _ in regimes)
        ax.set_ylim(0, max(ymax * 1.22, 0.02))
    ax.set_ylabel("RMSE (return-gain units)")
    ax.set_title("A. Total vs. Exact Oracle Error Across Game Families")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper left")

    ax = axes[1]
    xk = np.arange(len(kls))
    for m, label, marker in [("g1", "G1 total", "o"), ("g2", "G2 total", "s"), ("joint_is", "Joint IS total", "^")]:
        rows_m = [s_idx[("kl_target", k, m)] for k in kls]
        vals = [r["rmse"] for r in rows_m]
        yerr = _yerr_bounds(rows_m, "rmse", "rmse_ci_lo", "rmse_ci_hi")
        ax.errorbar(xk, vals, yerr=yerr, marker=marker, linewidth=2.0, capsize=3, color=_PALETTE[m], label=label)
    for m, label, ls in [("oracle_g1", "Oracle G1 approx.", "--"), ("oracle_g2", "Oracle G2 approx.", ":")]:
        vals = [s_idx[("kl_target", k, m)]["rmse"] for k in kls]
        ax.plot(xk, vals, linestyle=ls, marker="d", markersize=4.5, linewidth=1.6, color=_PALETTE[m], label=label)
    ax.set_xticks(xk)
    ax.set_xticklabels([f"KL = {k}" for k in kls])
    ax.set_ylabel("RMSE (all games)")
    ax.set_title("B. Total & Approximation Error vs. Team KL Budget")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper left")

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig1_error_decomposition")
    manifest.append({
        "figure": "fig1_error_decomposition",
        "title": "Oracle Approximation vs. Finite-Sample Error Decomposition",
    })

    # ---- Figure 2: Team Size x Coupling Crossover & Exploratory Cell Losses ----
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4), gridspec_kw={"width_ratios": [1.1, 1.0]})
    xn = np.arange(len(ns))
    ax = axes[0]
    offsets_c = np.linspace(-0.14, 0.14, len(coups)) if len(coups) > 1 else [0.0]
    for idx_c, c_val in enumerate(coups):
        rows_c = [p_idx[("agents_x_coupling", f"N={n},c={c_val}", "g2_vs_g1")] for n in ns if ("agents_x_coupling", f"N={n},c={c_val}", "g2_vs_g1") in p_idx]
        xs = np.array([i for i, n in enumerate(ns) if ("agents_x_coupling", f"N={n},c={c_val}", "g2_vs_g1") in p_idx], dtype=np.float64)
        diffs = [r["d_rmse"] for r in rows_c]
        yerr = _yerr_bounds(rows_c, "d_rmse", "d_rmse_ci_lo", "d_rmse_ci_hi")
        ax.errorbar(xs + offsets_c[idx_c], diffs, yerr=yerr, marker=markers_c[idx_c % len(markers_c)],
                    linewidth=1.8, capsize=3, color=palette_c[idx_c % len(palette_c)], label=f"c = {c_val}")
    ax.axhline(0.0, color="#111111", linewidth=1.1, linestyle="--")
    ymin, ymax = ax.get_ylim()
    pad_top = max(ymax * 1.4, 0.015)
    ax.set_ylim(ymin, pad_top)
    ax.axhspan(0.0, pad_top, color="#D55E00", alpha=0.06)
    ax.text(0.98, 0.97, "Above 0: G2 higher RMSE", transform=ax.transAxes, ha="right", va="top", fontsize=8, color="#8B0000")
    ax.text(0.98, 0.03, "Below 0: G2 lower RMSE", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="#006400")
    ax.set_xticks(xn)
    ax.set_xticklabels([f"N = {n}" for n in ns])
    ax.set_xlim(-0.4, max(len(ns) - 0.6, 0.4))
    ax.set_ylabel("RMSE(G2) - RMSE(G1)")
    ax.set_title("A. Paired RMSE Difference (95% Cluster Bootstrap CI)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="lower right", bbox_to_anchor=(0.98, 0.12))

    ax = axes[1]
    mat = np.zeros((len(ns), len(coups)), dtype=np.float64)
    labels_txt = [["" for _ in coups] for _ in ns]
    for i, n in enumerate(ns):
        for j, c_val in enumerate(coups):
            sub = [r for r in cell_rows if r["agents"] == n and r["coupling"] == c_val]
            if sub:
                worse = sum(1 for r in sub if r["g2_worse_rmse"])
                mean_dmae = float(np.mean([r["d_mae_g2_g1"] for r in sub]))
                mat[i, j] = 100.0 * worse / len(sub)
                labels_txt[i][j] = f"{worse}/{len(sub)}\n({mean_dmae:+.4f})"
    im = ax.imshow(mat, cmap="RdYlGn_r", vmin=0.0, vmax=100.0, aspect="auto")
    for i in range(len(ns)):
        for j in range(len(coups)):
            color = "white" if mat[i, j] > 65 or mat[i, j] < 15 else "black"
            ax.text(j, i, labels_txt[i][j], ha="center", va="center", fontsize=8.0, color=color, fontweight="bold")
    ax.set_xticks(range(len(coups)))
    ax.set_xticklabels([f"c = {c}" for c in coups])
    ax.set_yticks(range(len(ns)))
    ax.set_yticklabels([f"N = {n}" for n in ns])
    ax.set_title("B. Exploratory Cells: G2 RMSE > G1 RMSE (Count & Mean d_MAE)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("% of cells where G2 > G1 RMSE")

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig2_team_size_coupling_crossover")
    manifest.append({
        "figure": "fig2_team_size_coupling_crossover",
        "title": "Team-Size and Coupling Crossover: Paired RMSE Differences and Exploratory Cell Counts",
    })

    # ---- Figure 3: Decision Error Rates (FAR & FRR) with Candidate Support Counts ----
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))
    ax = axes[0]
    w_bar = 0.16
    bar_specs = [
        (-2.0 * w_bar, "g1", "G1 FAR"),
        (-1.0 * w_bar, "g2", "G2 FAR"),
        (0.0 * w_bar, "joint_is", "Joint IS FAR"),
        (1.0 * w_bar, "oracle_g1", "Oracle G1 FAR"),
        (2.0 * w_bar, "oracle_g2", "Oracle G2 FAR"),
    ]
    for offset, m, lbl in bar_specs:
        rows_m = [s_idx[("agents", str(n), m)] for n in ns]
        if any(r["far"] is None for r in rows_m):
            continue
        vals = [100.0 * r["far"] for r in rows_m]
        yerr = _yerr_bounds(rows_m, "far", "far_ci_lo", "far_ci_hi", scale=100.0)
        ax.bar(xn + offset, vals, width=w_bar * 0.9, color=_PALETTE[m], label=lbl)
        ax.errorbar(xn + offset, vals, yerr=yerr, fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.0)
    ax.set_xticks(xn)
    ax.set_xticklabels([f"N = {n}\n({s_idx[('agents', str(n), 'g1')]['harmful_candidates']} harm cands)" for n in ns])
    ax.set_ylabel("False Acceptance Rate (%)")
    ax.set_title("A. False Acceptance Rate (Harmful Candidates Accepted)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper left")

    ax = axes[1]
    dir_specs = []
    for d_val in dirs:
        g1_r = s_idx[("direction", d_val, "g1")]
        if g1_r["far"] is not None:
            hc, hb = g1_r["harmful_candidates"], g1_r["harmful_batches"]
            flag = "\n[LOW SUPPORT]" if g1_r["far_low_support"] else ""
            dir_specs.append((d_val, "far", f"{d_val.title()} FAR\n({hc} cands / {hb} batches){flag}"))
        if g1_r["frr"] is not None and d_val == "random":
            bc, bb = g1_r["beneficial_candidates"], g1_r["beneficial_batches"]
            dir_specs.append((d_val, "frr", f"{d_val.title()} FRR\n({bc} cands / {bb} batches)"))
    if dir_specs:
        xg = np.arange(len(dir_specs))
        w_d = 0.25
        max_top = 100.0
        for offset, m, lbl in [(-w_d, "g1", "G1"), (0.0, "g2", "G2"), (w_d, "oracle_g2", "Oracle G2")]:
            rows_d = [s_idx[("direction", dv, m)] for dv, _, _ in dir_specs]
            vals = [100.0 * r[met] for r, (_, met, _) in zip(rows_d, dir_specs)]
            lo_err = [max(0.0, 100.0 * (r[met] - (r[met] if r[met + "_ci_lo"] is None else r[met + "_ci_lo"]))) for r, (_, met, _) in zip(rows_d, dir_specs)]
            hi_err = [max(0.0, 100.0 * ((r[met] if r[met + "_ci_hi"] is None else r[met + "_ci_hi"]) - r[met])) for r, (_, met, _) in zip(rows_d, dir_specs)]
            ax.bar(xg + offset, vals, width=w_d * 0.9, color=_PALETTE[m], label=lbl)
            ax.errorbar(xg + offset, vals, yerr=[lo_err, hi_err], fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.5)
            for xi, v, h in zip(xg + offset, vals, hi_err):
                max_top = max(max_top, v + h)
                ax.text(xi, v + h + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0)
        ax.set_xticks(xg)
        ax.set_xticklabels([lbl for _, _, lbl in dir_specs], fontsize=7.8)
        ax.set_ylim(0, max(118.0, max_top * 1.15))
    ax.set_ylabel("Error Rate (%)")
    ax.set_title("B. Decision Error Rates by Direction & Candidate Support")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper right")

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig3_decision_error_rates")
    manifest.append({
        "figure": "fig3_decision_error_rates",
        "title": "False Acceptance and False Rejection Rates Across Team Size and Direction",
    })

    # ---- Figure 4: Matched-KL Out-of-Sample Utility & Pairwise SNR ----
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))
    ax = axes[0]
    snr_vals = []
    for idx_c, c_val in enumerate(coups):
        pts = []
        for n in ns:
            key = ("agents_x_coupling", f"N={n},c={c_val}", "g2_vs_g1")
            if key in p_idx and p_idx[key]["pair_snr"] is not None and p_idx[key]["within_cell_partial_r_pair"] is not None:
                pts.append((n, p_idx[key]["pair_snr"], p_idx[key]["within_cell_partial_r_pair"]))
                snr_vals.append(p_idx[key]["pair_snr"])
        if pts:
            snrs = [pt[1] for pt in pts]
            part_r = [pt[2] for pt in pts]
            col = palette_c[idx_c % len(palette_c)]
            mk = markers_c[idx_c % len(markers_c)]
            ax.scatter(snrs, part_r, s=65, color=col, marker=mk, label=f"c = {c_val}", zorder=3)
            ax.plot(snrs, part_r, color=col, alpha=0.5, linewidth=1.2)
            for n_val, snr_v, r_v in pts:
                if c_val > 0 or n_val in (ns[0], ns[-1]):
                    ax.annotate(f"N={n_val}", (snr_v, r_v), textcoords="offset points", xytext=(5, 4), fontsize=7.2)
    ax.axhline(0.0, color="#111111", linestyle="--", linewidth=1.0)
    ax.set_xscale("symlog", linthresh=0.5)
    max_snr = max(snr_vals + [1.0])
    ax.set_xlim(-0.08, max_snr * 1.35)
    ax.set_xticks([0, 0.5, 1, 2, 5, 10, 20])
    ax.set_xticklabels(["0", "0.5", "1", "2", "5", "10", "20"])
    ax.set_xlabel("Pairwise SNR: RMS(oracle_pair) / RMS(pair - oracle_pair)")
    ax.set_ylabel("Exploratory Partial Corr. r(true_gain, pair | G1, cell)")
    ax.set_title("A. Exploratory Within-Cell Signal vs. Pairwise SNR")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="lower right")

    ax = axes[1]
    # Show candidate-grouped held-out M2 vs M1 d_RMSE across regimes & team sizes when available
    ho_items = []
    if h_idx:
        candidates_ho = [
            (("within_stratum", "regime", "additive (c=0,t=0)", "m2_vs_m1"), "Additive\n(c=0,t=0)"),
            (("within_stratum", "regime", "pairwise (c>0,t=0)", "m2_vs_m1"), "Pairwise\n(c>0,t=0)"),
            (("within_stratum", "regime", "threeway_n>=4 (t>0,N>=4)", "m2_vs_m1"), "Three-way\n(N>=4)"),
            (("within_stratum", "agents", "2", "m2_vs_m1"), "N = 2"),
            (("within_stratum", "agents", "4", "m2_vs_m1"), "N = 4"),
            (("within_stratum", "agents", "8", "m2_vs_m1"), "N = 8"),
            (("within_stratum", "agents", "16", "m2_vs_m1"), "N = 16"),
        ]
        ho_items = [(h_idx[k], lbl) for k, lbl in candidates_ho if k in h_idx]
    if ho_items:
        xh = np.arange(len(ho_items))
        rows_ho = [r for r, _ in ho_items]
        vals_ho = [r["d_rmse"] for r in rows_ho]
        yerr_ho = _yerr_bounds(rows_ho, "d_rmse", "d_rmse_ci_lo", "d_rmse_ci_hi")
        colors_ho = ["#D55E00" if v > 0 else "#009E73" for v in vals_ho]
        ax.bar(xh, vals_ho, width=0.55, color=colors_ho, alpha=0.88)
        ax.errorbar(xh, vals_ho, yerr=yerr_ho, fmt="none", ecolor="#222222", elinewidth=1.0, capsize=3)
        ax.axhline(0.0, color="#111111", linestyle="--", linewidth=1.0)
        ax.set_xticks(xh)
        ax.set_xticklabels([lbl for _, lbl in ho_items], fontsize=7.8)
        ax.set_ylabel("Held-Out RMSE(M2) - RMSE(M1)")
        ax.set_title("B. Out-of-Sample M2 (G1+KL+pair) vs. M1 (G1+KL)")
    else:
        max_kl = max(float(k) for k in kls)
        max_c = max(coups)
        min_n = min(ns)
        high_mask = (trials.agents == min_n) & (trials.coupling == max_c) & (trials.kl_target == max_kl)
        if high_mask.any():
            ax.scatter(trials.true_gain[high_mask], trials.g1[high_mask] - trials.true_gain[high_mask], alpha=0.35, s=16, color=_PALETTE["g1"], label="G1 error")
            ax.scatter(trials.true_gain[high_mask], trials.g2[high_mask] - trials.true_gain[high_mask], alpha=0.45, s=16, color=_PALETTE["g2"], label="G2 error")
        ax.axhline(0.0, color="#111111", linestyle="--", linewidth=1.0)
        ax.set_xlabel("Exact True Gain")
        ax.set_ylabel("Estimation Error")
        ax.set_title("B. Error Scatter")
        ax.legend(frameon=True, facecolor="white", framealpha=0.9)

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig4_matched_kl_utility")
    manifest.append({
        "figure": "fig4_matched_kl_utility",
        "title": "Pairwise SNR and Candidate-Grouped Held-Out Predictive Comparison",
    })

    # ---- Figure 5: Topology Comparison & Three-Way Negative Control ----
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))
    ax = axes[0]
    topo_coups = [(tp, c_val) for tp in topos for c_val in coups if ("topology_x_coupling", f"{tp},c={c_val}", "g1") in s_idx]
    if topo_coups:
        xt = np.arange(len(topo_coups))
        w_t = 0.26
        for offset, m, lbl in [(-w_t, "g1", "G1"), (0.0, "g2", "G2"), (w_t, "joint_is", "Joint IS")]:
            rows_t = [s_idx[("topology_x_coupling", f"{tp},c={cv}", m)] for tp, cv in topo_coups]
            vals = [r["rmse"] for r in rows_t]
            yerr = _yerr_bounds(rows_t, "rmse", "rmse_ci_lo", "rmse_ci_hi")
            ax.bar(xt + offset, vals, width=w_t * 0.9, color=_PALETTE[m], label=lbl)
            ax.errorbar(xt + offset, vals, yerr=yerr, fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.0)
        if len(topos) > 1:
            ax.axvline(len(coups) - 0.5, color="#555555", linestyle="--", linewidth=1.0)
        ax.set_xticks(xt)
        ax.set_xticklabels([f"{tp}\nc={cv}" for tp, cv in topo_coups])
    ax.set_ylabel("RMSE")
    ax.set_title("A. Topology Across Coupling Strength")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper left")

    ax = axes[1]
    ctrl_candidates = [
        ("pairwise (c>0,t=0)", "Pairwise\n(t=0, c>0)"),
        ("threeway_n2 (t>0,N=2)", "Triple=1, N=2\n(0 triples)"),
        ("threeway_n>=4 (t>0,N>=4)", "Triple=1, N>=4\n(3-way active)"),
    ]
    ctrl_groups = [(rk, lbl) for rk, lbl in ctrl_candidates if ("regime", rk, "g1") in s_idx]
    if ctrl_groups:
        xc = np.arange(len(ctrl_groups))
        w_c = 0.20
        for offset, m, lbl in [(-1.5 * w_c, "g1", "G1"), (-0.5 * w_c, "g2", "G2"), (0.5 * w_c, "joint_is", "Joint IS"), (1.5 * w_c, "oracle_g2", "Oracle G2")]:
            rows_c = [s_idx[("regime", rk, m)] for rk, _ in ctrl_groups]
            vals = [r["rmse"] for r in rows_c]
            yerr = _yerr_bounds(rows_c, "rmse", "rmse_ci_lo", "rmse_ci_hi")
            ax.bar(xc + offset, vals, width=w_c * 0.9, color=_PALETTE[m], label=lbl)
            ax.errorbar(xc + offset, vals, yerr=yerr, fmt="none", ecolor="#222222", elinewidth=0.9, capsize=2.0)
            for xi, r, v in zip(xc + offset, rows_c, vals):
                hi_y = v + (0.0 if r["rmse_ci_hi"] is None else max(0.0, r["rmse_ci_hi"] - v))
                ax.text(xi, hi_y + 0.0015, f"{v:.3f}", ha="center", va="bottom", fontsize=6.8)
        ax.set_xticks(xc)
        ax.set_xticklabels([lbl for _, lbl in ctrl_groups])
        ymax = max((s_idx[("regime", rk, "g1")]["rmse_ci_hi"] or s_idx[("regime", rk, "g1")]["rmse"]) for rk, _ in ctrl_groups)
        ax.set_ylim(0, max(ymax * 1.22, 0.02))
    ax.set_ylabel("RMSE")
    ax.set_title("B. Three-Way Negative Control (Truncated G2 Residual)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper right")

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig5_topology_and_threeway_control")
    manifest.append({
        "figure": "fig5_topology_and_threeway_control",
        "title": "Interaction Topology and Three-Way Negative Control",
    })

    return manifest


def generate_phase05_figures(
    shrink_rows: list[dict[str, Any]],
    overshoot_rows: list[dict[str, Any]],
    fig_dir: Path,
) -> list[dict[str, str]]:
    """Generate PDF and PNG figures for Phase 0.5 shrinkage, sample sweep, N<=64 scaling, and overshoot."""
    _configure_mpl()
    sh_idx = _index_rows(shrink_rows, ("stratum", "value", "estimator"))
    manifest: list[dict[str, str]] = []

    est_styles = [
        ("g1", "G1 (lambda=0)", "#0072B2", "o", "-"),
        ("shrink_025", "lambda=0.25", "#8C564B", "v", "--"),
        ("shrink_050", "lambda=0.50", "#CC79A7", "s", "--"),
        ("shrink_075", "lambda=0.75", "#E69F00", "^", "--"),
        ("g2", "G2 (lambda=1)", "#D55E00", "D", "-"),
        ("adaptive_eb", "Adaptive EB (held-out)", "#009E73", "P", "-"),
        ("adaptive_learned", "Adaptive Gate (held-out)", "#7570B3", "*", "-."),
        ("oracle_fitted", "Oracle-fitted (ref)", "#222222", "X", ":"),
    ]

    # ---- Figure 6: Sample Size Sweep & Large-Team Scaling (N=2..64) ----
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))
    ax = axes[0]
    m_vals = sorted({int(r["value"]) for r in shrink_rows if r["stratum"] == "samples"})
    xm = np.arange(len(m_vals))
    if m_vals:
        for est, lbl, col, mk, ls in est_styles:
            if ("samples", str(m_vals[0]), est) not in sh_idx:
                continue
            rows_m = [sh_idx[("samples", str(mv), est)] for mv in m_vals]
            vals = [r["rmse"] for r in rows_m]
            yerr = _yerr_bounds(rows_m, "rmse", "rmse_ci_lo", "rmse_ci_hi")
            ax.errorbar(xm, vals, yerr=yerr, marker=mk, linestyle=ls, linewidth=1.6, capsize=2.5, color=col, label=lbl)
        ax.set_xticks(xm)
        ax.set_xticklabels([str(mv) for mv in m_vals])
    ax.set_xlabel("Monte Carlo Batch Size (M)")
    ax.set_ylabel("Held-Out RMSE")
    ax.set_title("A. Held-Out Shrinkage Performance vs. Sample Size")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.2, ncol=2, loc="upper right")

    ax = axes[1]
    n_vals = sorted({int(r["value"]) for r in shrink_rows if r["stratum"] == "agents"})
    xn = np.arange(len(n_vals))
    if n_vals:
        for est, lbl, col, mk, ls in [
            ("g1", "G1 (lambda=0)", "#0072B2", "o", "-"),
            ("shrink_050", "lambda=0.50", "#CC79A7", "s", "--"),
            ("g2", "G2 (lambda=1)", "#D55E00", "D", "-"),
            ("adaptive_eb", "Adaptive EB (held-out)", "#009E73", "P", "-"),
            ("adaptive_learned", "Adaptive Gate (held-out)", "#7570B3", "*", "-."),
            ("oracle_fitted", "Oracle-fitted (ref)", "#222222", "X", ":"),
        ]:
            if ("agents", str(n_vals[0]), est) not in sh_idx:
                continue
            rows_n = [sh_idx[("agents", str(nv), est)] for nv in n_vals]
            vals = [r["rmse"] for r in rows_n]
            yerr = _yerr_bounds(rows_n, "rmse", "rmse_ci_lo", "rmse_ci_hi")
            ax.errorbar(xn, vals, yerr=yerr, marker=mk, linestyle=ls, linewidth=1.6, capsize=2.5, color=col, label=lbl)
        ax.set_xticks(xn)
        ax.set_xticklabels([f"N={nv}" for nv in n_vals])
    ax.set_xlabel("Team Size (N, fixed team KL)")
    ax.set_ylabel("Held-Out RMSE")
    ax.set_title("B. Held-Out Scaling Across Team Size (N = 2 to 64)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.5, loc="upper right")

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig6_phase05_sample_and_team_scaling")
    manifest.append({
        "figure": "fig6_phase05_sample_and_team_scaling",
        "title": "Phase 0.5 Shrinkage Estimators Across Sample Size and Team Size (N=2..64)",
    })

    # ---- Figure 7: Held-Out Shrinkage Tradeoff & Gradient-Overshoot Replication ----
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4))
    ax = axes[0]
    slice_defs = [
        ("overall", "all", "Overall"),
        ("regime", "additive (c=0,t=0)", "Additive\n(c=0,t=0)"),
        ("regime", "pairwise (c>0,t=0)", "Pairwise\n(c>0,t=0)"),
        ("regime", "threeway_n>=4 (t>0,N>=4)", "Three-way\n(N>=4)"),
    ]
    if ("agents", "64", "g1") in sh_idx:
        slice_defs.append(("agents", "64", "N = 64"))
    slices = [(sn, sv, lbl) for sn, sv, lbl in slice_defs if (sn, sv, "g1") in sh_idx]
    xs = np.arange(len(slices))
    comp_ests = [
        ("shrink_025", "lambda=0.25", "#8C564B"),
        ("shrink_050", "lambda=0.50", "#CC79A7"),
        ("g2", "G2 (lambda=1)", "#D55E00"),
        ("adaptive_eb", "Adaptive EB", "#009E73"),
        ("adaptive_learned", "Adaptive Gate", "#7570B3"),
        ("oracle_fitted", "Oracle (ref)", "#333333"),
    ]
    w_s = 0.13
    for idx_e, (est, lbl, col) in enumerate(comp_ests):
        offset = (idx_e - 0.5 * (len(comp_ests) - 1)) * w_s
        rows_e = [sh_idx[(sn, sv, est)] for sn, sv, _ in slices]
        vals = [r["d_rmse_vs_g1"] for r in rows_e]
        yerr = _yerr_bounds(rows_e, "d_rmse_vs_g1", "d_rmse_vs_g1_ci_lo", "d_rmse_vs_g1_ci_hi")
        ax.bar(xs + offset, vals, width=w_s * 0.9, color=col, label=lbl)
        ax.errorbar(xs + offset, vals, yerr=yerr, fmt="none", ecolor="#222222", elinewidth=0.8, capsize=1.8)
    ax.axhline(0.0, color="#111111", linestyle="--", linewidth=1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, _, lbl in slices], fontsize=8.0)
    ax.set_ylabel("Held-Out RMSE - RMSE(G1)")
    ax.set_title("A. Held-Out Shrinkage Gain vs. G1 Across Regimes")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=7.2, loc="lower right")

    ax = axes[1]
    if overshoot_rows:
        ov_idx = {r["estimator"]: r for r in overshoot_rows}
        order_ests = [e for e in ("g1", "shrink_025", "shrink_050", "shrink_075", "g2", "adaptive_eb", "adaptive_learned", "oracle_fitted") if e in ov_idx]
        xo = np.arange(len(order_ests))
        vals_o = [100.0 * ov_idx[e]["far"] if ov_idx[e]["far"] is not None else 0.0 for e in order_ests]
        rows_o = [ov_idx[e] for e in order_ests]
        yerr_o = _yerr_bounds(rows_o, "far", "far_ci_lo", "far_ci_hi", scale=100.0) if all(r["far"] is not None for r in rows_o) else None
        cols_o = [_PALETTE.get(e, "#555555") for e in order_ests]
        cols_o = ["#7570B3" if e == "adaptive_learned" else c for e, c in zip(order_ests, cols_o)]
        ax.bar(xo, vals_o, width=0.6, color=cols_o)
        if yerr_o is not None:
            ax.errorbar(xo, vals_o, yerr=yerr_o, fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.5)
        for xi, v in zip(xo, vals_o):
            ax.text(xi, v + 2.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.2)
        n_hc = ov_idx[order_ests[0]]["harmful_candidates"]
        n_hb = ov_idx[order_ests[0]]["harmful_batches"]
        ax.set_xticks(xo)
        ax.set_xticklabels(["G1", "0.25", "0.50", "0.75", "G2", "EB", "Gate", "Oracle"], fontsize=8.0)
        ax.set_ylim(0, max(115.0, max(vals_o) * 1.18))
        ax.set_title(f"B. Gradient-Overshoot Replication FAR ({n_hc} cands / {n_hb} batches)")
    ax.set_ylabel("False Acceptance Rate (%)")

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig7_phase05_shrinkage_and_overshoot")
    manifest.append({
        "figure": "fig7_phase05_shrinkage_and_overshoot",
        "title": "Phase 0.5 Shrinkage Regime Tradeoff and Gradient-Overshoot Replication",
    })

    return manifest
