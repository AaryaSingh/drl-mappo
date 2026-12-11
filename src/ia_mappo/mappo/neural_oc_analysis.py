"""Analysis & candidate-selection headroom report for PR #5.1 Neural OC-MAPPO."""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any

import numpy as np


def _bootstrap_mean_ci(vals: np.ndarray, *, n_boot: int = 400, seed: int = 0) -> tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    mean_v = float(np.mean(arr))
    if arr.size < 2:
        return mean_v, mean_v, mean_v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return mean_v, float(lo), float(hi)


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    if np.sum(mask) < 3:
        return float("nan")
    aa = a[mask] - np.mean(a[mask])
    bb = b[mask] - np.mean(b[mask])
    denom = float(np.linalg.norm(aa) * np.linalg.norm(bb))
    if denom <= 1e-18:
        return float("nan")
    return float(np.dot(aa, bb) / denom)


def _safe_rmse(pred: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    mask = np.isfinite(pred) & np.isfinite(target)
    if np.sum(mask) == 0:
        return float("nan"), float("nan")
    diff = pred[mask] - target[mask]
    return float(np.mean(diff)), float(np.sqrt(np.mean(diff * diff)))


def analyze_neural_oc_results(
    checkpoint_rows: list[dict[str, Any]],
    output_dir: Path,
) -> dict[str, Any]:
    """Summarize scaling, optimism corrections, and unbiased C1->C2 selection headroom."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if not checkpoint_rows:
        summary = {"n_checkpoints": 0, "scaling": [], "optimism_comparison": {}, "headroom": []}
        (output_dir / "neural_oc_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        (output_dir / "neural_oc_report.md").write_text("# PR #5.1 Neural OC-MAPPO Report\n\nNo checkpoints.\n")
        return summary

    # 1. Scaling summary by run_id (at final epoch for optimism, plus gradient cov at epoch 0)
    by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in checkpoint_rows:
        by_run[str(row["run_id"])].append(row)

    scaling_rows: list[dict[str, Any]] = []
    for run_id, rows in by_run.items():
        fin = [r for r in rows if int(r["is_final_epoch"]) == 1]
        ep0 = [r for r in rows if int(r["actor_epoch"]) == 0]
        r0 = rows[0]
        opt_gae_m, opt_gae_lo, opt_gae_hi = _bootstrap_mean_ci(
            np.array([float(r["empirical_optimism_gae"]) for r in fin])
        )
        opt_mc_m, opt_mc_lo, opt_mc_hi = _bootstrap_mean_ci(
            np.array([float(r["empirical_optimism_mc"]) for r in fin])
        )
        g_trace_m, _, _ = _bootstrap_mean_ci(np.array([float(r["grad_noise_trace"]) for r in ep0]))
        cross_cov_m, _, _ = _bootstrap_mean_ci(np.array([float(r["cross_agent_grad_cov"]) for r in ep0]))
        cross_ratio_m, _, _ = _bootstrap_mean_ci(np.array([float(r["cross_agent_cov_ratio"]) for r in ep0]))
        adam_tr_m, _, _ = _bootstrap_mean_ci(np.array([float(r["adam_precond_trace"]) for r in ep0]))
        wall_ms_m = float(np.nanmean([float(r["grad_cov_wall_ms"]) for r in ep0]))
        mem_mb_vals = [float(r["grad_cov_peak_mem_mb"]) for r in ep0 if np.isfinite(float(r["grad_cov_peak_mem_mb"]))]
        mem_mb_m = float(np.mean(mem_mb_vals)) if mem_mb_vals else float("nan")

        scaling_rows.append({
            "run_id": run_id,
            "regime": str(r0["regime"]),
            "actor_arch": str(r0["actor_arch"]),
            "width": int(r0["width"]),
            "share_actor_params": int(r0["share_actor_params"]),
            "actor_param_count": int(r0["actor_param_count"]),
            "num_envs": int(r0["num_envs"]),
            "num_agents": int(r0["num_agents"]),
            "update_epochs": int(r0["update_epochs"]),
            "lr": float(r0["lr"]),
            "final_opt_gae_mean": opt_gae_m,
            "final_opt_gae_ci95": [opt_gae_lo, opt_gae_hi],
            "final_opt_mc_mean": opt_mc_m,
            "final_opt_mc_ci95": [opt_mc_lo, opt_mc_hi],
            "grad_noise_trace": g_trace_m,
            "cross_agent_grad_cov": cross_cov_m,
            "cross_agent_cov_ratio": cross_ratio_m,
            "adam_precond_trace": adam_tr_m,
            "grad_cov_wall_ms": wall_ms_m,
            "grad_cov_peak_mem_mb": mem_mb_m,
        })

    # 2. Optimism estimator accuracy across ep_idx > 0
    pos = [r for r in checkpoint_rows if int(r["actor_epoch"]) > 0]
    emp_gae = np.array([float(r["empirical_optimism_gae"]) for r in pos])
    emp_mc = np.array([float(r["empirical_optimism_mc"]) for r in pos])
    logo_ref = np.array([float(r["logo_optimism_ref"]) for r in pos])

    optimism_cmp: dict[str, Any] = {}
    for key in ("opt_sgd_heuristic", "opt_adam_precond", "opt_adam_influence"):
        pred = np.array([float(r[key]) for r in pos])
        b_gae, r_gae = _safe_rmse(pred, emp_gae)
        b_mc, r_mc = _safe_rmse(pred, emp_mc)
        b_logo, r_logo = _safe_rmse(pred, logo_ref)
        optimism_cmp[key] = {
            "vs_emp_gae": {"bias": b_gae, "rmse": r_gae, "corr": _safe_corr(pred, emp_gae)},
            "vs_emp_mc": {"bias": b_mc, "rmse": r_mc, "corr": _safe_corr(pred, emp_mc)},
            "vs_logo_ref": {"bias": b_logo, "rmse": r_logo, "corr": _safe_corr(pred, logo_ref)},
        }

    # 3. Candidate-selection headroom (C1 oracle -> C2 unbiased evaluation)
    by_update: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in checkpoint_rows:
        by_update[(str(row["run_id"]), int(row["seed"]), int(row["update_step"]))].append(row)

    selectors = (
        ("final_epoch", None),
        ("uncorrected_g1", "score_uncorr"),
        ("heldout_gae_g1", "score_ho_gae"),
        ("heldout_mc_g1", "score_ho_mc"),
        ("oc_sgd_heuristic", "score_oc_sgd_heuristic"),
        ("oc_adam_precond", "score_oc_adam_precond"),
        ("oc_adam_influence", "score_oc_adam_influence"),
    )

    headroom_by_run: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (run_id, seed_val, u_step), grp in by_update.items():
        grp_s = sorted(grp, key=lambda x: int(x["actor_epoch"]))
        c1_vals = np.array([float(x["eval_delta_j_c1"]) for x in grp_s])
        c2_vals = np.array([float(x["eval_delta_j_c2"]) for x in grp_s])
        e_final_idx = len(grp_s) - 1
        e_oracle_c1_idx = int(np.argmax(c1_vals))
        e_oracle_c2_idx = int(np.argmax(c2_vals))

        rec: dict[str, Any] = {
            "seed": seed_val,
            "update_step": u_step,
            "final_suboptimal_c1": int(e_oracle_c1_idx != e_final_idx),
            "earlier_beats_final_c2": int(c2_vals[e_oracle_c1_idx] > c2_vals[e_final_idx]),
            "oracle_c2_at_c1": float(c2_vals[e_oracle_c1_idx]),
            "oracle_c2_raw": float(c2_vals[e_oracle_c2_idx]),
            "oracle_c1_raw": float(c1_vals[e_oracle_c1_idx]),
            "winners_curse_gap": float(c1_vals[e_oracle_c1_idx] - c2_vals[e_oracle_c1_idx]),
            "final_c2": float(c2_vals[e_final_idx]),
            "headroom_c2": float(c2_vals[e_oracle_c1_idx] - c2_vals[e_final_idx]),
            "within_corr_ho_gae_c2": _safe_corr(np.array([float(x["score_ho_gae"]) for x in grp_s]), c2_vals),
            "within_corr_ho_mc_c2": _safe_corr(np.array([float(x["score_ho_mc"]) for x in grp_s]), c2_vals),
        }
        for sel_name, col in selectors:
            if col is None:
                sel_idx = e_final_idx
            else:
                sc = np.array([float(x[col]) for x in grp_s])
                if not np.any(np.isfinite(sc)):
                    sel_idx = e_final_idx
                else:
                    sc_clean = np.where(np.isfinite(sc), sc, -np.inf)
                    sel_idx = int(np.argmax(sc_clean))
            rec[f"{sel_name}_c2"] = float(c2_vals[sel_idx])
            rec[f"{sel_name}_regret_c2"] = float(c2_vals[e_oracle_c1_idx] - c2_vals[sel_idx])
            rec[f"{sel_name}_gain_vs_final_c2"] = float(c2_vals[sel_idx] - c2_vals[e_final_idx])
        headroom_by_run[run_id].append(rec)

    headroom_summary: list[dict[str, Any]] = []
    for run_id, recs in headroom_by_run.items():
        hr_m, hr_lo, hr_hi = _bootstrap_mean_ci(np.array([r["headroom_c2"] for r in recs]))
        wc_m, wc_lo, wc_hi = _bootstrap_mean_ci(np.array([r["winners_curse_gap"] for r in recs]))
        corr_gae = np.array([r["within_corr_ho_gae_c2"] for r in recs], dtype=np.float64)
        corr_mc = np.array([r["within_corr_ho_mc_c2"] for r in recs], dtype=np.float64)
        # Incremental partial corr of ho_gae_g1 vs eval_delta_j_c2 controlling for (actor_epoch, kl, update_step)
        r_run = [r for r in by_run[run_id] if int(r["actor_epoch"]) > 0]
        partial_r = float("nan")
        if len(r_run) >= 6:
            X_ctrl = np.column_stack([
                np.ones(len(r_run)),
                np.array([float(r["actor_epoch"]) for r in r_run]),
                np.array([float(r["train_reverse_kl"]) for r in r_run]),
                np.array([float(r["update_step"]) for r in r_run]),
            ])
            g_ho = np.array([float(r["score_ho_gae"]) for r in r_run])
            y_c2 = np.array([float(r["eval_delta_j_c2"]) for r in r_run])
            fin_p = np.all(np.isfinite(X_ctrl), axis=1) & np.isfinite(g_ho) & np.isfinite(y_c2)
            if np.sum(fin_p) >= 6:
                Xc, gc, yc = X_ctrl[fin_p], g_ho[fin_p], y_c2[fin_p]
                res_g = gc - Xc @ np.linalg.lstsq(Xc, gc, rcond=None)[0]
                res_y = yc - Xc @ np.linalg.lstsq(Xc, yc, rcond=None)[0]
                partial_r = _safe_corr(res_g, res_y)
        row_out: dict[str, Any] = {
            "run_id": run_id,
            "n_updates": len(recs),
            "final_suboptimal_c1_rate": float(np.mean([r["final_suboptimal_c1"] for r in recs])),
            "earlier_beats_final_c2_rate": float(np.mean([r["earlier_beats_final_c2"] for r in recs])),
            "oracle_headroom_c2_mean": hr_m,
            "oracle_headroom_c2_ci95": [hr_lo, hr_hi],
            "winners_curse_c1_minus_c2_mean": wc_m,
            "winners_curse_c1_minus_c2_ci95": [wc_lo, wc_hi],
            "mean_within_corr_ho_gae_c2": float(np.nanmean(corr_gae)) if np.any(np.isfinite(corr_gae)) else float("nan"),
            "mean_within_corr_ho_mc_c2": float(np.nanmean(corr_mc)) if np.any(np.isfinite(corr_mc)) else float("nan"),
            "partial_corr_ho_gae_given_ep_kl_stage": partial_r,
            "selectors": {},
        }
        for sel_name, _ in selectors:
            c2_m, _, _ = _bootstrap_mean_ci(np.array([r[f"{sel_name}_c2"] for r in recs]))
            reg_m, reg_lo, reg_hi = _bootstrap_mean_ci(np.array([r[f"{sel_name}_regret_c2"] for r in recs]))
            gain_m, gain_lo, gain_hi = _bootstrap_mean_ci(np.array([r[f"{sel_name}_gain_vs_final_c2"] for r in recs]))
            rec_frac = float(gain_m / hr_m) if abs(hr_m) > 1e-12 else 0.0
            row_out["selectors"][sel_name] = {
                "mean_c2": c2_m,
                "regret_c2_mean": reg_m,
                "regret_c2_ci95": [reg_lo, reg_hi],
                "gain_vs_final_c2_mean": gain_m,
                "gain_vs_final_c2_ci95": [gain_lo, gain_hi],
                "headroom_recovery": rec_frac,
            }
        headroom_summary.append(row_out)

    summary = {
        "n_checkpoints": len(checkpoint_rows),
        "scaling": scaling_rows,
        "optimism_comparison": optimism_cmp,
        "headroom": headroom_summary,
    }
    (output_dir / "neural_oc_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    # Render concise Markdown report
    lines = [
        "# PR #5.1 Neural OC-MAPPO Report",
        "",
        f"- Checkpoints logged (including epoch 0): **{len(checkpoint_rows)}**",
        "",
        "## 1. Architecture, Gradient Covariance & Optimism Scaling",
        "",
        "| Run ID | Arch | Width | Shared | Params | Envs | Epochs | LR | Final Optimism (GAE) | Final Optimism (MC) | Grad Noise Trace | Cross-Agent Cov Ratio | Wall (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in scaling_rows:
        lines.append(
            f"| `{s['run_id']}` | `{s['actor_arch']}` | {s['width']} | {s['share_actor_params']} | "
            f"{s['actor_param_count']} | {s['num_envs']} | {s['update_epochs']} | {s['lr']:.4g} | "
            f"{s['final_opt_gae_mean']:+.5f} | {s['final_opt_mc_mean']:+.5f} | "
            f"{s['grad_noise_trace']:.4e} | {s['cross_agent_cov_ratio']:+.3f} | {s['grad_cov_wall_ms']:.1f} |"
        )

    lines.extend([
        "",
        "## 2. Optimism Correction Comparison (Epochs > 0)",
        "",
        "| Estimator | vs Emp GAE (Bias / RMSE / r) | vs Emp MC (Bias / RMSE / r) | vs LOGO Ref (Bias / RMSE / r) |",
        "|---|---|---|---|",
    ])
    for k, v in optimism_cmp.items():
        g = v["vs_emp_gae"]
        m = v["vs_emp_mc"]
        l = v["vs_logo_ref"]
        lines.append(
            f"| `{k}` | {g['bias']:+.5f} / {g['rmse']:.5f} / {g['corr']:+.3f} | "
            f"{m['bias']:+.5f} / {m['rmse']:.5f} / {m['corr']:+.3f} | "
            f"{l['bias']:+.5f} / {l['rmse']:.5f} / {l['corr']:+.3f} |"
        )

    lines.extend([
        "",
        "## 3. Unbiased Candidate-Selection Headroom (`Stream C1` Oracle -> `Stream C2` Eval)",
        "",
    ])
    for h in headroom_summary:
        lines.append(
            f"### `{h['run_id']}` (n={h['n_updates']}, final suboptimal C1={h['final_suboptimal_c1_rate']:.1%}, "
            f"earlier > final C2={h['earlier_beats_final_c2_rate']:.1%}, "
            f"oracle headroom C2={h['oracle_headroom_c2_mean']:+.5f})"
        )
        lines.append("")
        lines.append("| Selector | Mean ΔJ (C2) | Gain vs Final (C2) | Regret vs Oracle (C2) | Headroom Recovery |")
        lines.append("|---|---:|---:|---:|---:|")
        for sel_name, sv in h["selectors"].items():
            lines.append(
                f"| `{sel_name}` | {sv['mean_c2']:+.5f} | {sv['gain_vs_final_c2_mean']:+.5f} | "
                f"{sv['regret_c2_mean']:+.5f} | {sv['headroom_recovery']:+.1%} |"
            )
        lines.append("")

    (output_dir / "neural_oc_report.md").write_text("\n".join(lines) + "\n")
    return summary
