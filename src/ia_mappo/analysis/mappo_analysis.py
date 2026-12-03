"""Run-grouped predictive & calibration analysis for PR #4 passive MAPPO diagnostics."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .bootstrap import ci_bounds, make_bootstrap_weights, safe_div
from .data import write_csv
from .heldout import _auprc, _auroc, _calibration_line, _ece, _fit_logistic, _fit_ols, _predict_logistic, make_candidate_folds


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def _col_f(rows: list[dict[str, Any]], key: str, default: float = float("nan")) -> np.ndarray:
    out = np.empty(len(rows), dtype=np.float64)
    for i, r in enumerate(rows):
        v = r.get(key, "")
        out[i] = default if (v is None or v == "" or v == "None") else float(v)
    return out


def _col_s(rows: list[dict[str, Any]], key: str, default: str = "") -> np.ndarray:
    return np.array([str(r.get(key, default)) for r in rows], dtype=object)


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    sx = x[order]
    ranks = np.empty_like(sx, dtype=np.float64)
    i = 0
    n = sx.size
    while i < n:
        j = i + 1
        while j < n and sx[j] == sx[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    out = np.empty_like(ranks)
    out[order] = ranks
    return out


def _pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    if x.size < 3 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def _spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    if x.size < 3 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return None
    return _pearson(_rankdata(x), _rankdata(y))


def _cv_oos_predictions(
    X_dict: dict[str, np.ndarray],
    y: np.ndarray,
    yh: np.ndarray,
    folds: np.ndarray,
    n_folds: int,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Run strictly run-grouped k-fold nestedridge/L2 OLS & logistic predictions."""
    n = y.size
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for mname, X in X_dict.items():
        pred_reg = np.zeros(n, dtype=np.float64)
        pred_prob = np.zeros(n, dtype=np.float64)
        for f in range(n_folds):
            te = folds == f
            tr = ~te
            if tr.sum() < 2 or te.sum() == 0:
                continue
            # Simple nested inner-split heuristic on training groups: pick small ridge
            best_beta = _fit_ols(X[tr], y[tr], ridge=1e-3)
            # Inner validation across training folds when >=2 training folds exist
            tr_folds = sorted({int(k) for k in folds[tr]})
            if len(tr_folds) >= 2:
                va_inner = folds == tr_folds[-1]
                tr_inner = tr & (~va_inner)
                if tr_inner.sum() >= X.shape[1] and va_inner.sum() >= 1:
                    best_r = 1e-3
                    best_mse = float("inf")
                    for rg in (1e-6, 1e-3, 1e-1, 1.0):
                        b_in = _fit_ols(X[tr_inner], y[tr_inner], ridge=rg)
                        mse_in = float(np.mean((X[va_inner] @ b_in - y[va_inner]) ** 2))
                        if mse_in < best_mse:
                            best_mse = mse_in
                            best_r = rg
                    best_beta = _fit_ols(X[tr], y[tr], ridge=best_r)
            pred_reg[te] = X[te] @ best_beta

            w, mu, sd = _fit_logistic(X[tr], yh[tr], l2=1e-1)
            pred_prob[te] = np.clip(_predict_logistic(X[te], w, mu, sd), 1e-15, 1.0 - 1e-15)
        out[mname] = (pred_reg, pred_prob)
    return out


def analyze_passive_mappo(
    input_dir: Path,
    output_dir: Path,
    n_boot: int = 1000,
    seed: int = 0,
    target_col: str = "eval_diff_step_return",
    target_se_col: str = "eval_diff_step_se",
) -> dict[str, Any]:
    """Analyze run-grouped predictive utility, uncertainty calibration, and H6 gates."""
    rows = _read_csv(input_dir / "checkpoints.csv")
    if not rows:
        raise ValueError(f"Empty checkpoints.csv in {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    run_ids = _col_s(rows, "run_id")
    group_ids = _col_s(rows, "group_id")
    regimes = _col_s(rows, "regime")
    envs = _col_s(rows, "env_name")
    replay_diffs = _col_f(rows, "old_logp_replay_max_diff")
    if float(np.nanmax(replay_diffs)) > 1e-4:
        raise ValueError(f"Unshuffled old log_prob replay mismatch: max={np.nanmax(replay_diffs):.3e}")
    has_heldout = "ho_gae_ep_g1" in rows[0] and "ho_mc_ep_g1" in rows[0]
    has_ep_cluster = "raw_ep_g1" in rows[0]
    ho_replay_max = float("nan")
    if has_heldout and "ho_old_logp_replay_max_diff" in rows[0]:
        ho_replay_diffs = _col_f(rows, "ho_old_logp_replay_max_diff")
        ho_replay_max = float(np.nanmax(ho_replay_diffs))
        if ho_replay_max > 1e-4:
            raise ValueError(f"Held-out old log_prob replay mismatch: max={ho_replay_max:.3e}")

    y_all = _col_f(rows, target_col)
    y_se_all = _col_f(rows, target_se_col, 0.0)
    if not np.isfinite(y_all).all():
        raise ValueError(f"Non-finite values in target column '{target_col}'")

    unique_groups, row_to_grp = np.unique(group_ids, return_inverse=True)
    n_grp = int(unique_groups.size)
    if n_grp < 2:
        raise ValueError(f"Need at least 2 independent (run_id, seed) groups for held-out CV, got {n_grp}")

    grp_first = np.array([int(np.flatnonzero(row_to_grp == g)[0]) for g in range(n_grp)], dtype=np.int64)
    grp_envs = envs[grp_first]
    _, grp_cell_ids = np.unique(grp_envs, return_inverse=True)
    boot_w = make_bootstrap_weights(grp_cell_ids, n_boot=n_boot, seed=seed, stratify_by_cell=True)

    # Evaluate separately on exact matrix control and real MARL environments (plus regimes & individual envs)
    slices: list[tuple[str, np.ndarray]] = []
    if (envs != "CooperativeMatrixGame").any():
        marl_mask = envs != "CooperativeMatrixGame"
        slices.append(("all_marl", marl_mask))
        for reg_nm in sorted({str(x) for x in regimes[marl_mask]}):
            slices.append((f"regime:{reg_nm}", marl_mask & (regimes == reg_nm)))
        for env_nm in sorted({str(x) for x in envs[marl_mask]}):
            slices.append((f"env:{env_nm}", envs == env_nm))
    if (envs == "CooperativeMatrixGame").any():
        slices.append(("env:CooperativeMatrixGame", envs == "CooperativeMatrixGame"))
    if not slices:
        slices.append(("all", np.ones(len(rows), dtype=bool)))

    predictive_rows: list[dict[str, Any]] = []
    raw_score_rows: list[dict[str, Any]] = []
    uncertainty_rows: list[dict[str, Any]] = []
    decomposition_rows: list[dict[str, Any]] = []

    kl_col_train = _col_f(rows, "team_kl_mean")
    kl_col_ho = _col_f(rows, "ho_team_kl_mean") if (has_heldout and "ho_team_kl_mean" in rows[0]) else kl_col_train
    primary_cluster = "ep_" if has_ep_cluster else "env_"

    scale_specs: list[tuple[str, str, np.ndarray]] = [
        ("raw", f"raw_{primary_cluster}", kl_col_train),
        ("norm", f"norm_{primary_cluster}", kl_col_train),
    ]
    if has_heldout:
        scale_specs.extend([
            ("ho_gae", "ho_gae_ep_", kl_col_ho),
            ("ho_mc", "ho_mc_ep_", kl_col_ho),
        ])

    for scale_name, col_prefix, kl_col in scale_specs:
        g1_col = _col_f(rows, f"{col_prefix}g1")
        i2_col = _col_f(rows, f"{col_prefix}pair")
        g2_col = _col_f(rows, f"{col_prefix}g2")
        cov_pp_col = _col_f(rows, f"{col_prefix}g_cov_pp")
        asym_col = (
            _col_f(rows, f"{col_prefix}g_asym_cov_pp")
            if f"{col_prefix}g_asym_cov_pp" in rows[0]
            else np.where(i2_col < 0.0, g2_col, cov_pp_col)
        )
        pp_col = _col_f(rows, f"{col_prefix}g_pp")
        cf_col = _col_f(rows, f"{col_prefix}g_cf_full_cov")
        s2_col = _col_f(rows, f"{col_prefix}sigma2_sq")
        s12_col = _col_f(rows, f"{col_prefix}sigma12")

        for sl_name, mask in slices:
            idx = np.flatnonzero(mask)
            sub_grps, sub_inv = np.unique(row_to_grp[idx], return_inverse=True)
            n_g_sub = int(sub_grps.size)
            y = y_all[idx]
            y_se = y_se_all[idx]

            # Raw score predictive correlations & risk-coverage (no regression fitting)
            conf_harm = y < -1.96 * y_se
            conf_ben = y > 1.96 * y_se
            harm_any = y < -1e-6
            for score_name, s_vec in [
                ("kl_neg", -kl_col[idx]),
                ("g1", g1_col[idx]),
                ("g2", g2_col[idx]),
                ("pp", pp_col[idx]),
                ("cov_pp", cov_pp_col[idx]),
                ("asym_cov_pp", asym_col[idx]),
                ("cf_full_cov", cf_col[idx]),
            ]:
                fin = np.isfinite(s_vec)
                sv = s_vec[fin]
                yv = y[fin]
                acc = sv > 0.0
                far_any = float(np.mean(acc[harm_any[fin]])) if harm_any[fin].any() else None
                far_conf = float(np.mean(acc[conf_harm[fin]])) if conf_harm[fin].any() else None
                frr_conf = float(np.mean(~acc[conf_ben[fin]])) if conf_ben[fin].any() else None
                raw_score_rows.append({
                    "slice": sl_name,
                    "adv_scale": scale_name,
                    "score": score_name,
                    "n_groups": n_g_sub,
                    "n_checkpoints": int(fin.sum()),
                    "n_conf_harmful": int(conf_harm[fin].sum()),
                    "n_conf_beneficial": int(conf_ben[fin].sum()),
                    "pearson_r": _pearson(sv, yv),
                    "spearman_rho": _spearman(sv, yv),
                    "far_all_neg": far_any,
                    "far_conf_harmful": far_conf,
                    "frr_conf_beneficial": frr_conf,
                    "mean_accepted_diff": float(np.mean(yv[acc])) if acc.any() else None,
                })

            if n_g_sub < 2:
                continue

            # Run-grouped cross-validation for M0..M3
            n_folds = min(5, n_g_sub)
            g_first_sub = np.array([int(np.flatnonzero(sub_inv == g)[0]) for g in range(n_g_sub)], dtype=np.int64)
            _, c_sub = np.unique(grp_envs[sub_grps], return_inverse=True)
            grp_folds = make_candidate_folds(c_sub, n_folds=n_folds, seed=seed)
            row_folds = grp_folds[sub_inv]

            ones = np.ones(idx.size, dtype=np.float64)
            X_dict = {
                "m0_kl": np.column_stack([ones, kl_col[idx]]),
                "m1_kl_g1": np.column_stack([ones, kl_col[idx], g1_col[idx]]),
                "m2_kl_g1_i2": np.column_stack([ones, kl_col[idx], g1_col[idx], i2_col[idx]]),
                "m3_kl_cov_pp": np.column_stack([ones, kl_col[idx], cov_pp_col[idx], s2_col[idx], s12_col[idx]]),
            }
            yh = (y < -1e-6).astype(np.float64)
            cv_preds = _cv_oos_predictions(X_dict, y, yh, row_folds, n_folds)

            w = boot_w[:, sub_grps]
            b_rows = w @ np.bincount(sub_inv, minlength=n_g_sub).astype(np.float64)
            var_y = float(np.var(y))
            e_m1 = cv_preds["m1_kl_g1"][0] - y
            b_rmse_m1 = np.sqrt(safe_div(w @ np.bincount(sub_inv, weights=e_m1 * e_m1, minlength=n_g_sub), b_rows))

            for mname in ("m0_kl", "m1_kl_g1", "m2_kl_g1_i2", "m3_kl_cov_pp"):
                preg, pprob = cv_preds[mname]
                err = preg - y
                mse = float(np.mean(err * err))
                b_rmse = np.sqrt(safe_div(w @ np.bincount(sub_inv, weights=err * err, minlength=n_g_sub), b_rows))
                lo_r, hi_r = ci_bounds(b_rmse)
                d_lo, d_hi = ci_bounds(b_rmse - b_rmse_m1)
                _, slope = _calibration_line(y, preg)
                acc_m = preg > 0.0
                predictive_rows.append({
                    "slice": sl_name,
                    "adv_scale": scale_name,
                    "model": mname,
                    "n_groups": n_g_sub,
                    "n_checkpoints": int(idx.size),
                    "rmse": math.sqrt(mse),
                    "rmse_ci_lo": lo_r,
                    "rmse_ci_hi": hi_r,
                    "d_rmse_vs_m1": math.sqrt(mse) - float(np.sqrt(np.mean(e_m1 * e_m1))),
                    "d_rmse_vs_m1_ci_lo": d_lo,
                    "d_rmse_vs_m1_ci_hi": d_hi,
                    "mae": float(np.mean(np.abs(err))),
                    "r2_oos": float(1.0 - mse / var_y) if var_y > 1e-18 else None,
                    "cal_slope": slope,
                    "pearson_r": _pearson(preg, y),
                    "spearman_rho": _spearman(preg, y),
                    "auroc": _auroc(yh, pprob),
                    "auprc": _auprc(yh, pprob),
                    "brier": float(np.mean((pprob - yh) ** 2)),
                    "ece": _ece(yh, pprob),
                    "far_all_neg": float(np.mean(acc_m[harm_any])) if harm_any.any() else None,
                    "far_conf_harmful": float(np.mean(acc_m[conf_harm])) if conf_harm.any() else None,
                    "frr_conf_beneficial": float(np.mean(~acc_m[conf_ben])) if conf_ben.any() else None,
                })

            # Transition-level vs env-grouped vs episode-grouped SE comparison
            if scale_name in ("raw", "ho_gae", "ho_mc"):
                base_p = f"{scale_name}_"
                est_specs = [
                    ("g1", f"{base_p}{primary_cluster}g1", f"{base_p}trans_g1_se", f"{base_p}env_g1_se", f"{base_p}ep_g1_se"),
                    ("g2", f"{base_p}{primary_cluster}g2", f"{base_p}trans_g2_se", f"{base_p}env_g2_se", f"{base_p}ep_g2_se"),
                    (
                        "cov_pp",
                        f"{base_p}{primary_cluster}g_cov_pp",
                        f"{base_p}trans_se_cov_pp",
                        f"{base_p}env_se_cov_pp",
                        f"{base_p}ep_se_cov_pp",
                    ),
                ]
                if f"{base_p}{primary_cluster}g_asym_cov_pp" in rows[0]:
                    est_specs.append((
                        "asym_cov_pp",
                        f"{base_p}{primary_cluster}g_asym_cov_pp",
                        f"{base_p}trans_se_asym_cov_pp",
                        f"{base_p}env_se_asym_cov_pp",
                        f"{base_p}ep_se_asym_cov_pp",
                    ))
                for est_lbl, pred_c, se_tr_c, se_ev_c, se_ep_c in est_specs:
                    p_vec = _col_f(rows, pred_c)[idx]
                    se_modes = [
                        ("transition_naive", _col_f(rows, se_tr_c)[idx]),
                        ("env_grouped", _col_f(rows, se_ev_c)[idx]),
                    ]
                    if se_ep_c in rows[0]:
                        se_modes.append(("ep_grouped", _col_f(rows, se_ep_c)[idx]))
                    for grp_mode, se_vec in se_modes:
                        for c_pen in (0.0, 0.5, 1.0, 1.96):
                            acc_u = (p_vec - c_pen * se_vec) > 0.0
                            uncertainty_rows.append({
                                "slice": sl_name,
                                "adv_scale": scale_name,
                                "estimator": est_lbl,
                                "se_grouping": grp_mode,
                                "c_penalty": c_pen,
                                "mean_se": float(np.mean(se_vec)),
                                "coverage": float(np.mean(acc_u)),
                                "far_conf_harmful": float(np.mean(acc_u[conf_harm])) if conf_harm.any() else None,
                                "frr_conf_beneficial": float(np.mean(~acc_u[conf_ben])) if conf_ben.any() else None,
                                "interval_contains_eval_diff_frac": float(np.mean(np.abs(p_vec - y) <= 1.96 * se_vec)),
                            })

    # Error decomposition across in-sample overfitting, critic/GAE bias, and state-visitation shift
    if has_heldout:
        overfit_g1 = _col_f(rows, "decomp_overfit_g1")
        overfit_g2 = _col_f(rows, "decomp_overfit_g2")
        critic_g1 = _col_f(rows, "decomp_critic_bias_g1")
        critic_g2 = _col_f(rows, "decomp_critic_bias_g2")
        shift_g2 = _col_f(rows, "decomp_state_shift_vs_mc_g2")
        shift_jis = _col_f(rows, "decomp_state_shift_vs_mc_jis")
        ho_comp = _col_f(rows, "ho_completed_step_frac")
        n_seg_tr = _col_f(rows, "n_episode_segments")
        n_seg_ho = _col_f(rows, "ho_n_episode_segments")
        chi2_tr = _col_f(rows, "chi2_sum_mean")
        for sl_name, mask in slices:
            idx = np.flatnonzero(mask)
            sj = shift_jis[idx]
            sj_fin = sj[np.isfinite(sj)]
            c2 = chi2_tr[idx]
            c2_fin = c2[np.isfinite(c2)]
            decomposition_rows.append({
                "slice": sl_name,
                "n_checkpoints": int(idx.size),
                "mean_overfit_g1": float(np.mean(overfit_g1[idx])),
                "rms_overfit_g1": float(np.sqrt(np.mean(overfit_g1[idx] ** 2))),
                "mean_overfit_g2": float(np.mean(overfit_g2[idx])),
                "rms_overfit_g2": float(np.sqrt(np.mean(overfit_g2[idx] ** 2))),
                "rms_critic_bias_g1": float(np.sqrt(np.mean(critic_g1[idx] ** 2))),
                "rms_critic_bias_g2": float(np.sqrt(np.mean(critic_g2[idx] ** 2))),
                "rms_state_shift_vs_mc_g2": float(np.sqrt(np.mean(shift_g2[idx] ** 2))),
                "rms_state_shift_vs_mc_jis": float(np.sqrt(np.mean(sj_fin ** 2))) if sj_fin.size > 0 else None,
                "mean_ho_completed_step_frac": float(np.mean(ho_comp[idx])),
                "mean_n_ep_segments_train": float(np.mean(n_seg_tr[idx])),
                "mean_n_ep_segments_ho": float(np.mean(n_seg_ho[idx])),
                "mean_chi2_sum": float(np.mean(c2_fin)) if c2_fin.size > 0 else None,
            })

    # Exact matrix game oracle verification check
    matrix_checks: dict[str, Any] = {}
    m_mask = envs == "CooperativeMatrixGame"
    if m_mask.any():
        ora_g = _col_f(rows, "oracle_matrix_gain")[m_mask]
        trans_g2 = _col_f(rows, "raw_trans_g2")[m_mask]
        eval_d = y_all[m_mask]
        fin_m = np.isfinite(ora_g)
        if fin_m.any():
            matrix_checks = {
                "n_matrix_checkpoints": int(fin_m.sum()),
                "corr_oracle_vs_passive_g2": _pearson(ora_g[fin_m], trans_g2[fin_m]),
                "corr_oracle_vs_crn_eval_diff": _pearson(ora_g[fin_m], eval_d[fin_m]),
                "mae_passive_g2_vs_oracle": float(np.mean(np.abs(trans_g2[fin_m] - ora_g[fin_m]))),
            }
            if has_heldout:
                ho_mc_g2 = _col_f(rows, "ho_mc_ep_g2")[m_mask]
                matrix_checks["corr_oracle_vs_ho_mc_g2"] = _pearson(ora_g[fin_m], ho_mc_g2[fin_m])
                matrix_checks["mae_ho_mc_g2_vs_oracle"] = float(np.mean(np.abs(ho_mc_g2[fin_m] - ora_g[fin_m])))

    write_csv(output_dir / "mappo_predictive.csv", predictive_rows)
    write_csv(output_dir / "mappo_raw_scores.csv", raw_score_rows)
    write_csv(output_dir / "mappo_uncertainty.csv", uncertainty_rows)
    if decomposition_rows:
        write_csv(output_dir / "mappo_decomposition.csv", decomposition_rows)

    meta = {
        "input_dir": str(input_dir),
        "target_col": target_col,
        "n_checkpoints": len(rows),
        "n_groups": n_grp,
        "n_boot": n_boot,
        "has_heldout_decomposition": has_heldout,
        "primary_cluster_mode": primary_cluster.rstrip("_"),
        "max_old_logp_replay_diff": float(np.nanmax(replay_diffs)),
        "max_ho_old_logp_replay_diff": ho_replay_max if np.isfinite(ho_replay_max) else None,
        "mean_diag_runtime_ms": float(np.nanmean(_col_f(rows, "diag_runtime_ms"))),
        "matrix_checks": matrix_checks,
    }
    (output_dir / "mappo_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    report = render_mappo_report(meta, predictive_rows, raw_score_rows, uncertainty_rows, decomposition_rows)
    (output_dir / "mappo_report.md").write_text(report)
    return {
        "meta": meta,
        "predictive": predictive_rows,
        "raw_scores": raw_score_rows,
        "uncertainty": uncertainty_rows,
        "decomposition": decomposition_rows,
        "report_path": str(output_dir / "mappo_report.md"),
    }


def render_mappo_report(
    meta: dict[str, Any],
    predictive_rows: list[dict[str, Any]],
    raw_score_rows: list[dict[str, Any]],
    uncertainty_rows: list[dict[str, Any]],
    decomposition_rows: list[dict[str, Any]] | None = None,
) -> str:
    """Render non-prescriptive H6 passive MAPPO report."""
    lines = [
        "# PR #4: Passive MAPPO Interaction Diagnostics Report",
        "",
        "> **Passive Instrumentation Scope**: Standard JaxMARL MAPPO optimization (clipping, GAE, critic, entropy, Adam, shuffling) was preserved identically without adaptive update rejection.",
        "",
        f"- Checkpoints evaluated: **{meta['n_checkpoints']}** across **{meta['n_groups']} independent `(run_id, seed)` groups** (`boot={meta['n_boot']}`, primary clustering=`{meta.get('primary_cluster_mode', 'env')}`).",
        f"- Max unshuffled old `log_prob` replay error: train `{meta['max_old_logp_replay_diff']:.3e}`"
        + (
            f" | held-out `{meta['max_ho_old_logp_replay_diff']:.3e}`"
            if meta.get("max_ho_old_logp_replay_diff") is not None
            else ""
        )
        + f" | mean diagnostic latency: **{meta['mean_diag_runtime_ms']:.2f} ms** per checkpoint.",
    ]
    mc = meta.get("matrix_checks") or {}
    if mc:
        ho_part = (
            f", `corr(oracle, held-out MC G2) = {mc['corr_oracle_vs_ho_mc_g2']}`, `MAE(ho MC G2 vs oracle) = {mc['mae_ho_mc_g2_vs_oracle']:.5f}`"
            if "corr_oracle_vs_ho_mc_g2" in mc
            else ""
        )
        lines.append(
            f"- **Exact matrix integration check (`{mc['n_matrix_checkpoints']}` checkpoints)**: `corr(oracle, passive G2) = {mc['corr_oracle_vs_passive_g2']}`, `corr(oracle, CRN eval diff) = {mc['corr_oracle_vs_crn_eval_diff']}`, `MAE(G2 vs oracle) = {mc['mae_passive_g2_vs_oracle']:.5f}`{ho_part}."
        )

    lines.extend([
        "",
        "## 1. Run-Grouped Held-Out Predictive Comparison (`M0`..`M3`)",
        "",
        "| Slice | Adv Scale | Model | Groups | Ckpts | RMSE [95% CI] | d_RMSE vs M1 [95% CI] | R²_OOS | Pearson r | Spearman ρ | AUROC |",
        "|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ])
    for r in predictive_rows:
        r_ci = f"{r['rmse']:.5f} [{r['rmse_ci_lo']:.5f}, {r['rmse_ci_hi']:.5f}]" if r["rmse_ci_lo"] is not None else f"{r['rmse']:.5f}"
        d_ci = (
            f"{r['d_rmse_vs_m1']:+.5f} [{r['d_rmse_vs_m1_ci_lo']:+.5f}, {r['d_rmse_vs_m1_ci_hi']:+.5f}]"
            if r["d_rmse_vs_m1_ci_lo"] is not None
            else f"{r['d_rmse_vs_m1']:+.5f}"
        )
        r2s = f"{r['r2_oos']:.4f}" if r["r2_oos"] is not None else "—"
        prs = f"{r['pearson_r']:.3f}" if r["pearson_r"] is not None else "—"
        srs = f"{r['spearman_rho']:.3f}" if r["spearman_rho"] is not None else "—"
        aus = f"{r['auroc']:.3f}" if r["auroc"] is not None else "—"
        lines.append(
            f"| `{r['slice']}` | `{r['adv_scale']}` | `{r['model']}` | {r['n_groups']} | {r['n_checkpoints']} | "
            f"{r_ci} | {d_ci} | {r2s} | {prs} | {srs} | {aus} |"
        )

    lines.extend([
        "",
        "## 2. Raw & Held-Out Diagnostic Score Correlations",
        "",
        "| Slice | Adv Scale | Score | Ckpts | Conf. Harmful | Pearson r | Spearman ρ | FAR(conf) | FAR(all<0) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for r in raw_score_rows:
        if r["adv_scale"] not in ("raw", "ho_gae", "ho_mc"):
            continue
        prs = f"{r['pearson_r']:.3f}" if r["pearson_r"] is not None else "—"
        srs = f"{r['spearman_rho']:.3f}" if r["spearman_rho"] is not None else "—"
        f_c = f"{100.0 * r['far_conf_harmful']:.1f}%" if r["far_conf_harmful"] is not None else "—"
        f_a = f"{100.0 * r['far_all_neg']:.1f}%" if r["far_all_neg"] is not None else "—"
        lines.append(
            f"| `{r['slice']}` | `{r['adv_scale']}` | `{r['score']}` | {r['n_checkpoints']} | {r['n_conf_harmful']} | {prs} | {srs} | {f_c} | {f_a} |"
        )

    lines.extend([
        "",
        "## 3. Transition Naive vs. Env-Grouped vs. Episode-Grouped SE (Uncertainty-Penalized Scores)",
        "",
        "| Slice | Scale | Estimator | Grouping | c | Mean SE | Coverage (%) | FAR(conf) |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ])
    for r in uncertainty_rows:
        if r["c_penalty"] in (0.0, 1.96) and r.get("adv_scale", "raw") in ("raw", "ho_gae"):
            fc = f"{100.0 * r['far_conf_harmful']:.1f}%" if r["far_conf_harmful"] is not None else "—"
            lines.append(
                f"| `{r['slice']}` | `{r.get('adv_scale', 'raw')}` | `{r['estimator']}` | `{r['se_grouping']}` | {r['c_penalty']:.2f} | {r['mean_se']:.5f} | {100.0 * r['coverage']:.1f}% | {fc} |"
            )

    if decomposition_rows:
        lines.extend([
            "",
            "## 4. Surrogate Error Decomposition (In-Sample Overfitting vs. Critic/GAE Bias vs. State Shift)",
            "",
            "| Slice | Ckpts | Mean Overfit G1 | RMS Overfit G2 | RMS Critic Bias G2 | RMS State Shift (vs MC G2) | RMS State Shift (vs MC JIS) | HO Completed Frac | Train/HO Ep Segs | Mean chi²(q||p) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in decomposition_rows:
            sj = f"{r['rms_state_shift_vs_mc_jis']:.5f}" if r["rms_state_shift_vs_mc_jis"] is not None else "—"
            c2 = f"{r['mean_chi2_sum']:.4f}" if r["mean_chi2_sum"] is not None else "—"
            lines.append(
                f"| `{r['slice']}` | {r['n_checkpoints']} | {r['mean_overfit_g1']:+.5f} | {r['rms_overfit_g2']:.5f} | "
                f"{r['rms_critic_bias_g2']:.5f} | {r['rms_state_shift_vs_mc_g2']:.5f} | {sj} | "
                f"{100.0 * r['mean_ho_completed_step_frac']:.1f}% | {r['mean_n_ep_segments_train']:.1f}/{r['mean_n_ep_segments_ho']:.1f} | {c2} |"
            )

    # Programmatic H6 gate summary on primary MARL slice (check both in-sample raw and held-out GAE/MC)
    primary_scale = "ho_gae" if meta.get("has_heldout_decomposition") else "raw"
    marl_m2 = next((r for r in predictive_rows if r["slice"] == "all_marl" and r["adv_scale"] == primary_scale and r["model"] == "m2_kl_g1_i2"), None)
    marl_m3 = next((r for r in predictive_rows if r["slice"] == "all_marl" and r["adv_scale"] == primary_scale and r["model"] == "m3_kl_cov_pp"), None)
    m2_beats = bool(marl_m2 and marl_m2["d_rmse_vs_m1_ci_hi"] is not None and marl_m2["d_rmse_vs_m1_ci_hi"] < 0.0)
    m3_beats = bool(marl_m3 and marl_m3["d_rmse_vs_m1_ci_hi"] is not None and marl_m3["d_rmse_vs_m1_ci_hi"] < 0.0)
    lines.extend([
        "",
        "## 5. H6 Real-MAPPO Predictive Gate (Non-Prescriptive)",
        "",
        f"- **M2 (`KL+G1+I2`) beats M1 (`KL+G1`) on `all_marl` (`{primary_scale}`)**: **{'PASS' if m2_beats else 'FAIL/INCONCLUSIVE'}**.",
        f"- **M3 (`KL+cov_pp`) beats M1 (`KL+G1`) on `all_marl` (`{primary_scale}`)**: **{'PASS' if m3_beats else 'FAIL/INCONCLUSIVE'}**.",
        f"- **Automated verdict**: **{'INCREMENTAL_SIGNAL_DETECTED_REVIEW_REQUIRED' if (m2_beats or m3_beats) else 'NO_INCREMENTAL_SIGNAL_OVER_M1_DO_NOT_BUILD_OPTIMIZER'}** — Note that small pilot group counts or noisy CRN evaluation returns require reviewing effect sizes before moving to broader sweeps or optimization changes.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Analyze PR #4 passive MAPPO diagnostics.")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target", type=str, default="eval_diff_step_return")
    p.add_argument("--target-se", type=str, default="eval_diff_step_se")
    args = p.parse_args()
    out = args.output if args.output is not None else args.input / "analysis"
    res = analyze_passive_mappo(
        args.input,
        out,
        n_boot=args.bootstrap,
        seed=args.seed,
        target_col=args.target,
        target_se_col=args.target_se,
    )
    print(f"Wrote passive MAPPO analysis and report to {res['report_path']}")


if __name__ == "__main__":
    main()
