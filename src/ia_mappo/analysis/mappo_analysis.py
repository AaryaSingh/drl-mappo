"""Run-grouped predictive, uncertainty, decomposition, and methodology-hardened analysis for PR #4 / PR #4.1."""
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
from .heldout import (
    _auprc,
    _auroc,
    _calibration_line,
    _ece,
    _fit_logistic,
    _predict_logistic,
    make_candidate_folds,
)

TARGET_TO_SE_COL: dict[str, str] = {
    "eval_diff_step_return": "eval_diff_step_se",
    "eval_diff_fixed_horizon_disc_return": "eval_diff_fixed_horizon_disc_se",
    "eval_diff_disc_ep_return": "eval_diff_disc_ep_se",
    "eval_diff_ep_return": "eval_diff_ep_se",
    "eval_diff_complete_ep_return": "eval_diff_complete_ep_se",
    "eval_diff_complete_disc_ep_return": "eval_diff_complete_disc_ep_se",
    "eval_diff_vs_prev_ep_return": "eval_diff_vs_prev_ep_se",
    "eval_diff_win_rate": "eval_diff_win_se",
}


def resolve_target_se_col(
    target_col: str,
    target_se_col: str | None = None,
    *,
    strict: bool = True,
) -> str:
    """Enforce exact target-to-SE column mapping so return and SE scales cannot mix."""
    canonical = TARGET_TO_SE_COL.get(target_col)
    if target_se_col is None:
        if canonical is None:
            raise ValueError(
                f"Unknown target '{target_col}'; pass an explicit target_se_col or use one of {sorted(TARGET_TO_SE_COL)}"
            )
        return canonical
    if strict and canonical is not None and target_se_col != canonical:
        raise ValueError(
            f"Target '{target_col}' must pair with SE column '{canonical}', got '{target_se_col}'"
        )
    return target_se_col


def _read_csv(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def _col_f(rows: list[dict[str, Any]], key: str, default: float = float("nan")) -> np.ndarray:
    out = np.empty(len(rows), dtype=np.float64)
    for i, r in enumerate(rows):
        v = r.get(key, "")
        out[i] = default if (v is None or v == "" or v == "None" or str(v).lower() == "nan") else float(v)
    return out


def _col_f_first(rows: list[dict[str, Any]], *keys: str, default: float = float("nan")) -> np.ndarray:
    if rows:
        for k in keys:
            if k in rows[0]:
                return _col_f(rows, k, default=default)
    return np.full(len(rows), default, dtype=np.float64)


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


def _fit_predict_standardized_ridge(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    ridge: float,
    weights_tr: np.ndarray | None = None,
) -> np.ndarray:
    """Fit intercept + standardized non-intercept columns with zero penalty on the intercept."""
    if X_tr.shape[1] == 1:
        if weights_tr is None:
            mean_y = float(np.mean(y_tr))
        else:
            wsum = float(np.sum(weights_tr))
            mean_y = float(np.sum(weights_tr * y_tr) / wsum) if wsum > 0.0 else float(np.mean(y_tr))
        return np.full(X_te.shape[0], mean_y, dtype=np.float64)

    feats_tr = X_tr[:, 1:]
    feats_te = X_te[:, 1:]
    if weights_tr is None:
        w = np.ones(X_tr.shape[0], dtype=np.float64)
    else:
        w = np.asarray(weights_tr, dtype=np.float64)
    w_sum = max(1e-12, float(np.sum(w)))
    mu = np.sum(w[:, None] * feats_tr, axis=0) / w_sum
    var = np.sum(w[:, None] * ((feats_tr - mu) ** 2), axis=0) / w_sum
    sd = np.where(var > 1e-24, np.sqrt(var), 1.0)

    Z_tr = np.column_stack([np.ones(X_tr.shape[0], dtype=np.float64), (feats_tr - mu) / sd])
    Z_te = np.column_stack([np.ones(X_te.shape[0], dtype=np.float64), (feats_te - mu) / sd])

    reg = np.full(Z_tr.shape[1], ridge, dtype=np.float64)
    reg[0] = 0.0
    Zw = Z_tr * w[:, None]
    xtx = Zw.T @ Z_tr + np.diag(reg) + 1e-12 * np.eye(Z_tr.shape[1], dtype=np.float64)
    xty = Zw.T @ y_tr
    beta = np.linalg.solve(xtx, xty)
    return Z_te @ beta


def _cv_oos_predictions(
    X_dict: dict[str, np.ndarray],
    y: np.ndarray,
    yh: np.ndarray,
    folds: np.ndarray,
    n_folds: int,
    *,
    weights: np.ndarray | None = None,
    compute_intervals: bool = True,
) -> dict[str, dict[str, Any]]:
    """Run strictly grouped k-fold standardized nested-ridge regression and logistic CV."""
    n = y.size
    out: dict[str, dict[str, Any]] = {}
    w_all = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    ridge_grid = (1e-6, 1e-3, 1e-1, 1.0, 10.0)

    for mname, X in X_dict.items():
        pred_reg = np.full(n, np.nan, dtype=np.float64)
        pred_prob = np.full(n, np.nan, dtype=np.float64)
        pi_sd = np.full(n, np.nan, dtype=np.float64)
        pi_q95 = np.full(n, np.nan, dtype=np.float64)

        for f in range(n_folds):
            te = folds == f
            tr = (~te) & (w_all > 0.0)
            if tr.sum() < 2 or te.sum() == 0:
                continue

            best_r = 1e-2
            tr_folds = sorted({int(k) for k in folds[tr]})
            if X.shape[1] > 1 and len(tr_folds) >= 2:
                va_inner = (folds == tr_folds[-1]) & (w_all > 0.0)
                tr_inner = tr & (~va_inner)
                if tr_inner.sum() >= X.shape[1] and va_inner.sum() >= 1:
                    best_mse = float("inf")
                    for rg in ridge_grid:
                        p_in = _fit_predict_standardized_ridge(
                            X[tr_inner], y[tr_inner], X[va_inner], ridge=rg, weights_tr=w_all[tr_inner]
                        )
                        mse_in = float(np.average((p_in - y[va_inner]) ** 2, weights=w_all[va_inner]))
                        if mse_in < best_mse:
                            best_mse = mse_in
                            best_r = rg

            pred_reg[te] = _fit_predict_standardized_ridge(
                X[tr], y[tr], X[te], ridge=best_r, weights_tr=w_all[tr]
            )

            if compute_intervals:
                # Strict out-of-sample residual scale estimated strictly within training folds
                if len(tr_folds) >= 2:
                    tr_oof = np.full(n, np.nan, dtype=np.float64)
                    for infold in tr_folds:
                        te_in = (folds == infold) & tr
                        tr_in = tr & (folds != infold)
                        if tr_in.sum() >= 2 and te_in.sum() >= 1:
                            tr_oof[te_in] = _fit_predict_standardized_ridge(
                                X[tr_in], y[tr_in], X[te_in], ridge=best_r, weights_tr=w_all[tr_in]
                            )
                    fin_tr = tr & np.isfinite(tr_oof)
                    resid_tr = np.abs(y[fin_tr] - tr_oof[fin_tr]) if fin_tr.any() else np.abs(y[tr] - np.mean(y[tr]))
                else:
                    resid_tr = np.abs(y[tr] - _fit_predict_standardized_ridge(X[tr], y[tr], X[tr], ridge=best_r))
                s_fold = float(np.sqrt(np.mean(resid_tr ** 2))) if resid_tr.size > 0 else float("nan")
                q_fold = float(np.quantile(resid_tr, 0.95)) if resid_tr.size >= 5 else float("nan")
                pi_sd[te] = 1.96 * s_fold
                pi_q95[te] = q_fold

                w_log, mu_l, sd_l = _fit_logistic(X[tr], yh[tr], l2=1e-1)
                pred_prob[te] = np.clip(_predict_logistic(X[te], w_log, mu_l, sd_l), 1e-15, 1.0 - 1e-15)

        out[mname] = {
            "pred": pred_reg,
            "prob": pred_prob,
            "pi95_normal_hw": pi_sd,
            "pi95_conformal_hw": pi_q95,
        }
    return out


def _build_model_matrices(
    idx: np.ndarray,
    kl_col: np.ndarray,
    g1_col: np.ndarray,
    i2_col: np.ndarray,
    g2_col: np.ndarray,
    cov_pp_col: np.ndarray,
    s2_col: np.ndarray,
    s12_col: np.ndarray,
    has_stage: bool,
    steps_col: np.ndarray,
    epoch_col: np.ndarray,
) -> dict[str, np.ndarray]:
    ones = np.ones(idx.size, dtype=np.float64)
    kl = kl_col[idx]
    g1 = g1_col[idx]
    i2 = i2_col[idx]
    g2 = g2_col[idx]
    cov_pp = cov_pp_col[idx]
    s2 = s2_col[idx]
    s12 = s12_col[idx]
    models: dict[str, np.ndarray] = {
        "m0_intercept": ones[:, None],
        "m0_kl": np.column_stack([ones, kl]),
        "m1_kl_g1": np.column_stack([ones, kl, g1]),
        "m2a_kl_g2": np.column_stack([ones, kl, g2]),
        "m2_kl_g1_i2": np.column_stack([ones, kl, g1, i2]),
        "m3a_kl_cov_pp": np.column_stack([ones, kl, cov_pp]),
        "m3b_kl_cov_pp_var": np.column_stack([ones, kl, cov_pp, s2, s12]),
        "m4_kl_g1_var": np.column_stack([ones, kl, g1, s2, s12]),
    }
    if has_stage:
        st = steps_col[idx]
        ep = epoch_col[idx]
        if np.std(st) > 1e-12 or np.std(ep) > 1e-12:
            models["baseline_stage"] = np.column_stack([ones, st, ep])
            models["m1_plus_stage"] = np.column_stack([ones, kl, g1, st, ep])
    return models


def analyze_passive_mappo(
    input_dir: Path,
    output_dir: Path,
    n_boot: int = 1000,
    seed: int = 0,
    target_col: str = "eval_diff_step_return",
    target_se_col: str | None = None,
    *,
    strict_target_se: bool = True,
    refit_boot: int = 100,
) -> dict[str, Any]:
    """Analyze run-grouped and seed-grouped predictive utility, calibration intervals, decomposition, and H6 gates."""
    rows = _read_csv(input_dir / "checkpoints.csv")
    if not rows:
        raise ValueError(f"Empty checkpoints.csv in {input_dir}")
    resolved_se_col = resolve_target_se_col(target_col, target_se_col, strict=strict_target_se)
    if target_col not in rows[0]:
        raise ValueError(f"Missing target column '{target_col}' in {input_dir / 'checkpoints.csv'}")
    if resolved_se_col not in rows[0]:
        raise ValueError(f"Missing paired SE column '{resolved_se_col}' in {input_dir / 'checkpoints.csv'}")

    output_dir.mkdir(parents=True, exist_ok=True)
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
    y_se_all = _col_f(rows, resolved_se_col)
    if not np.isfinite(y_all).all():
        raise ValueError(f"Non-finite values in target column '{target_col}'")
    if not np.isfinite(y_se_all).all():
        raise ValueError(f"Non-finite values in SE column '{resolved_se_col}'")

    unique_groups, row_to_grp = np.unique(group_ids, return_inverse=True)
    n_grp = int(unique_groups.size)
    if n_grp < 2:
        raise ValueError(f"Need at least 2 independent (run_id, seed) groups for held-out CV, got {n_grp}")

    grp_first = np.array([int(np.flatnonzero(row_to_grp == g)[0]) for g in range(n_grp)], dtype=np.int64)
    grp_envs = envs[grp_first]
    _, grp_cell_ids = np.unique(grp_envs, return_inverse=True)
    boot_w = make_bootstrap_weights(grp_cell_ids, n_boot=n_boot, seed=seed, stratify_by_cell=True)

    has_seed = "train_seed" in rows[0] and all(str(r.get("train_seed", "")).strip() != "" for r in rows)
    train_seeds = (
        np.array([int(float(r["train_seed"])) for r in rows], dtype=np.int64) if has_seed else np.array([], dtype=np.int64)
    )
    unique_seeds = sorted(set(train_seeds.tolist())) if has_seed else []

    has_stage = ("env_steps_so_far" in rows[0]) and ("actor_epoch" in rows[0])
    steps_col = np.log1p(np.maximum(0.0, _col_f(rows, "env_steps_so_far", 0.0))) if has_stage else np.zeros(len(rows))
    epoch_col = _col_f(rows, "actor_epoch", 0.0) if has_stage else np.zeros(len(rows))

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
    oos_interval_rows: list[dict[str, Any]] = []
    eval_reliability_rows: list[dict[str, Any]] = []
    decomposition_rows: list[dict[str, Any]] = []

    kl_col_train = _col_f(rows, "team_kl_mean")
    kl_col_ho = _col_f(rows, "ho_team_kl_mean") if (has_heldout and "ho_team_kl_mean" in rows[0]) else kl_col_train
    primary_cluster = "ep_" if has_ep_cluster else "env_"
    primary_scale = "ho_gae" if has_heldout else "raw"
    b_refit_n = min(int(refit_boot), int(n_boot))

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

            conf_harm = y < -1.96 * y_se
            conf_ben = y > 1.96 * y_se
            harm_any = y < -1e-6

            if scale_name == "raw":
                mse_se = float(np.mean(y_se ** 2))
                var_y_raw = float(np.var(y))
                snr = float(np.sqrt(var_y_raw) / max(1e-12, math.sqrt(mse_se))) if mse_se > 0.0 else float("inf")
                rel_ratio = max(0.0, 1.0 - mse_se / var_y_raw) if var_y_raw > 1e-18 else 0.0
                n_ch = int(conf_harm.sum())
                n_cb = int(conf_ben.sum())
                eval_reliability_rows.append({
                    "slice": sl_name,
                    "target_col": target_col,
                    "target_se_col": resolved_se_col,
                    "n_groups": n_g_sub,
                    "n_checkpoints": int(idx.size),
                    "target_mean": float(np.mean(y)),
                    "target_sd": float(math.sqrt(var_y_raw)),
                    "eval_mean_se": float(np.mean(y_se)),
                    "eval_rms_se": float(math.sqrt(mse_se)),
                    "implied_signal_to_noise": snr,
                    "implied_reliability": rel_ratio,
                    "implied_corr_ceiling": float(math.sqrt(rel_ratio)),
                    "n_conf_harmful": n_ch,
                    "n_conf_beneficial": n_cb,
                    "unresolved_frac": float(1.0 - (n_ch + n_cb) / max(1, idx.size)),
                })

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
                    "far_all_neg": float(np.mean(acc[harm_any[fin]])) if harm_any[fin].any() else None,
                    "far_conf_harmful": float(np.mean(acc[conf_harm[fin]])) if conf_harm[fin].any() else None,
                    "frr_conf_beneficial": float(np.mean(~acc[conf_ben[fin]])) if conf_ben[fin].any() else None,
                    "mean_accepted_diff": float(np.mean(yv[acc])) if acc.any() else None,
                })

            if n_g_sub < 2:
                continue

            X_dict = _build_model_matrices(
                idx,
                kl_col,
                g1_col,
                i2_col,
                g2_col,
                cov_pp_col,
                s2_col,
                s12_col,
                has_stage,
                steps_col,
                epoch_col,
            )
            yh = (y < -1e-6).astype(np.float64)

            cv_configs: list[tuple[str, np.ndarray, int, np.ndarray, int]] = []
            n_folds_rg = min(5, n_g_sub)
            _, c_sub = np.unique(grp_envs[sub_grps], return_inverse=True)
            grp_folds = make_candidate_folds(c_sub, n_folds=n_folds_rg, seed=seed)
            cv_configs.append(("run_grouped", grp_folds[sub_inv], n_folds_rg, sub_inv, n_g_sub))

            if has_seed:
                sub_seeds, seed_inv = np.unique(train_seeds[idx], return_inverse=True)
                if sub_seeds.size >= 2:
                    cv_configs.append(("leave_one_seed_out", seed_inv, int(sub_seeds.size), seed_inv, int(sub_seeds.size)))

            for cv_scheme, row_folds, n_folds_cv, cl_inv, n_clusters in cv_configs:
                cv_preds = _cv_oos_predictions(X_dict, y, yh, row_folds, n_folds_cv, compute_intervals=True)
                fin_m1 = np.isfinite(cv_preds["m1_kl_g1"]["pred"])

                if cv_scheme == "run_grouped":
                    w_sub = boot_w[:, sub_grps]
                else:
                    w_sub = make_bootstrap_weights(np.zeros(n_clusters, dtype=np.int64), n_boot=n_boot, seed=seed + 17)

                b_rows = w_sub @ np.bincount(cl_inv, minlength=n_clusters).astype(np.float64)
                var_y = float(np.var(y))
                e_m1 = cv_preds["m1_kl_g1"]["pred"] - y
                rmse_m1 = float(np.sqrt(np.mean(e_m1[fin_m1] ** 2))) if fin_m1.any() else float("nan")
                b_rmse_m1 = np.sqrt(
                    safe_div(
                        w_sub @ np.bincount(cl_inv, weights=np.nan_to_num(e_m1 * e_m1, nan=0.0), minlength=n_clusters),
                        b_rows,
                    )
                )

                # Refit-inclusive group bootstrap on primary scales ("raw" and primary_scale)
                refit_d_boots: dict[str, list[float]] = {m: [] for m in X_dict}
                refit_r_boots: dict[str, list[float]] = {m: [] for m in X_dict}
                if cv_scheme == "run_grouped" and b_refit_n > 0 and scale_name in ("raw", primary_scale):
                    for b_i in range(b_refit_n):
                        row_wt = w_sub[b_i, cl_inv]
                        if np.sum(row_wt > 0.0) < 4:
                            continue
                        b_cv = _cv_oos_predictions(X_dict, y, yh, row_folds, n_folds_cv, weights=row_wt, compute_intervals=False)
                        pm1 = b_cv["m1_kl_g1"]["pred"]
                        vm1 = np.isfinite(pm1) & (row_wt > 0.0)
                        if not vm1.any():
                            continue
                        bm1 = float(np.sqrt(np.average((pm1[vm1] - y[vm1]) ** 2, weights=row_wt[vm1])))
                        for mname in X_dict:
                            pm = b_cv[mname]["pred"]
                            vm = np.isfinite(pm) & (row_wt > 0.0)
                            if not vm.any():
                                continue
                            bm = float(np.sqrt(np.average((pm[vm] - y[vm]) ** 2, weights=row_wt[vm])))
                            refit_r_boots[mname].append(bm)
                            refit_d_boots[mname].append(bm - bm1)

                for mname in X_dict:
                    res_m = cv_preds[mname]
                    preg = res_m["pred"]
                    pprob = res_m["prob"]
                    fin_m = np.isfinite(preg)
                    err = preg - y
                    mse = float(np.mean(err[fin_m] ** 2))
                    b_rmse = np.sqrt(
                        safe_div(
                            w_sub @ np.bincount(cl_inv, weights=np.nan_to_num(err * err, nan=0.0), minlength=n_clusters),
                            b_rows,
                        )
                    )
                    lo_r, hi_r = ci_bounds(b_rmse)
                    d_lo, d_hi = ci_bounds(b_rmse - b_rmse_m1)
                    ref_r_lo, ref_r_hi = ci_bounds(np.asarray(refit_r_boots[mname], dtype=np.float64))
                    ref_d_lo, ref_d_hi = ci_bounds(np.asarray(refit_d_boots[mname], dtype=np.float64))

                    _, slope = _calibration_line(y[fin_m], preg[fin_m])
                    acc_m = preg > 0.0
                    predictive_rows.append({
                        "cv_scheme": cv_scheme,
                        "slice": sl_name,
                        "adv_scale": scale_name,
                        "model": mname,
                        "n_groups": n_clusters,
                        "n_run_groups": n_g_sub,
                        "n_checkpoints": int(idx.size),
                        "rmse": math.sqrt(mse),
                        "rmse_ci_lo": lo_r,
                        "rmse_ci_hi": hi_r,
                        "d_rmse_vs_m1": math.sqrt(mse) - rmse_m1,
                        "d_rmse_vs_m1_ci_lo": d_lo,
                        "d_rmse_vs_m1_ci_hi": d_hi,
                        "refit_rmse_ci_lo": ref_r_lo,
                        "refit_rmse_ci_hi": ref_r_hi,
                        "refit_d_rmse_vs_m1_ci_lo": ref_d_lo,
                        "refit_d_rmse_vs_m1_ci_hi": ref_d_hi,
                        "mae": float(np.mean(np.abs(err[fin_m]))),
                        "r2_oos": float(1.0 - mse / var_y) if var_y > 1e-18 else None,
                        "cal_slope": slope,
                        "pearson_r": _pearson(preg[fin_m], y[fin_m]),
                        "spearman_rho": _spearman(preg[fin_m], y[fin_m]),
                        "auroc": _auroc(yh[fin_m], pprob[fin_m]),
                        "auprc": _auprc(yh[fin_m], pprob[fin_m]),
                        "brier": float(np.mean((pprob[fin_m] - yh[fin_m]) ** 2)),
                        "ece": _ece(yh[fin_m], pprob[fin_m]),
                        "far_all_neg": float(np.mean(acc_m[harm_any & fin_m])) if (harm_any & fin_m).any() else None,
                        "far_conf_harmful": float(np.mean(acc_m[conf_harm & fin_m])) if (conf_harm & fin_m).any() else None,
                        "frr_conf_beneficial": float(np.mean(~acc_m[conf_ben & fin_m])) if (conf_ben & fin_m).any() else None,
                    })

                    # Calibrated OOS prediction interval check (separated from unscaled surrogate LCB)
                    hw_n = res_m["pi95_normal_hw"]
                    hw_c = res_m["pi95_conformal_hw"]
                    fin_n = fin_m & np.isfinite(hw_n)
                    fin_c = fin_m & np.isfinite(hw_c)
                    oos_interval_rows.append({
                        "cv_scheme": cv_scheme,
                        "slice": sl_name,
                        "adv_scale": scale_name,
                        "model": mname,
                        "n_groups": n_clusters,
                        "n_checkpoints": int(idx.size),
                        "oos_pi95_normal_cov": float(np.mean(np.abs(y[fin_n] - preg[fin_n]) <= hw_n[fin_n])) if fin_n.any() else None,
                        "mean_pi95_normal_halfwidth": float(np.mean(hw_n[fin_n])) if fin_n.any() else None,
                        "oos_pi95_conformal_cov": float(np.mean(np.abs(y[fin_c] - preg[fin_c]) <= hw_c[fin_c])) if fin_c.any() else None,
                        "mean_pi95_conformal_halfwidth": float(np.mean(hw_c[fin_c])) if fin_c.any() else None,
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
                    se_tr = _col_f(rows, se_tr_c)[idx]
                    se_modes = [
                        ("transition_naive", se_tr),
                        ("env_grouped", _col_f(rows, se_ev_c)[idx]),
                    ]
                    if se_ep_c in rows[0]:
                        se_modes.append(("ep_grouped", _col_f(rows, se_ep_c)[idx]))
                    mean_se_tr = max(1e-12, float(np.mean(se_tr)))
                    for grp_mode, se_vec in se_modes:
                        se_ratio = float(np.mean(se_vec) / mean_se_tr)
                        for c_pen in (0.0, 0.5, 1.0, 1.96):
                            acc_u = (p_vec - c_pen * se_vec) > 0.0
                            uncertainty_rows.append({
                                "slice": sl_name,
                                "adv_scale": scale_name,
                                "estimator": est_lbl,
                                "se_grouping": grp_mode,
                                "c_penalty": c_pen,
                                "mean_se": float(np.mean(se_vec)),
                                "ratio_vs_trans_se": se_ratio,
                                "frac_lcb_positive": float(np.mean(acc_u)),
                                "far_conf_harmful": float(np.mean(acc_u[conf_harm])) if conf_harm.any() else None,
                                "frr_conf_beneficial": float(np.mean(~acc_u[conf_ben])) if conf_ben.any() else None,
                                "raw_band_contains_unscaled_target_frac": float(np.mean(np.abs(p_vec - y) <= 1.96 * se_vec)),
                            })

    # Empirical surrogate-gap and return-residual summaries (non-causal descriptive metrics)
    if has_heldout:
        th_gap_g1 = _col_f_first(rows, "train_heldout_surrogate_gap_g1", "decomp_overfit_g1")
        th_gap_g2 = _col_f_first(rows, "train_heldout_surrogate_gap_g2", "decomp_overfit_g2")
        gm_gap_g1 = _col_f_first(rows, "gae_mc_surrogate_gap_g1", "decomp_critic_bias_g1")
        gm_gap_g2 = _col_f_first(rows, "gae_mc_surrogate_gap_g2", "decomp_critic_bias_g2")
        res_g2 = _col_f_first(rows, "return_surrogate_residual_g2", "decomp_state_shift_vs_mc_g2")
        res_jis = _col_f_first(rows, "return_surrogate_residual_jis", "decomp_state_shift_vs_mc_jis")
        ho_comp = _col_f(rows, "ho_completed_step_frac")
        n_seg_tr = _col_f(rows, "n_episode_segments")
        n_seg_ho = _col_f(rows, "ho_n_episode_segments")
        chi2_tr = _col_f(rows, "chi2_sum_mean")
        for sl_name, mask in slices:
            idx = np.flatnonzero(mask)
            rj = res_jis[idx]
            rj_fin = rj[np.isfinite(rj)]
            c2 = chi2_tr[idx]
            c2_fin = c2[np.isfinite(c2)]
            decomposition_rows.append({
                "slice": sl_name,
                "n_checkpoints": int(idx.size),
                "mean_train_heldout_gap_g1": float(np.mean(th_gap_g1[idx])),
                "rms_train_heldout_gap_g1": float(np.sqrt(np.mean(th_gap_g1[idx] ** 2))),
                "mean_train_heldout_gap_g2": float(np.mean(th_gap_g2[idx])),
                "rms_train_heldout_gap_g2": float(np.sqrt(np.mean(th_gap_g2[idx] ** 2))),
                "rms_gae_mc_gap_g1": float(np.sqrt(np.mean(gm_gap_g1[idx] ** 2))),
                "rms_gae_mc_gap_g2": float(np.sqrt(np.mean(gm_gap_g2[idx] ** 2))),
                "rms_return_surrogate_residual_g2": float(np.sqrt(np.mean(res_g2[idx] ** 2))),
                "rms_return_surrogate_residual_jis": float(np.sqrt(np.mean(rj_fin ** 2))) if rj_fin.size > 0 else None,
                "mean_ho_completed_step_frac": float(np.mean(ho_comp[idx])),
                "mean_n_ep_segments_train": float(np.mean(n_seg_tr[idx])),
                "mean_n_ep_segments_ho": float(np.mean(n_seg_ho[idx])),
                "mean_chi2_sum": float(np.mean(c2_fin)) if c2_fin.size > 0 else None,
            })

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
    write_csv(output_dir / "mappo_oos_intervals.csv", oos_interval_rows)
    write_csv(output_dir / "mappo_eval_reliability.csv", eval_reliability_rows)
    if decomposition_rows:
        write_csv(output_dir / "mappo_decomposition.csv", decomposition_rows)

    meta = {
        "input_dir": str(input_dir),
        "target_col": target_col,
        "target_se_col": resolved_se_col,
        "n_checkpoints": len(rows),
        "n_groups": n_grp,
        "n_seed_groups": len(unique_seeds),
        "n_boot": n_boot,
        "refit_boot": b_refit_n,
        "has_heldout_decomposition": has_heldout,
        "primary_cluster_mode": primary_cluster.rstrip("_"),
        "primary_scale": primary_scale,
        "max_old_logp_replay_diff": float(np.nanmax(replay_diffs)),
        "max_ho_old_logp_replay_diff": ho_replay_max if np.isfinite(ho_replay_max) else None,
        "mean_diag_runtime_ms": float(np.nanmean(_col_f(rows, "diag_runtime_ms"))),
        "matrix_checks": matrix_checks,
    }
    (output_dir / "mappo_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    report = render_mappo_report(
        meta,
        predictive_rows,
        raw_score_rows,
        uncertainty_rows,
        oos_interval_rows=oos_interval_rows,
        eval_reliability_rows=eval_reliability_rows,
        decomposition_rows=decomposition_rows,
    )
    (output_dir / "mappo_report.md").write_text(report)
    return {
        "meta": meta,
        "predictive": predictive_rows,
        "raw_scores": raw_score_rows,
        "uncertainty": uncertainty_rows,
        "oos_intervals": oos_interval_rows,
        "eval_reliability": eval_reliability_rows,
        "decomposition": decomposition_rows,
        "report_path": str(output_dir / "mappo_report.md"),
    }


def render_mappo_report(
    meta: dict[str, Any],
    predictive_rows: list[dict[str, Any]],
    raw_score_rows: list[dict[str, Any]],
    uncertainty_rows: list[dict[str, Any]],
    oos_interval_rows: list[dict[str, Any]] | None = None,
    eval_reliability_rows: list[dict[str, Any]] | None = None,
    decomposition_rows: list[dict[str, Any]] | None = None,
) -> str:
    """Render non-prescriptive methodology-hardened H6 passive MAPPO report."""
    primary_scale = str(meta.get("primary_scale", "ho_gae" if meta.get("has_heldout_decomposition") else "raw"))
    lines = [
        "# Passive MAPPO Interaction Diagnostics Report",
        "",
        "> **Passive Instrumentation Scope**: Standard JaxMARL MAPPO optimization (clipping, GAE, critic, entropy, Adam, shuffling) was preserved identically without adaptive update rejection.",
        "",
        f"- Target: `{meta['target_col']}` paired strictly with `{meta['target_se_col']}`",
        f"- Checkpoints evaluated: **{meta['n_checkpoints']}** across **{meta['n_groups']} `(run_id, seed)` groups** and **{meta.get('n_seed_groups', 0)} shared seed groups** (`boot={meta['n_boot']}`, `refit_boot={meta.get('refit_boot', 0)}`, primary clustering=`{meta.get('primary_cluster_mode', 'env')}`, primary scale=`{primary_scale}`).",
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
        "## 1. Controlled Out-of-Sample Predictive Comparison (Run-Grouped & Leave-One-Seed-Out CV)",
        "",
        "| CV Scheme | Slice | Adv | Model | Grps | RMSE [Cond 95% CI] | d_RMSE vs M1 [Cond CI] | d_RMSE [Refit CI] | R²_OOS | r | AUROC |",
        "|---|---|---|---|---:|---|---|---|---|---:|---:|",
    ])
    for r in predictive_rows:
        if r["adv_scale"] not in ("raw", primary_scale, "ho_mc") and r["slice"] != "all_marl":
            continue
        r_ci = f"{r['rmse']:.5f} [{r['rmse_ci_lo']:.5f}, {r['rmse_ci_hi']:.5f}]" if r["rmse_ci_lo"] is not None else f"{r['rmse']:.5f}"
        d_ci = (
            f"{r['d_rmse_vs_m1']:+.5f} [{r['d_rmse_vs_m1_ci_lo']:+.5f}, {r['d_rmse_vs_m1_ci_hi']:+.5f}]"
            if r["d_rmse_vs_m1_ci_lo"] is not None
            else f"{r['d_rmse_vs_m1']:+.5f}"
        )
        ref_ci = (
            f"[{r['refit_d_rmse_vs_m1_ci_lo']:+.5f}, {r['refit_d_rmse_vs_m1_ci_hi']:+.5f}]"
            if r.get("refit_d_rmse_vs_m1_ci_lo") is not None
            else "—"
        )
        r2s = f"{r['r2_oos']:.4f}" if r["r2_oos"] is not None else "—"
        prs = f"{r['pearson_r']:.3f}" if r["pearson_r"] is not None else "—"
        aus = f"{r['auroc']:.3f}" if r["auroc"] is not None else "—"
        lines.append(
            f"| `{r['cv_scheme']}` | `{r['slice']}` | `{r['adv_scale']}` | `{r['model']}` | {r['n_groups']} | "
            f"{r_ci} | {d_ci} | {ref_ci} | {r2s} | {prs} | {aus} |"
        )

    if eval_reliability_rows:
        lines.extend([
            "",
            "## 2. Evaluation Target Signal-to-Noise & Sign Resolution",
            "",
            "| Slice | Ckpts | Target SD | Mean Eval SE | RMS Eval SE | Implied SNR | Implied r Ceiling | Conf Harm / Ben | Unresolved (%) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in eval_reliability_rows:
            lines.append(
                f"| `{r['slice']}` | {r['n_checkpoints']} | {r['target_sd']:.5f} | {r['eval_mean_se']:.5f} | "
                f"{r['eval_rms_se']:.5f} | {r['implied_signal_to_noise']:.3f} | {r['implied_corr_ceiling']:.3f} | "
                f"{r['n_conf_harmful']} / {r['n_conf_beneficial']} | {100.0 * r['unresolved_frac']:.1f}% |"
            )

    lines.extend([
        "",
        "## 3. Raw & Held-Out Diagnostic Score Correlations",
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
        "## 4. Surrogate Sampling SE (`transition_naive` vs. `env_grouped` vs. `ep_grouped`)",
        "",
        "| Slice | Scale | Estimator | Grouping | c | Mean SE | Ratio vs Trans | Frac LCB>0 (%) | FAR(conf) |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ])
    for r in uncertainty_rows:
        if r["c_penalty"] in (0.0, 1.96) and r.get("adv_scale", "raw") in ("raw", primary_scale):
            fc = f"{100.0 * r['far_conf_harmful']:.1f}%" if r["far_conf_harmful"] is not None else "—"
            lines.append(
                f"| `{r['slice']}` | `{r.get('adv_scale', 'raw')}` | `{r['estimator']}` | `{r['se_grouping']}` | {r['c_penalty']:.2f} | "
                f"{r['mean_se']:.5f} | {r['ratio_vs_trans_se']:.2f}x | {100.0 * r['frac_lcb_positive']:.1f}% | {fc} |"
            )

    if oos_interval_rows:
        lines.extend([
            "",
            f"## 5. Calibrated Out-of-Sample 95% Prediction Intervals (`all_marl`, `{primary_scale}`)",
            "",
            "| CV Scheme | Model | Normal 95% Cov | Normal Halfwidth | Conformal 95% Cov | Conformal Halfwidth |",
            "|---|---|---:|---:|---:|---:|",
        ])
        for r in oos_interval_rows:
            if r["slice"] == "all_marl" and r["adv_scale"] == primary_scale:
                nc = f"{100.0 * r['oos_pi95_normal_cov']:.1f}%" if r["oos_pi95_normal_cov"] is not None else "—"
                nh = f"{r['mean_pi95_normal_halfwidth']:.5f}" if r["mean_pi95_normal_halfwidth"] is not None else "—"
                cc = f"{100.0 * r['oos_pi95_conformal_cov']:.1f}%" if r["oos_pi95_conformal_cov"] is not None else "—"
                ch = f"{r['mean_pi95_conformal_halfwidth']:.5f}" if r["mean_pi95_conformal_halfwidth"] is not None else "—"
                lines.append(f"| `{r['cv_scheme']}` | `{r['model']}` | {nc} | {nh} | {cc} | {ch} |")

    if decomposition_rows:
        lines.extend([
            "",
            "## 6. Empirical Surrogate-Gap & Return-Residual Summary (Non-Causal Diagnostic)",
            "",
            "*Note: These empirical gaps are descriptive quantities rather than isolated causal effects; return scale mismatch, occupancy weighting ($d^{\\text{cand}}$ vs. $d^{\\text{old}}$), episode censoring/truncation, terminal value bootstrapping, and finite-sample evaluation noise all contribute. State-visitation shift is isolated causally only in Experiment A (`multistep_mdp.py`).*",
            "",
            "| Slice | Ckpts | Mean Train–HO Gap G1 | RMS Train–HO Gap G2 | RMS GAE–MC Gap G2 | RMS Return Residual (vs MC G2) | RMS Return Residual (vs MC JIS) | HO Completed Frac | Train/HO Ep Segs | Mean chi²(q||p) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in decomposition_rows:
            rj = f"{r['rms_return_surrogate_residual_jis']:.5f}" if r["rms_return_surrogate_residual_jis"] is not None else "—"
            c2 = f"{r['mean_chi2_sum']:.4f}" if r["mean_chi2_sum"] is not None else "—"
            lines.append(
                f"| `{r['slice']}` | {r['n_checkpoints']} | {r['mean_train_heldout_gap_g1']:+.5f} | {r['rms_train_heldout_gap_g2']:.5f} | "
                f"{r['rms_gae_mc_gap_g2']:.5f} | {r['rms_return_surrogate_residual_g2']:.5f} | {rj} | "
                f"{100.0 * r['mean_ho_completed_step_frac']:.1f}% | {r['mean_n_ep_segments_train']:.1f}/{r['mean_n_ep_segments_ho']:.1f} | {c2} |"
            )

    def _find(mname: str) -> dict[str, Any] | None:
        return next(
            (
                r
                for r in predictive_rows
                if r["cv_scheme"] == "run_grouped"
                and r["slice"] == "all_marl"
                and r["adv_scale"] == primary_scale
                and r["model"] == mname
            ),
            None,
        )

    def _pass(row: dict[str, Any] | None) -> bool:
        return bool(row and row["d_rmse_vs_m1_ci_hi"] is not None and row["d_rmse_vs_m1_ci_hi"] < 0.0)

    marl_m2a = _find("m2a_kl_g2")
    marl_m2b = _find("m2_kl_g1_i2")
    marl_m3a = _find("m3a_kl_cov_pp")
    marl_m3b = _find("m3b_kl_cov_pp_var")
    any_pass = any(_pass(r) for r in (marl_m2a, marl_m2b, marl_m3a, marl_m3b))
    lines.extend([
        "",
        "## 7. H6 Real-MAPPO Predictive Gate (Non-Prescriptive)",
        "",
        f"- **M2a (`KL+G2`) beats M1 (`KL+G1`) on `all_marl` (`{primary_scale}`)**: **{'PASS' if _pass(marl_m2a) else 'FAIL/INCONCLUSIVE'}**.",
        f"- **M2b (`KL+G1+I2`) beats M1 (`KL+G1`) on `all_marl` (`{primary_scale}`)**: **{'PASS' if _pass(marl_m2b) else 'FAIL/INCONCLUSIVE'}**.",
        f"- **M3a (`KL+cov_pp`) beats M1 (`KL+G1`) on `all_marl` (`{primary_scale}`)**: **{'PASS' if _pass(marl_m3a) else 'FAIL/INCONCLUSIVE'}**.",
        f"- **M3b (`KL+cov_pp+var`) beats M1 (`KL+G1`) on `all_marl` (`{primary_scale}`)**: **{'PASS' if _pass(marl_m3b) else 'FAIL/INCONCLUSIVE'}**.",
        f"- **Automated verdict**: **{'INCREMENTAL_SIGNAL_DETECTED_REVIEW_REQUIRED' if any_pass else 'NO_INCREMENTAL_SIGNAL_OVER_M1_DO_NOT_BUILD_OPTIMIZER'}**",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Analyze PR #4 / PR #4.1 passive MAPPO diagnostics.")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--bootstrap", type=int, default=1000)
    p.add_argument("--refit-boot", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--target", type=str, default="eval_diff_step_return")
    p.add_argument("--target-se", type=str, default=None)
    p.add_argument("--allow-unpaired-se", action="store_true")
    args = p.parse_args()
    out = args.output if args.output is not None else args.input / "analysis"
    res = analyze_passive_mappo(
        args.input,
        out,
        n_boot=args.bootstrap,
        seed=args.seed,
        target_col=args.target,
        target_se_col=args.target_se,
        strict_target_se=not args.allow_unpaired_se,
        refit_boot=args.refit_boot,
    )
    print(f"Wrote passive MAPPO analysis and report to {res['report_path']}")


if __name__ == "__main__":
    main()
