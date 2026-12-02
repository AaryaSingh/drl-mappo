"""Candidate-grouped out-of-sample predictive evaluation: M1 (G1 + KL) vs. M2 (G1 + KL + pair)."""
from __future__ import annotations

from typing import Any

import numpy as np

from .bootstrap import ci_bounds, make_bootstrap_weights, safe_div
from .data import CandidateTable, TrialTable


def make_candidate_folds(
    cell_ids: np.ndarray,
    n_folds: int = 5,
    seed: int = 0,
) -> np.ndarray:
    """Assign each candidate cluster to a fold stratified by cell, guaranteeing zero candidate leakage."""
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")
    n_cand = int(cell_ids.shape[0])
    rng = np.random.default_rng(seed)
    folds = np.empty(n_cand, dtype=np.int64)
    offset = 0
    for cid in np.unique(cell_ids):
        idx = np.flatnonzero(cell_ids == cid)
        perm = rng.permutation(idx)
        for pos, c_idx in enumerate(perm):
            folds[c_idx] = (offset + pos) % n_folds
        offset = (offset + idx.size) % n_folds
    return folds


def _fit_ols(X: np.ndarray, y: np.ndarray, ridge: float = 1e-12) -> np.ndarray:
    """Fit linear regression with intercept column already included in X."""
    xtx = X.T @ X + ridge * np.eye(X.shape[1])
    xty = X.T @ y
    return np.linalg.solve(xtx, xty)


def _fit_logistic(X: np.ndarray, y_bin: np.ndarray, l2: float = 1e-2, max_iter: int = 50) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit L2-regularized logistic regression via damped IRLS/Newton with backtracking line search."""
    mu = np.zeros(X.shape[1], dtype=np.float64)
    sd = np.ones(X.shape[1], dtype=np.float64)
    if X.shape[1] > 1:
        mu[1:] = np.mean(X[:, 1:], axis=0)
        raw_sd = np.std(X[:, 1:], axis=0)
        sd[1:] = np.where(raw_sd > 1e-12, raw_sd, 1.0)
    Xs = (X - mu) / sd
    Xs[:, 0] = 1.0

    pos_rate = float(np.mean(y_bin))
    w = np.zeros(Xs.shape[1], dtype=np.float64)
    w[0] = float(np.log(np.clip(pos_rate, 1e-6, 1.0 - 1e-6) / (1.0 - np.clip(pos_rate, 1e-6, 1.0 - 1e-6))))
    if pos_rate <= 0.0 or pos_rate >= 1.0:
        return w, mu, sd

    reg = np.full(Xs.shape[1], l2, dtype=np.float64)
    reg[0] = 0.0
    n = float(Xs.shape[0])
    eye = np.eye(Xs.shape[1], dtype=np.float64)

    def obj(wv: np.ndarray) -> tuple[float, np.ndarray]:
        z = np.clip(Xs @ wv, -30.0, 30.0)
        loss = float(np.mean(np.logaddexp(0.0, z) - y_bin * z)) + 0.5 * float(np.sum(reg * (wv ** 2)))
        p = 1.0 / (1.0 + np.exp(-z))
        return loss, p

    cur_loss, p = obj(w)
    for _ in range(max_iter):
        grad = (Xs.T @ (p - y_bin)) / n + reg * w
        if float(np.linalg.norm(grad)) < 1e-8:
            break
        wt = np.maximum(p * (1.0 - p), 1e-9)
        hess = (Xs.T * wt) @ Xs / n + np.diag(reg) + 1e-8 * eye
        step = np.linalg.solve(hess, grad)
        directional = float(grad @ (-step))
        if directional >= 0.0:
            break
        lr = 1.0
        accepted = False
        while lr >= 1e-4:
            cand_w = w - lr * step
            cand_loss, cand_p = obj(cand_w)
            if cand_loss <= cur_loss + 1e-4 * lr * directional:
                w, cur_loss, p = cand_w, cand_loss, cand_p
                accepted = True
                break
            lr *= 0.5
        if not accepted or float(np.linalg.norm(lr * step)) < 1e-8:
            break
    return w, mu, sd


def _predict_logistic(X: np.ndarray, w: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    Xs = (X - mu) / sd
    Xs[:, 0] = 1.0
    z = np.clip(Xs @ w, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _auroc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    pos = y_true > 0.5
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    # Average ranks for ties
    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    ranks = np.empty_like(sorted_scores, dtype=np.float64)
    i = 0
    n = sorted_scores.size
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    inv_ranks = np.empty_like(ranks)
    inv_ranks[order] = ranks
    sum_pos_ranks = float(inv_ranks[pos].sum())
    return float((sum_pos_ranks - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg))


def _auprc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    pos = y_true > 0.5
    n_pos = int(pos.sum())
    if n_pos == 0:
        return None
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    prec = tp / np.arange(1, y_sorted.size + 1, dtype=np.float64)
    return float(np.sum(prec * y_sorted) / n_pos)


def _ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(y_true.size)
    for b in range(n_bins):
        if b == n_bins - 1:
            mask = (y_prob >= edges[b]) & (y_prob <= edges[b + 1])
        else:
            mask = (y_prob >= edges[b]) & (y_prob < edges[b + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return float(ece)


def _calibration_line(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float | None, float | None]:
    v = float(np.var(y_pred))
    if v <= 1e-18:
        return None, None
    ym = float(np.mean(y_true))
    pm = float(np.mean(y_pred))
    slope = float(np.mean((y_pred - pm) * (y_true - ym)) / v)
    intercept = float(ym - slope * pm)
    return intercept, slope


def _build_feature_matrices(trials: TrialTable) -> dict[str, np.ndarray]:
    ones = np.ones(trials.n_rows, dtype=np.float64)
    return {
        "m0_kl": np.column_stack([ones, trials.team_kl]),
        "m1_g1_kl": np.column_stack([ones, trials.g1, trials.team_kl]),
        "m2_g1_kl_pair": np.column_stack([ones, trials.g1, trials.team_kl, trials.pair]),
    }


def _cross_val_predict(
    X_dict: dict[str, np.ndarray],
    y: np.ndarray,
    y_harm: np.ndarray,
    row_folds: np.ndarray,
    row_subset: np.ndarray,
    n_folds: int,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Run candidate-grouped K-fold CV strictly within row_subset."""
    sub_idx = np.flatnonzero(row_subset)
    reg_oof = {k: np.full(sub_idx.size, np.nan, dtype=np.float64) for k in X_dict}
    prob_oof = {k: np.full(sub_idx.size, np.nan, dtype=np.float64) for k in X_dict}

    sub_folds = row_folds[sub_idx]
    for fold in range(n_folds):
        test_loc = sub_folds == fold
        train_loc = ~test_loc
        if not test_loc.any() or not train_loc.any():
            continue
        train_rows = sub_idx[train_loc]
        test_rows = sub_idx[test_loc]
        y_tr = y[train_rows]
        yh_tr = y_harm[train_rows]

        for mname, X in X_dict.items():
            beta = _fit_ols(X[train_rows], y_tr)
            reg_oof[mname][test_loc] = X[test_rows] @ beta

            w, mu, sd = _fit_logistic(X[train_rows], yh_tr)
            prob_oof[mname][test_loc] = _predict_logistic(X[test_rows], w, mu, sd)

    return reg_oof, prob_oof


def _summarize_oof_slice(
    fit_scope: str,
    stratum_name: str,
    stratum_value: str,
    row_idx: np.ndarray,
    trials: TrialTable,
    cand: CandidateTable,
    row_to_cand: np.ndarray,
    boot_weights: np.ndarray,
    reg_preds: dict[str, np.ndarray],
    prob_preds: dict[str, np.ndarray],
    tol: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute held-out regression, classification, and calibration metrics with cluster CIs."""
    if row_idx.size == 0:
        return [], []

    y = trials.true_gain[row_idx]
    harm = y < -tol
    ben = y > tol
    y_harm = harm.astype(np.float64)

    # Map slice rows to candidate clusters within slice
    cands_in_slice, local_inv = np.unique(row_to_cand[row_idx], return_inverse=True)
    n_c = int(cands_in_slice.size)
    w = boot_weights[:, cands_in_slice] if boot_weights.shape[0] > 0 else np.empty((0, n_c))
    has_boot = w.shape[0] > 0

    n_b_cand = np.bincount(local_inv, minlength=n_c).astype(np.float64)
    n_h_cand = np.bincount(local_inv, weights=harm.astype(np.float64), minlength=n_c)
    n_ben_cand = np.bincount(local_inv, weights=ben.astype(np.float64), minlength=n_c)

    if has_boot:
        b_batches = w @ n_b_cand
        b_harm = w @ n_h_cand
        b_ben = w @ n_ben_cand
    else:
        b_batches = b_harm = b_ben = np.empty(0)

    harm_cands = int(cand.is_harmful_cand[cands_in_slice].sum())
    ben_cands = int(cand.is_beneficial_cand[cands_in_slice].sum())
    var_y = float(np.var(y))

    all_preds = {
        **reg_preds,
        "raw_g1": trials.g1[row_idx],
        "raw_g2": trials.g2[row_idx],
    }

    metric_rows: list[dict[str, Any]] = []
    boot_arrays: dict[str, dict[str, np.ndarray]] = {}
    cand_arrays: dict[str, dict[str, np.ndarray]] = {}
    point_summary: dict[str, dict[str, float | None]] = {}

    for mname, pred in all_preds.items():
        valid = np.isfinite(pred)
        if not valid.all():
            continue
        err = pred - y
        sq_err = err ** 2
        abs_err = np.abs(err)
        acc = pred >= -tol

        mse = float(np.mean(sq_err))
        rmse = float(np.sqrt(mse))
        mae = float(np.mean(abs_err))
        r2_oos = float(1.0 - mse / var_y) if var_y > 1e-18 else None
        cal_int, cal_slope = _calibration_line(y, pred)
        far = float(np.mean(acc[harm])) if harm.any() else None
        frr = float(np.mean(~acc[ben])) if ben.any() else None
        bal_acc = (
            float(0.5 * ((1.0 - far) + (1.0 - frr)))
            if (far is not None and frr is not None)
            else None
        )

        # Probabilistic classification metrics when logistic predictions are available
        if mname in prob_preds and np.isfinite(prob_preds[mname]).all():
            p_h = np.clip(prob_preds[mname], 1e-15, 1.0 - 1e-15)
            brier = float(np.mean((p_h - y_harm) ** 2))
            log_loss = float(-np.mean(y_harm * np.log(p_h) + (1.0 - y_harm) * np.log(1.0 - p_h)))
            auroc = _auroc(y_harm, p_h)
            auprc = _auprc(y_harm, p_h)
            ece = _ece(y_harm, p_h)
            c_brier = np.bincount(local_inv, weights=(p_h - y_harm) ** 2, minlength=n_c)
            c_ll = np.bincount(
                local_inv,
                weights=-(y_harm * np.log(p_h) + (1.0 - y_harm) * np.log(1.0 - p_h)),
                minlength=n_c,
            )
        else:
            brier = log_loss = auroc = auprc = ece = None
            c_brier = c_ll = None

        c_sq = np.bincount(local_inv, weights=sq_err, minlength=n_c)
        c_ae = np.bincount(local_inv, weights=abs_err, minlength=n_c)
        c_fa = np.bincount(local_inv, weights=(harm & acc).astype(np.float64), minlength=n_c)
        c_fr = np.bincount(local_inv, weights=(ben & ~acc).astype(np.float64), minlength=n_c)

        cand_arrays[mname] = {"sq": c_sq, "ae": c_ae}
        if has_boot:
            b_rmse = np.sqrt(safe_div(w @ c_sq, b_batches))
            b_mae = safe_div(w @ c_ae, b_batches)
            b_far = safe_div(w @ c_fa, b_harm)
            b_frr = safe_div(w @ c_fr, b_ben)
            b_brier = safe_div(w @ c_brier, b_batches) if c_brier is not None else np.empty(0)
            b_ll = safe_div(w @ c_ll, b_batches) if c_ll is not None else np.empty(0)
        else:
            b_rmse = b_mae = b_far = b_frr = b_brier = b_ll = np.empty(0)

        boot_arrays[mname] = {
            "rmse": b_rmse,
            "mae": b_mae,
            "far": b_far,
            "frr": b_frr,
            "brier": b_brier,
            "log_loss": b_ll,
        }
        point_summary[mname] = {
            "rmse": rmse,
            "mae": mae,
            "far": far,
            "frr": frr,
            "brier": brier,
            "log_loss": log_loss,
            "auroc": auroc,
        }

        rmse_lo, rmse_hi = ci_bounds(b_rmse)
        mae_lo, mae_hi = ci_bounds(b_mae)
        far_lo, far_hi = ci_bounds(b_far) if far is not None else (None, None)
        frr_lo, frr_hi = ci_bounds(b_frr) if frr is not None else (None, None)
        brier_lo, brier_hi = ci_bounds(b_brier) if brier is not None else (None, None)
        ll_lo, ll_hi = ci_bounds(b_ll) if log_loss is not None else (None, None)

        metric_rows.append({
            "fit_scope": fit_scope,
            "stratum": stratum_name,
            "value": stratum_value,
            "model": mname,
            "n_candidates": n_c,
            "n_batches": int(row_idx.size),
            "harmful_candidates": harm_cands,
            "beneficial_candidates": ben_cands,
            "rmse": rmse,
            "rmse_ci_lo": rmse_lo,
            "rmse_ci_hi": rmse_hi,
            "mae": mae,
            "mae_ci_lo": mae_lo,
            "mae_ci_hi": mae_hi,
            "r2_oos": r2_oos,
            "cal_intercept": cal_int,
            "cal_slope": cal_slope,
            "far": far,
            "far_ci_lo": far_lo,
            "far_ci_hi": far_hi,
            "frr": frr,
            "frr_ci_lo": frr_lo,
            "frr_ci_hi": frr_hi,
            "balanced_acc": bal_acc,
            "auroc": auroc,
            "auprc": auprc,
            "brier": brier,
            "brier_ci_lo": brier_lo,
            "brier_ci_hi": brier_hi,
            "log_loss": log_loss,
            "log_loss_ci_lo": ll_lo,
            "log_loss_ci_hi": ll_hi,
            "ece": ece,
        })

    paired_rows: list[dict[str, Any]] = []
    if "m2_g1_kl_pair" in point_summary and "m1_g1_kl" in point_summary:
        p2 = point_summary["m2_g1_kl_pair"]
        p1 = point_summary["m1_g1_kl"]
        b2 = boot_arrays["m2_g1_kl_pair"]
        b1 = boot_arrays["m1_g1_kl"]

        d_rmse = float(p2["rmse"] - p1["rmse"])  # type: ignore[operator]
        d_mae = float(p2["mae"] - p1["mae"])  # type: ignore[operator]
        d_far = float(p2["far"] - p1["far"]) if (p2["far"] is not None and p1["far"] is not None) else None
        d_brier = float(p2["brier"] - p1["brier"]) if (p2["brier"] is not None and p1["brier"] is not None) else None
        d_ll = float(p2["log_loss"] - p1["log_loss"]) if (p2["log_loss"] is not None and p1["log_loss"] is not None) else None
        d_auroc = float(p2["auroc"] - p1["auroc"]) if (p2["auroc"] is not None and p1["auroc"] is not None) else None

        if has_boot:
            drmse_lo, drmse_hi = ci_bounds(b2["rmse"] - b1["rmse"])
            dmae_lo, dmae_hi = ci_bounds(b2["mae"] - b1["mae"])
            dfar_lo, dfar_hi = ci_bounds(b2["far"] - b1["far"]) if d_far is not None else (None, None)
            dbrier_lo, dbrier_hi = ci_bounds(b2["brier"] - b1["brier"]) if d_brier is not None else (None, None)
            dll_lo, dll_hi = ci_bounds(b2["log_loss"] - b1["log_loss"]) if d_ll is not None else (None, None)
        else:
            drmse_lo = drmse_hi = dmae_lo = dmae_hi = dfar_lo = dfar_hi = dbrier_lo = dbrier_hi = dll_lo = dll_hi = None

        paired_rows.append({
            "fit_scope": fit_scope,
            "stratum": stratum_name,
            "value": stratum_value,
            "comparison": "m2_vs_m1",
            "n_candidates": n_c,
            "n_batches": int(row_idx.size),
            "harmful_candidates": harm_cands,
            "d_rmse": d_rmse,
            "d_rmse_ci_lo": drmse_lo,
            "d_rmse_ci_hi": drmse_hi,
            "d_mae": d_mae,
            "d_mae_ci_lo": dmae_lo,
            "d_mae_ci_hi": dmae_hi,
            "d_far": d_far,
            "d_far_ci_lo": dfar_lo,
            "d_far_ci_hi": dfar_hi,
            "d_brier": d_brier,
            "d_brier_ci_lo": dbrier_lo,
            "d_brier_ci_hi": dbrier_hi,
            "d_log_loss": d_ll,
            "d_log_loss_ci_lo": dll_lo,
            "d_log_loss_ci_hi": dll_hi,
            "d_auroc": d_auroc,
        })

    return metric_rows, paired_rows


def evaluate_heldout_models(
    trials: TrialTable,
    cand: CandidateTable,
    boot_weights: np.ndarray,
    strata_specs: list[tuple[str, str, np.ndarray, np.ndarray]],
    n_folds: int = 5,
    seed: int = 0,
    tol: float = 1e-10,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate M1 (G1 + KL) vs. M2 (G1 + KL + pair) on strictly candidate-grouped CV folds."""
    cand_folds = make_candidate_folds(cand.cell_ids, n_folds=n_folds, seed=seed)
    _, row_to_cand = np.unique(trials.trial, return_inverse=True)
    row_folds = cand_folds[row_to_cand]

    # Assert zero candidate leakage across folds
    for f in range(n_folds):
        tr_cands = set(trials.trial[row_folds != f].tolist())
        te_cands = set(trials.trial[row_folds == f].tolist())
        if tr_cands & te_cands:
            raise AssertionError("Candidate leakage detected between training and evaluation folds")

    X_dict = _build_feature_matrices(trials)
    y = trials.true_gain
    y_harm = (y < -tol).astype(np.float64)

    # 1. Global fit across all training candidates, evaluated overall and by stratum
    all_mask = np.ones(trials.n_rows, dtype=bool)
    g_reg_oof, g_prob_oof = _cross_val_predict(X_dict, y, y_harm, row_folds, all_mask, n_folds)

    metric_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []

    for s_name, s_val, cm, rm in strata_specs:
        if s_name in ("agents_x_kl", "regime_x_kl"):
            continue
        idx = np.flatnonzero(rm)
        reg_sub = {k: v[idx] for k, v in g_reg_oof.items()}
        prob_sub = {k: v[idx] for k, v in g_prob_oof.items()}
        m_r, p_r = _summarize_oof_slice(
            "global", s_name, s_val, idx, trials, cand, row_to_cand, boot_weights, reg_sub, prob_sub, tol
        )
        metric_rows.extend(m_r)
        paired_rows.extend(p_r)

        # 2. Within-stratum fit on major strata (tailoring slope to regime/size/coupling/direction)
        if s_name in ("regime", "agents", "coupling", "topology", "direction") and int(cm.sum()) >= 2 * n_folds:
            s_reg_oof, s_prob_oof = _cross_val_predict(X_dict, y, y_harm, row_folds, rm, n_folds)
            m_w, p_w = _summarize_oof_slice(
                "within_stratum", s_name, s_val, idx, trials, cand, row_to_cand, boot_weights, s_reg_oof, s_prob_oof, tol
            )
            metric_rows.extend(m_w)
            paired_rows.extend(p_w)

    return metric_rows, paired_rows
