"""Adaptive and fixed interaction-shrinkage estimators G_lambda = G1 + lambda * pair."""
from __future__ import annotations

from typing import Any

import numpy as np

from .bootstrap import ci_bounds, make_bootstrap_weights, safe_div
from .data import TrialTable

SHRINKAGE_ESTIMATORS = (
    "g1",
    "shrink_025",
    "shrink_050",
    "shrink_075",
    "g2",
    "adaptive_eb",
    "adaptive_learned",
    "oracle_fitted",
)

FIXED_LAMBDAS = {
    "g1": 0.0,
    "shrink_025": 0.25,
    "shrink_050": 0.50,
    "shrink_075": 0.75,
    "g2": 1.0,
}


def _observable_features(trials: TrialTable) -> np.ndarray:
    """Construct observable batch features (no oracle/game labels) for adaptive shrinkage."""
    eps = 1e-18
    se2 = trials.pair_se ** 2
    p2 = trials.pair ** 2
    z2 = p2 / (se2 + eps)
    eb_proxy = np.maximum(0.0, 1.0 - se2 / (p2 + eps))
    return np.column_stack([
        np.ones(trials.n_rows, dtype=np.float64),
        eb_proxy,
        np.log1p(np.minimum(z2, 1e6)),
        np.log1p(trials.team_kl),
        np.log(trials.agents.astype(np.float64)),
        trials.pair_se,
        np.abs(trials.g1),
    ])


def fit_eb_shrinkage(
    g1: np.ndarray,
    pair: np.ndarray,
    pair_se: np.ndarray,
    y_true: np.ndarray,
    sample_weights: np.ndarray | None = None,
) -> float:
    """Fit positive-part Empirical-Bayes shrinkage multiplier alpha on training candidates only."""
    eps = 1e-18
    se2 = pair_se ** 2
    p2 = pair ** 2 + eps
    e1 = g1 - y_true
    sw = np.ones_like(e1) if sample_weights is None else sample_weights

    best_alpha = 1.0
    best_mse = float("inf")
    for alpha in np.linspace(0.0, 4.0, 81):
        lam = np.clip(1.0 - alpha * se2 / p2, 0.0, 1.0)
        mse = float(np.average((e1 + lam * pair) ** 2, weights=sw))
        if mse < best_mse:
            best_mse = mse
            best_alpha = float(alpha)
    return best_alpha


def predict_eb_shrinkage(pair: np.ndarray, pair_se: np.ndarray, alpha: float) -> np.ndarray:
    """Predict positive-part James-Stein / EB shrinkage weights in [0, 1]."""
    eps = 1e-18
    return np.clip(1.0 - alpha * (pair_se ** 2) / (pair ** 2 + eps), 0.0, 1.0)


def fit_learned_gate(
    X_raw: np.ndarray,
    g1: np.ndarray,
    pair: np.ndarray,
    y_true: np.ndarray,
    sample_weights: np.ndarray | None = None,
    l2: float = 1e-3,
    max_iter: int = 50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit observable-feature logistic gate lambda_theta(x) in (0, 1) via damped Gauss-Newton."""
    mu = np.zeros(X_raw.shape[1], dtype=np.float64)
    sd = np.ones(X_raw.shape[1], dtype=np.float64)
    if X_raw.shape[1] > 1:
        mu[1:] = np.mean(X_raw[:, 1:], axis=0)
        raw_sd = np.std(X_raw[:, 1:], axis=0)
        sd[1:] = np.where(raw_sd > 1e-12, raw_sd, 1.0)
    Xs = (X_raw - mu) / sd
    Xs[:, 0] = 1.0

    sw = np.ones(Xs.shape[0], dtype=np.float64) if sample_weights is None else sample_weights.astype(np.float64)
    sw = sw / np.sum(sw)

    theta = np.zeros(Xs.shape[1], dtype=np.float64)
    e1 = g1 - y_true
    reg = np.full(Xs.shape[1], l2, dtype=np.float64)
    reg[0] = 0.0

    def loss_fn(th: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        z = np.clip(Xs @ th, -20.0, 20.0)
        lam = 1.0 / (1.0 + np.exp(-z))
        res = e1 + lam * pair
        val = 0.5 * float(np.sum(sw * (res ** 2))) + 0.5 * float(np.sum(reg * (th ** 2)))
        return val, lam, res

    cur_loss, lam, res = loss_fn(theta)
    eye = np.eye(Xs.shape[1], dtype=np.float64)
    for _ in range(max_iter):
        jac = (pair * lam * (1.0 - lam))[:, None] * Xs
        grad = (jac.T @ (sw * res)) + reg * theta
        if float(np.linalg.norm(grad)) < 1e-9:
            break
        hess = (jac.T * sw) @ jac + np.diag(reg) + 1e-4 * eye
        step = np.linalg.solve(hess, grad)
        directional = float(grad @ (-step))
        if directional >= 0.0:
            break

        lr = 1.0
        accepted = False
        while lr >= 1e-4:
            cand_th = theta - lr * step
            cand_loss, cand_lam, cand_res = loss_fn(cand_th)
            if cand_loss <= cur_loss + 1e-4 * lr * directional:
                theta, cur_loss, lam, res = cand_th, cand_loss, cand_lam, cand_res
                accepted = True
                break
            lr *= 0.5
        if not accepted or float(np.linalg.norm(lr * step)) < 1e-8:
            break

    return theta, mu, sd


def predict_learned_gate(X_raw: np.ndarray, theta: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    Xs = (X_raw - mu) / sd
    Xs[:, 0] = 1.0
    z = np.clip(Xs @ theta, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z))


def fit_oracle_stratum_lambdas(
    trials: TrialTable,
    train_mask: np.ndarray,
) -> tuple[dict[tuple[Any, ...], float], float]:
    """Diagnostic upper reference: fit MSE-optimal lambda* = clip(-E[e1*pair]/E[pair^2], 0, 1) on train."""
    idx = np.flatnonzero(train_mask)
    e1 = trials.g1[idx] - trials.true_gain[idx]
    p = trials.pair[idx]
    denom_all = float(np.mean(p ** 2))
    global_lam = float(np.clip(-np.mean(e1 * p) / denom_all, 0.0, 1.0)) if denom_all > 1e-18 else 0.0

    strata_map: dict[tuple[Any, ...], list[int]] = {}
    for pos, r_idx in enumerate(idx):
        key = (
            int(trials.agents[r_idx]),
            float(trials.coupling[r_idx]),
            float(trials.triple[r_idx]),
            float(trials.kl_target[r_idx]),
            str(trials.direction[r_idx]),
        )
        strata_map.setdefault(key, []).append(pos)

    lam_map: dict[tuple[Any, ...], float] = {}
    for key, pos_list in strata_map.items():
        arr = np.asarray(pos_list, dtype=np.int64)
        denom = float(np.mean(p[arr] ** 2))
        lam_map[key] = float(np.clip(-np.mean(e1[arr] * p[arr]) / denom, 0.0, 1.0)) if denom > 1e-18 else global_lam
    return lam_map, global_lam


def predict_oracle_stratum_lambdas(
    trials: TrialTable,
    eval_mask: np.ndarray,
    lam_map: dict[tuple[Any, ...], float],
    fallback: float,
) -> np.ndarray:
    idx = np.flatnonzero(eval_mask)
    out = np.empty(idx.size, dtype=np.float64)
    for pos, r_idx in enumerate(idx):
        key = (
            int(trials.agents[r_idx]),
            float(trials.coupling[r_idx]),
            float(trials.triple[r_idx]),
            float(trials.kl_target[r_idx]),
            str(trials.direction[r_idx]),
        )
        out[pos] = lam_map.get(key, fallback)
    return out


def evaluate_shrinkage_split(
    trials: TrialTable,
    train_mask: np.ndarray,
    eval_mask: np.ndarray,
    n_boot: int = 1000,
    seed: int = 0,
    tol: float = 1e-10,
    min_support_candidates: int = 20,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fit adaptive & oracle shrinkage strictly on train_mask and evaluate strictly on eval_mask."""
    tr_cands = set(trials.trial[train_mask].tolist())
    ev_cands = set(trials.trial[eval_mask].tolist())
    if tr_cands & ev_cands:
        raise AssertionError("Candidate leakage detected between train_mask and eval_mask")

    # Fit adaptive estimators on the balanced factorial training subset when gradient_overshoot is present
    # so oversampled N<=4, c=2 overshoot candidates do not bias the learned gate against N>=16/additive.
    if trials.suite is not None and (train_mask & (trials.suite != "gradient_overshoot")).any():
        fit_mask = train_mask & (trials.suite != "gradient_overshoot")
    else:
        fit_mask = train_mask

    X_obs = _observable_features(trials)
    alpha_eb = fit_eb_shrinkage(
        trials.g1[fit_mask], trials.pair[fit_mask], trials.pair_se[fit_mask], trials.true_gain[fit_mask]
    )
    theta, mu, sd = fit_learned_gate(
        X_obs[fit_mask], trials.g1[fit_mask], trials.pair[fit_mask], trials.true_gain[fit_mask]
    )
    lam_map, global_oracle_lam = fit_oracle_stratum_lambdas(trials, train_mask)

    eval_idx = np.flatnonzero(eval_mask)
    g1_ev = trials.g1[eval_idx]
    pair_ev = trials.pair[eval_idx]
    pair_se_ev = trials.pair_se[eval_idx]
    y_ev = trials.true_gain[eval_idx]

    lambdas: dict[str, np.ndarray] = {
        name: np.full(eval_idx.size, lam_val, dtype=np.float64)
        for name, lam_val in FIXED_LAMBDAS.items()
    }
    lambdas["adaptive_eb"] = predict_eb_shrinkage(pair_ev, pair_se_ev, alpha_eb)
    lambdas["adaptive_learned"] = predict_learned_gate(X_obs[eval_idx], theta, mu, sd)
    lambdas["oracle_fitted"] = predict_oracle_stratum_lambdas(trials, eval_mask, lam_map, global_oracle_lam)

    preds = {name: g1_ev + lam * pair_ev for name, lam in lambdas.items()}

    unique_ev_cands, local_inv = np.unique(trials.trial[eval_idx], return_inverse=True)
    n_c = int(unique_ev_cands.size)
    first_pos = np.array([int(np.flatnonzero(local_inv == c)[0]) for c in range(n_c)], dtype=np.int64)
    ev_cells = [
        (
            int(trials.agents[eval_idx[p]]),
            str(trials.topology[eval_idx[p]]),
            float(trials.coupling[eval_idx[p]]),
            float(trials.triple[eval_idx[p]]),
            float(trials.kl_target[eval_idx[p]]),
            str(trials.direction[eval_idx[p]]),
        )
        for p in first_pos
    ]
    cell_id_map = {k: i for i, k in enumerate(sorted(set(ev_cells)))}
    ev_cell_ids = np.array([cell_id_map[k] for k in ev_cells], dtype=np.int64)
    boot_w = make_bootstrap_weights(ev_cell_ids, n_boot=n_boot, seed=seed, stratify_by_cell=True)

    harm_row = y_ev < -tol
    ben_row = y_ev > tol
    is_harm_cand = (y_ev[first_pos] < -tol).astype(np.int64)
    is_ben_cand = (y_ev[first_pos] > tol).astype(np.int64)

    # Keep sample_sweep + large_teams as matched factorial basis (excluding oversampled gradient_overshoot)
    if trials.suite is not None and (trials.suite[eval_idx] != "gradient_overshoot").any():
        fact_mask = trials.suite[eval_idx] != "gradient_overshoot"
    else:
        fact_mask = np.ones(eval_idx.size, dtype=bool)

    strata: list[tuple[str, str, np.ndarray]] = [("overall", "all", fact_mask)]
    if trials.suite is not None:
        if (~fact_mask).any():
            strata.append(("overall_including_overshoot", "all", np.ones(eval_idx.size, dtype=bool)))
        for sv in sorted({str(x) for x in trials.suite[eval_idx]}):
            strata.append(("suite", sv, trials.suite[eval_idx] == sv))
    if trials.samples is not None:
        for m_val in sorted({int(x) for x in trials.samples[eval_idx[fact_mask]]}):
            strata.append(("samples", str(m_val), fact_mask & (trials.samples[eval_idx] == m_val)))
    for n_val in sorted({int(x) for x in trials.agents[eval_idx[fact_mask]]}):
        strata.append(("agents", str(n_val), fact_mask & (trials.agents[eval_idx] == n_val)))
    for c_val in sorted({float(x) for x in trials.coupling[eval_idx[fact_mask]]}):
        strata.append(("coupling", str(c_val), fact_mask & (trials.coupling[eval_idx] == c_val)))
    for d_val in sorted({str(x) for x in trials.direction[eval_idx[fact_mask]]}):
        strata.append(("direction", d_val, fact_mask & (trials.direction[eval_idx] == d_val)))
    for kl_val in sorted({float(x) for x in trials.kl_target[eval_idx[fact_mask]]}):
        strata.append(("kl_target", str(kl_val), fact_mask & (trials.kl_target[eval_idx] == kl_val)))

    c_ev = trials.coupling[eval_idx]
    t_ev = trials.triple[eval_idx]
    n_ev = trials.agents[eval_idx]
    for r_lbl, r_mask in [
        ("additive (c=0,t=0)", fact_mask & (c_ev == 0.0) & (t_ev == 0.0)),
        ("pairwise (c>0,t=0)", fact_mask & (c_ev > 0.0) & (t_ev == 0.0)),
        ("threeway_n>=4 (t>0,N>=4)", fact_mask & (t_ev > 0.0) & (n_ev >= 4)),
    ]:
        if r_mask.any():
            strata.append(("regime", r_lbl, r_mask))

    rows_out: list[dict[str, Any]] = []
    for s_name, s_val, s_mask in strata:
        loc_r = np.flatnonzero(s_mask)
        if loc_r.size == 0:
            continue
        c_sub, c_inv = np.unique(local_inv[loc_r], return_inverse=True)
        w = boot_w[:, c_sub] if n_boot > 0 else np.empty((0, c_sub.size))
        has_boot = w.shape[0] > 0

        n_b_c = np.bincount(c_inv, minlength=c_sub.size).astype(np.float64)
        n_h_c = np.bincount(c_inv, weights=harm_row[loc_r].astype(np.float64), minlength=c_sub.size)
        n_ben_c = np.bincount(c_inv, weights=ben_row[loc_r].astype(np.float64), minlength=c_sub.size)
        if has_boot:
            b_batches = w @ n_b_c
            b_harm = w @ n_h_c
            b_ben = w @ n_ben_c
        else:
            b_batches = b_harm = b_ben = np.empty(0)

        harm_cands = int(is_harm_cand[c_sub].sum())
        ben_cands = int(is_ben_cand[c_sub].sum())
        tot_harm = int(harm_row[loc_r].sum())
        tot_ben = int(ben_row[loc_r].sum())

        err_g1 = preds["g1"][loc_r] - y_ev[loc_r]
        err_g2 = preds["g2"][loc_r] - y_ev[loc_r]
        rmse_g1 = float(np.sqrt(np.mean(err_g1 ** 2)))
        rmse_g2 = float(np.sqrt(np.mean(err_g2 ** 2)))
        mae_g1 = float(np.mean(np.abs(err_g1)))
        mae_g2 = float(np.mean(np.abs(err_g2)))
        far_g1 = float(np.mean((preds["g1"][loc_r] >= -tol)[harm_row[loc_r]])) if tot_harm > 0 else None
        far_g2 = float(np.mean((preds["g2"][loc_r] >= -tol)[harm_row[loc_r]])) if tot_harm > 0 else None

        if has_boot:
            b_rmse_g1 = np.sqrt(safe_div(w @ np.bincount(c_inv, weights=err_g1 ** 2, minlength=c_sub.size), b_batches))
            b_rmse_g2 = np.sqrt(safe_div(w @ np.bincount(c_inv, weights=err_g2 ** 2, minlength=c_sub.size), b_batches))
            b_mae_g1 = safe_div(w @ np.bincount(c_inv, weights=np.abs(err_g1), minlength=c_sub.size), b_batches)
            b_mae_g2 = safe_div(w @ np.bincount(c_inv, weights=np.abs(err_g2), minlength=c_sub.size), b_batches)
        else:
            b_rmse_g1 = b_rmse_g2 = b_mae_g1 = b_mae_g2 = np.empty(0)

        for est in SHRINKAGE_ESTIMATORS:
            pred = preds[est][loc_r]
            lam = lambdas[est][loc_r]
            err = pred - y_ev[loc_r]
            acc = pred >= -tol
            rmse = float(np.sqrt(np.mean(err ** 2)))
            mae = float(np.mean(np.abs(err)))
            bias = float(np.mean(err))
            far = float(np.mean(acc[harm_row[loc_r]])) if tot_harm > 0 else None
            frr = float(np.mean(~acc[ben_row[loc_r]])) if tot_ben > 0 else None

            if has_boot:
                b_rmse = np.sqrt(safe_div(w @ np.bincount(c_inv, weights=err ** 2, minlength=c_sub.size), b_batches))
                b_mae = safe_div(w @ np.bincount(c_inv, weights=np.abs(err), minlength=c_sub.size), b_batches)
                b_far = safe_div(w @ np.bincount(c_inv, weights=(harm_row[loc_r] & acc).astype(np.float64), minlength=c_sub.size), b_harm)
                b_frr = safe_div(w @ np.bincount(c_inv, weights=(ben_row[loc_r] & ~acc).astype(np.float64), minlength=c_sub.size), b_ben)
                d_r1_lo, d_r1_hi = ci_bounds(b_rmse - b_rmse_g1)
                d_r2_lo, d_r2_hi = ci_bounds(b_rmse - b_rmse_g2)
                d_m1_lo, d_m1_hi = ci_bounds(b_mae - b_mae_g1)
                d_m2_lo, d_m2_hi = ci_bounds(b_mae - b_mae_g2)
            else:
                b_rmse = b_mae = b_far = b_frr = np.empty(0)
                d_r1_lo = d_r1_hi = d_r2_lo = d_r2_hi = d_m1_lo = d_m1_hi = d_m2_lo = d_m2_hi = None

            rmse_lo, rmse_hi = ci_bounds(b_rmse)
            mae_lo, mae_hi = ci_bounds(b_mae)
            far_lo, far_hi = ci_bounds(b_far) if far is not None else (None, None)
            frr_lo, frr_hi = ci_bounds(b_frr) if frr is not None else (None, None)

            rows_out.append({
                "stratum": s_name,
                "value": s_val,
                "estimator": est,
                "n_candidates": int(c_sub.size),
                "n_batches": int(loc_r.size),
                "harmful_candidates": harm_cands,
                "beneficial_candidates": ben_cands,
                "harmful_batches": tot_harm,
                "beneficial_batches": tot_ben,
                "far_low_support": 0 < harm_cands < min_support_candidates,
                "mean_lambda": float(np.mean(lam)),
                "rmse": rmse,
                "rmse_ci_lo": rmse_lo,
                "rmse_ci_hi": rmse_hi,
                "mae": mae,
                "mae_ci_lo": mae_lo,
                "mae_ci_hi": mae_hi,
                "bias": bias,
                "far": far,
                "far_ci_lo": far_lo,
                "far_ci_hi": far_hi,
                "frr": frr,
                "frr_ci_lo": frr_lo,
                "frr_ci_hi": frr_hi,
                "d_rmse_vs_g1": rmse - rmse_g1,
                "d_rmse_vs_g1_ci_lo": d_r1_lo,
                "d_rmse_vs_g1_ci_hi": d_r1_hi,
                "d_rmse_vs_g2": rmse - rmse_g2,
                "d_rmse_vs_g2_ci_lo": d_r2_lo,
                "d_rmse_vs_g2_ci_hi": d_r2_hi,
                "d_mae_vs_g1": mae - mae_g1,
                "d_mae_vs_g1_ci_lo": d_m1_lo,
                "d_mae_vs_g1_ci_hi": d_m1_hi,
                "d_mae_vs_g2": mae - mae_g2,
                "d_mae_vs_g2_ci_lo": d_m2_lo,
                "d_mae_vs_g2_ci_hi": d_m2_hi,
                "d_far_vs_g1": (far - far_g1) if (far is not None and far_g1 is not None) else None,
                "d_far_vs_g2": (far - far_g2) if (far is not None and far_g2 is not None) else None,
            })

    meta = {
        "eb_alpha": alpha_eb,
        "learned_theta": theta.tolist(),
        "oracle_global_lambda": global_oracle_lam,
        "n_train_candidates": len(tr_cands),
        "n_eval_candidates": len(ev_cands),
    }
    return rows_out, meta
