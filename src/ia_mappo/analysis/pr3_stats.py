"""PR #3 statistical analysis: train/val/test shrinkage, covariance controls, decision reliability, and scaling."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .bootstrap import ci_bounds, make_bootstrap_weights, safe_div
from .data import write_csv
from .heldout import _auprc, _auroc, _calibration_line, _ece, _fit_logistic, _fit_ols, _predict_logistic
from ..shrinkage import fit_global_lambda, fit_stratum_lambda, vectorized_lambda_cov_pp, vectorized_lambda_pp


CANONICAL_PR3_SUITES: tuple[str, ...] = (
    "pilot",
    "additive_covariance",
    "sample_scaling",
    "higher_order",
    "team_scaling",
)


def _expected_suite_artifact(suite_name: str) -> str:
    return "additive_cov.csv" if suite_name == "additive_covariance" else "trials.csv"


def _read_csv_dicts(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def _col_float(rows: list[dict[str, Any]], key: str, default: float = float("nan")) -> np.ndarray:
    out = np.empty(len(rows), dtype=np.float64)
    for i, r in enumerate(rows):
        v = r.get(key, "")
        out[i] = default if (v is None or v == "") else float(v)
    return out


def _col_bool(rows: list[dict[str, Any]], key: str, default: bool = False) -> np.ndarray:
    out = np.empty(len(rows), dtype=bool)
    for i, r in enumerate(rows):
        v = r.get(key, "")
        if v in ("True", "true", "1", True):
            out[i] = True
        elif v in ("False", "false", "0", False):
            out[i] = False
        else:
            out[i] = default
    return out


def _col_int(rows: list[dict[str, Any]], key: str, default: int = 0) -> np.ndarray:
    return np.array([int(r[key]) if (r.get(key, "") not in ("", None)) else default for r in rows], dtype=np.int64)


def _col_str(rows: list[dict[str, Any]], key: str, default: str = "") -> np.ndarray:
    return np.array([str(r.get(key, default)) for r in rows], dtype=object)


def _load_suite_table(path: Path) -> dict[str, Any]:
    """Load PR #3 suite trials.csv and validate fail-fast structural invariants."""
    rows = _read_csv_dicts(path)
    if not rows:
        raise ValueError(f"Empty trials file: {path}")

    table: dict[str, Any] = {
        "n_rows": len(rows),
        "suite": _col_str(rows, "suite"),
        "split": _col_str(rows, "split"),
        "trial": _col_int(rows, "trial"),
        "group_id": _col_int(rows, "group_id"),
        "replicate": _col_int(rows, "replicate"),
        "samples": _col_int(rows, "samples"),
        "agents": _col_int(rows, "agents"),
        "topology": _col_str(rows, "topology"),
        "coupling": _col_float(rows, "coupling"),
        "triple": _col_float(rows, "triple"),
        "fourway": _col_float(rows, "fourway", 0.0),
        "kl_target": _col_float(rows, "kl_target"),
        "kl_regime": _col_str(rows, "kl_regime"),
        "alpha_kl_scale": _col_float(rows, "alpha_kl_scale", 0.0),
        "direction": _col_str(rows, "direction"),
        "norm_mode": _col_str(rows, "norm_mode"),
        "team_kl": _col_float(rows, "team_kl"),
        "mean_agent_kl": _col_float(rows, "mean_agent_kl"),
        "max_agent_kl": _col_float(rows, "max_agent_kl"),
        "agent_kl_cv": _col_float(rows, "agent_kl_cv"),
        "min_old_p": _col_float(rows, "min_old_p"),
        "max_old_p": _col_float(rows, "max_old_p"),
        "min_new_p": _col_float(rows, "min_new_p"),
        "max_new_p": _col_float(rows, "max_new_p"),
        "reward_var_old": _col_float(rows, "reward_var_old"),
        "reward_std": _col_float(rows, "reward_std"),
        "scaled_reward_var_old": _col_float(rows, "scaled_reward_var_old"),
        "anova_norm_ge3": _col_float(rows, "anova_norm_ge3"),
        "chi2_sum": _col_float(rows, "chi2_sum"),
        "ratio_var_pair": _col_float(rows, "ratio_var_pair"),
        "ratio_higher_moment": _col_float(rows, "ratio_higher_moment"),
        "ratio_exp_bound": _col_float(rows, "ratio_exp_bound"),
        "anova_r3_bound": _col_float(rows, "anova_r3_bound"),
        "anova_bound_satisfied": _col_bool(rows, "anova_bound_satisfied"),
        "true_gain": _col_float(rows, "true_gain"),
        "oracle_g1": _col_float(rows, "oracle_g1"),
        "oracle_pair": _col_float(rows, "oracle_pair"),
        "oracle_g2": _col_float(rows, "oracle_g2"),
        "oracle_remainder": _col_float(rows, "oracle_remainder"),
        "abs_trunc_err_g1": _col_float(rows, "abs_trunc_err_g1"),
        "abs_trunc_err_g2": _col_float(rows, "abs_trunc_err_g2"),
        "rel_trunc_err_r3_over_i2": _col_float(rows, "rel_trunc_err_r3_over_i2"),
        "i2_r3_sign": _col_int(rows, "i2_r3_sign"),
        "destructive_interference": _col_bool(rows, "destructive_interference"),
        "destructive_strict": _col_bool(rows, "destructive_strict"),
        "g1": _col_float(rows, "g1"),
        "g1_se": _col_float(rows, "g1_se"),
        "pair": _col_float(rows, "pair"),
        "pair_se": _col_float(rows, "pair_se"),
        "g2": _col_float(rows, "g2"),
        "g2_se": _col_float(rows, "g2_se"),
        "v1": _col_float(rows, "v1"),
        "v2": _col_float(rows, "v2"),
        "c12": _col_float(rows, "c12"),
        "sigma1_sq_hat": _col_float(rows, "sigma1_sq_hat"),
        "sigma2_sq_hat": _col_float(rows, "sigma2_sq_hat"),
        "sigma12_hat": _col_float(rows, "sigma12_hat"),
        "v1_ref": _col_float(rows, "v1_ref"),
        "v2_ref": _col_float(rows, "v2_ref"),
        "c12_ref": _col_float(rows, "c12_ref"),
        "joint_is": _col_float(rows, "joint_is"),
        "joint_is_se": _col_float(rows, "joint_is_se"),
        "joint_is_valid": _col_bool(rows, "joint_is_valid", True),
        "max_joint_ratio": _col_float(rows, "max_joint_ratio"),
        "extreme_weight_frac": _col_float(rows, "extreme_weight_frac"),
        "ess_fraction": _col_float(rows, "ess_fraction"),
        "lam_naive": _col_float(rows, "lam_naive"),
        "g_naive": _col_float(rows, "g_naive"),
        "se_naive": _col_float(rows, "se_naive"),
        "lam_pp": _col_float(rows, "lam_pp"),
        "g_pp": _col_float(rows, "g_pp"),
        "se_pp": _col_float(rows, "se_pp"),
        "lam_cov_pp": _col_float(rows, "lam_cov_pp"),
        "g_cov_pp": _col_float(rows, "g_cov_pp"),
        "se_cov_pp": _col_float(rows, "se_cov_pp"),
        "lam_cf_half_pp": _col_float(rows, "lam_cf_half_pp"),
        "g_cf_half_pp": _col_float(rows, "g_cf_half_pp"),
        "se_cf_half_pp": _col_float(rows, "se_cf_half_pp"),
        "lam_cf_half_cov_pp": _col_float(rows, "lam_cf_half_cov_pp"),
        "g_cf_half_cov_pp": _col_float(rows, "g_cf_half_cov_pp"),
        "se_cf_half_cov_pp": _col_float(rows, "se_cf_half_cov_pp"),
        "lam_cf_full_pp": _col_float(rows, "lam_cf_full_pp"),
        "g_cf_full_pp": _col_float(rows, "g_cf_full_pp"),
        "se_cf_full_pp": _col_float(rows, "se_cf_full_pp"),
        "lam_cf_full_cov_pp": _col_float(rows, "lam_cf_full_cov_pp"),
        "g_cf_full_cov_pp": _col_float(rows, "g_cf_full_cov_pp"),
        "se_cf_full_cov_pp": _col_float(rows, "se_cf_full_cov_pp"),
        "lam_oracle_approx": _col_float(rows, "lam_oracle_approx"),
        "g_oracle_approx": _col_float(rows, "g_oracle_approx"),
        "se_boot_cov_pp": _col_float(rows, "se_boot_cov_pp"),
        "se_boot_cf_full_cov_pp": _col_float(rows, "se_boot_cf_full_cov_pp"),
    }
    validate_pr3_table(table)
    return table


def validate_pr3_table(t: dict[str, Any], tol: float = 1e-8) -> dict[str, Any]:
    """Fail-fast validation for PR #3 datasets: bounds, partitions, normalization, and ANOVA bounds."""
    n_rows = t["n_rows"]
    required_finite = (
        "kl_target", "team_kl", "true_gain", "oracle_g1", "oracle_pair", "oracle_g2", "oracle_remainder",
        "g1", "g1_se", "pair", "pair_se", "g2", "g2_se", "v1", "v2", "c12",
        "g_naive", "g_pp", "g_cov_pp", "g_cf_half_cov_pp", "g_cf_full_cov_pp", "g_oracle_approx",
        "chi2_sum", "ratio_higher_moment",
    )
    for col in required_finite:
        if not np.isfinite(t[col]).all():
            raise ValueError(f"Non-finite values in PR #3 column '{col}'")

    if np.any(t["samples"] < 2) or np.any(t["agents"] < 2):
        raise ValueError("Invalid samples (<2) or agents (<2)")
    if np.max(np.abs(t["team_kl"] - t["kl_target"])) > tol:
        raise ValueError("KL matching invariant failed in PR #3 table")
    if np.max(np.abs((t["oracle_g1"] + t["oracle_pair"]) - t["oracle_g2"])) > tol:
        raise ValueError("oracle_g1 + oracle_pair == oracle_g2 invariant failed")
    if np.max(np.abs((t["oracle_g2"] + t["oracle_remainder"]) - t["true_gain"])) > tol:
        raise ValueError("oracle_g2 + oracle_remainder == true_gain invariant failed")
    if np.max(np.abs((t["g1"] + t["pair"]) - t["g2"])) > tol:
        raise ValueError("g1 + pair == g2 invariant failed")
    if np.any((t["min_old_p"] <= 0.0) | (t["max_old_p"] >= 1.0) | (t["min_new_p"] <= 0.0) | (t["max_new_p"] >= 1.0)):
        raise ValueError("Invalid non-interior policy probabilities")

    unit_m = t["norm_mode"] == "unit_var"
    if unit_m.any() and float(np.max(np.abs(t["scaled_reward_var_old"][unit_m] - 1.0))) > tol:
        raise ValueError("unit_var normalization violates Var_old(A) == 1")

    # Group-level zero partition leakage across splits
    grp_splits: dict[int, set[str]] = {}
    for i in range(n_rows):
        grp_splits.setdefault(int(t["group_id"][i]), set()).add(str(t["split"][i]))
    leaked = [g for g, s in grp_splits.items() if len(s) > 1]
    if leaked:
        raise ValueError(f"Partition leakage across group_id: {leaked[:5]}")

    # Uniqueness of (trial, samples, replicate)
    keys = list(zip(t["trial"].tolist(), t["samples"].tolist(), t["replicate"].tolist()))
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate (trial, samples, replicate) row in PR #3 table")

    # Fail-fast enforcement of the functional ANOVA remainder bound
    if not np.all(t["anova_bound_satisfied"]):
        n_bad = int(np.sum(~t["anova_bound_satisfied"]))
        raise ValueError(f"Functional ANOVA remainder bound failed flag check on {n_bad} row(s)")
    bound_tol = max(float(tol), 1e-9)
    if np.any(np.abs(t["oracle_remainder"]) > t["anova_r3_bound"] + bound_tol):
        max_exc = float(np.max(np.abs(t["oracle_remainder"]) - t["anova_r3_bound"]))
        raise ValueError(f"Functional ANOVA remainder |R3| exceeds upper bound by {max_exc:.3e}")

    # Undefined rel_trunc_err_r3_over_i2 where |I2| <= 1e-12 must stay NaN/None, not 0
    zero_i2 = np.abs(t["oracle_pair"]) <= 1e-12
    if np.any(zero_i2 & np.isfinite(t["rel_trunc_err_r3_over_i2"])):
        raise ValueError("Undefined R3/I2 ratio was replaced with finite value on zero-I2 row")

    return {
        "n_rows": n_rows,
        "n_candidates": int(np.unique(t["trial"]).size),
        "n_groups": int(np.unique(t["group_id"]).size),
        "max_kl_err": float(np.max(np.abs(t["team_kl"] - t["kl_target"]))),
        "max_anova_excess": float(np.max(np.abs(t["oracle_remainder"]) - t["anova_r3_bound"])),
        "anova_bound_ok_frac": float(np.mean(t["anova_bound_satisfied"])),
        "joint_is_valid_frac": float(np.mean(t["joint_is_valid"])),
    }


def _gate_features(t: dict[str, Any], idx: np.ndarray) -> np.ndarray:
    """Observable-only feature matrix for inference-time shrinkage gate."""
    eps = 1e-18
    i2 = t["pair"][idx]
    s1 = t["sigma1_sq_hat"][idx]
    s2 = t["sigma2_sq_hat"][idx]
    s12 = t["sigma12_hat"][idx]
    pp = t["lam_pp"][idx]
    cpp = t["lam_cov_pp"][idx]
    z2 = (i2 * i2) / (s2 + eps)
    corr12 = np.clip(s12 / (np.sqrt(np.maximum(s1 * s2, 0.0)) + eps), -1.0, 1.0)
    return np.column_stack([
        np.ones(idx.size, dtype=np.float64),
        pp,
        cpp,
        np.log1p(np.minimum(z2, 1e6)),
        corr12,
        np.log1p(t["team_kl"][idx]),
        np.log(t["agents"][idx].astype(np.float64)),
        np.sqrt(np.maximum(s2, 0.0)),
        np.abs(t["g1"][idx]),
    ])


def _fit_learned_gate_np(X: np.ndarray, g1: np.ndarray, pair: np.ndarray, y: np.ndarray, l2: float = 1e-2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = np.zeros(X.shape[1], dtype=np.float64)
    sd = np.ones(X.shape[1], dtype=np.float64)
    if X.shape[1] > 1:
        mu[1:] = np.mean(X[:, 1:], axis=0)
        rs = np.std(X[:, 1:], axis=0)
        sd[1:] = np.where(rs > 1e-12, rs, 1.0)
    Xs = (X - mu) / sd
    Xs[:, 0] = 1.0

    theta = np.zeros(Xs.shape[1], dtype=np.float64)
    e1 = g1 - y
    reg = np.full(Xs.shape[1], l2, dtype=np.float64)
    reg[0] = 0.0
    n = float(Xs.shape[0])
    eye = np.eye(Xs.shape[1], dtype=np.float64)

    def loss_fn(th: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        z = np.clip(Xs @ th, -20.0, 20.0)
        lam = 1.0 / (1.0 + np.exp(-z))
        res = e1 + lam * pair
        return 0.5 * float(np.mean(res * res)) + 0.5 * float(np.sum(reg * th * th)), lam, res

    cur, lam, res = loss_fn(theta)
    for _ in range(50):
        jac = (pair * lam * (1.0 - lam))[:, None] * Xs
        grad = (jac.T @ res) / n + reg * theta
        if float(np.linalg.norm(grad)) < 1e-8:
            break
        hess = (jac.T @ jac) / n + np.diag(reg) + 1e-4 * eye
        step = np.linalg.solve(hess, grad)
        dir_d = float(grad @ (-step))
        if dir_d >= 0.0:
            break
        lr = 1.0
        accepted = False
        while lr >= 1e-4:
            cand = theta - lr * step
            c_loss, c_lam, c_res = loss_fn(cand)
            if c_loss <= cur + 1e-4 * lr * dir_d:
                theta, cur, lam, res = cand, c_loss, c_lam, c_res
                accepted = True
                break
            lr *= 0.5
        if not accepted or float(np.linalg.norm(lr * step)) < 1e-8:
            break
    return theta, mu, sd


def _predict_learned_gate_np(X: np.ndarray, theta: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    Xs = (X - mu) / sd
    Xs[:, 0] = 1.0
    z = np.clip(Xs @ theta, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z))


def _fit_and_predict_shrinkage_family(
    t: dict[str, Any],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """Fit global/stratum/adaptive estimators on train, select hyperparameters on val, freeze for test."""
    def _eval_split(idx: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        # Returns {method: (pred, lam, se)} using ONLY inference quantities where practical
        g1 = t["g1"][idx]
        pair = t["pair"][idx]
        s1 = t["sigma1_sq_hat"][idx]
        s2 = t["sigma2_sq_hat"][idx]
        s12 = t["sigma12_hat"][idx]

        def _se_fixed(l_arr: np.ndarray) -> np.ndarray:
            return np.sqrt(np.maximum(0.0, s1 + (l_arr * l_arr) * s2 + 2.0 * l_arr * s12))

        out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for name, l_val in [("g1", 0.0), ("shrink_025", 0.25), ("shrink_050", 0.50), ("shrink_075", 0.75), ("g2", 1.0)]:
            lam_arr = np.full(idx.size, l_val, dtype=np.float64)
            out[name] = (g1 + l_val * pair, lam_arr, _se_fixed(lam_arr))

        for name, col_g, col_l, col_se in [
            ("naive", "g_naive", "lam_naive", "se_naive"),
            ("pp", "g_pp", "lam_pp", "se_pp"),
            ("cov_pp", "g_cov_pp", "lam_cov_pp", "se_cov_pp"),
            ("cf_half_pp", "g_cf_half_pp", "lam_cf_half_pp", "se_cf_half_pp"),
            ("cf_half_cov_pp", "g_cf_half_cov_pp", "lam_cf_half_cov_pp", "se_cf_half_cov_pp"),
            ("cf_full_pp", "g_cf_full_pp", "lam_cf_full_pp", "se_cf_full_pp"),
            ("cf_full_cov_pp", "g_cf_full_cov_pp", "lam_cf_full_cov_pp", "se_cf_full_cov_pp"),
        ]:
            out[name] = (t[col_g][idx], t[col_l][idx], t[col_se][idx])

        lam_oa = t["lam_oracle_approx"][idx]
        out["oracle_approx"] = (t["g_oracle_approx"][idx], lam_oa, _se_fixed(lam_oa))
        return out

    # 1. Fit global, stratum, and adaptive parameters strictly on ordinary training/val rows
    # (excluding enriched stress suites so rare-event oversampling does not skew estimators).
    ord_tr_mask = t["suite"][train_idx] != "gradient_overshoot_stress"
    ord_va_mask = t["suite"][val_idx] != "gradient_overshoot_stress"
    fit_tr_idx = train_idx[ord_tr_mask] if ord_tr_mask.any() else train_idx
    fit_va_idx = val_idx[ord_va_mask] if ord_va_mask.any() else val_idx

    lam_global = fit_global_lambda(t["g1"][fit_tr_idx], t["pair"][fit_tr_idx], t["true_gain"][fit_tr_idx])

    def _stratum_keys(idxs: np.ndarray) -> list[tuple[Any, ...]]:
        return [
            (
                int(t["agents"][i]),
                float(t["coupling"][i]),
                float(t["triple"][i]),
                float(t["fourway"][i]),
                str(t["kl_regime"][i]),
                str(t["direction"][i]),
                str(t["norm_mode"][i]),
            )
            for i in idxs
        ]

    strat_map, _ = fit_stratum_lambda(
        _stratum_keys(fit_tr_idx), t["g1"][fit_tr_idx], t["pair"][fit_tr_idx], t["true_gain"][fit_tr_idx], min_rows=4
    )

    # 2. Tune validation-selected adaptive EB (cov vs no-cov, alpha grid) and learned gate (l2 grid) on fit_va_idx
    y_tr = t["true_gain"][fit_tr_idx]
    y_va = t["true_gain"][fit_va_idx]
    X_tr = _gate_features(t, fit_tr_idx)
    X_fva = _gate_features(t, fit_va_idx)
    X_va = _gate_features(t, val_idx)
    X_te = _gate_features(t, test_idx)

    best_gate = None
    best_gate_mse = float("inf")
    best_l2 = 1e-2
    for l2_cand in (1e-3, 1e-2, 1e-1, 1.0):
        th, mu, sd = _fit_learned_gate_np(X_tr, t["g1"][fit_tr_idx], t["pair"][fit_tr_idx], y_tr, l2=l2_cand)
        lam_v = _predict_learned_gate_np(X_fva, th, mu, sd)
        mse_v = float(np.mean((t["g1"][fit_va_idx] + lam_v * t["pair"][fit_va_idx] - y_va) ** 2))
        if mse_v < best_gate_mse:
            best_gate_mse = mse_v
            best_gate = (th, mu, sd)
            best_l2 = l2_cand
    assert best_gate is not None
    th_g, mu_g, sd_g = best_gate

    best_eb_cfg = (True, 1.0)
    best_eb_mse = float("inf")
    val_candidates: dict[str, float] = {}
    for cov_flag in (False, True):
        for alpha_cand in np.linspace(0.5, 3.0, 26):
            if cov_flag:
                lv = vectorized_lambda_cov_pp(t["pair"][fit_va_idx], t["sigma2_sq_hat"][fit_va_idx], t["sigma12_hat"][fit_va_idx], alpha=float(alpha_cand))
            else:
                lv = vectorized_lambda_pp(t["pair"][fit_va_idx], t["sigma2_sq_hat"][fit_va_idx], alpha=float(alpha_cand))
            mse_v = float(np.mean((t["g1"][fit_va_idx] + lv * t["pair"][fit_va_idx] - y_va) ** 2))
            if mse_v < best_eb_mse:
                best_eb_mse = mse_v
                best_eb_cfg = (cov_flag, float(alpha_cand))
    val_candidates["eb_tuned"] = best_eb_mse
    val_candidates["adaptive_learned"] = best_gate_mse

    # Compare all practical adaptive rules on validation set cleanly (for adaptive_val_selected)
    val_base = _eval_split(fit_va_idx)
    for m_chk in ("pp", "cov_pp", "cf_half_cov_pp", "cf_full_cov_pp"):
        val_candidates[m_chk] = float(np.mean((val_base[m_chk][0] - y_va) ** 2))
    best_val_method = min(val_candidates.items(), key=lambda kv: kv[1])[0]

    # 3. Evaluate EVERYTHING strictly on untouched test_idx
    out_by_split: dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    for sp_name, idxs, X_sp in [("val", val_idx, X_va), ("test", test_idx, X_te)]:
        d = _eval_split(idxs)
        g1_s = t["g1"][idxs]
        pair_s = t["pair"][idxs]
        s1_s = t["sigma1_sq_hat"][idxs]
        s2_s = t["sigma2_sq_hat"][idxs]
        s12_s = t["sigma12_hat"][idxs]

        def _se_f(l_a: np.ndarray) -> np.ndarray:
            return np.sqrt(np.maximum(0.0, s1_s + (l_a * l_a) * s2_s + 2.0 * l_a * s12_s))

        lam_fg = np.full(idxs.size, lam_global, dtype=np.float64)
        d["fit_global"] = (g1_s + lam_fg * pair_s, lam_fg, _se_f(lam_fg))

        lam_fs = np.array([strat_map.get(k, lam_global) for k in _stratum_keys(idxs)], dtype=np.float64)
        d["fit_stratum"] = (g1_s + lam_fs * pair_s, lam_fs, _se_f(lam_fs))

        lam_lg = _predict_learned_gate_np(X_sp, th_g, mu_g, sd_g)
        d["adaptive_learned"] = (g1_s + lam_lg * pair_s, lam_lg, _se_f(lam_lg))

        eb_cov, eb_alpha = best_eb_cfg
        lam_eb = (
            vectorized_lambda_cov_pp(pair_s, s2_s, s12_s, alpha=eb_alpha)
            if eb_cov
            else vectorized_lambda_pp(pair_s, s2_s, alpha=eb_alpha)
        )
        d["eb_tuned"] = (g1_s + lam_eb * pair_s, lam_eb, _se_f(lam_eb))
        d["adaptive_val_selected"] = d[best_val_method]

        if sp_name == "test":
            # Optimistic post-hoc test-set-optimal reference only (NOT deployable)
            lam_ph = fit_global_lambda(g1_s, pair_s, t["true_gain"][idxs])
            lam_ph_arr = np.full(idxs.size, lam_ph, dtype=np.float64)
            d["test_posthoc_global"] = (g1_s + lam_ph_arr * pair_s, lam_ph_arr, _se_f(lam_ph_arr))
            posthoc_lam = lam_ph
        out_by_split[sp_name] = d

    meta = {
        "n_train_rows": int(train_idx.size),
        "n_val_rows": int(val_idx.size),
        "n_test_rows": int(test_idx.size),
        "fit_global_lambda": lam_global,
        "learned_gate_l2": best_l2,
        "eb_tuned_cov_aware": best_eb_cfg[0],
        "eb_tuned_alpha": best_eb_cfg[1],
        "val_mse_candidates": val_candidates,
        "adaptive_val_selected_method": best_val_method,
        "test_posthoc_global_lambda_REF_ONLY": posthoc_lam,
    }
    return out_by_split, meta


def _summarize_pr3_slice(
    stratum_name: str,
    stratum_value: str,
    loc_idx: np.ndarray,
    test_idx: np.ndarray,
    t: dict[str, Any],
    preds_test: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    boot_w: np.ndarray,
    row_to_grp: np.ndarray,
    tol: float,
    min_support_cands: int = 20,
) -> list[dict[str, Any]]:
    """Compute estimation, error-decomposition, and decision metrics on untouched test slice."""
    if loc_idx.size == 0:
        return []

    global_rows = test_idx[loc_idx]
    grps_sub, inv_g = np.unique(row_to_grp[global_rows], return_inverse=True)
    n_g = int(grps_sub.size)
    w = boot_w[:, grps_sub] if boot_w.shape[0] > 0 else np.empty((0, n_g))
    has_boot = w.shape[0] > 0

    y = t["true_gain"][global_rows]
    og1 = t["oracle_g1"][global_rows]
    opair = t["oracle_pair"][global_rows]
    lam_ora = t["lam_oracle_approx"][global_rows]

    harm = y < -tol
    ben = y > tol
    harm_f = harm.astype(np.float64)
    ben_f = ben.astype(np.float64)

    n_b_g = np.bincount(inv_g, minlength=n_g).astype(np.float64)
    n_h_g = np.bincount(inv_g, weights=harm_f, minlength=n_g)
    n_ben_g = np.bincount(inv_g, weights=ben_f, minlength=n_g)
    first_pos = np.array([int(np.flatnonzero(inv_g == g)[0]) for g in range(n_g)], dtype=np.int64)
    harm_cands = int(harm[first_pos].sum())
    ben_cands = int(ben[first_pos].sum())
    tot_harm = int(harm.sum())
    tot_ben = int(ben.sum())

    if has_boot:
        b_rows = w @ n_b_g
        b_harm = w @ n_h_g
        b_ben = w @ n_ben_g
    else:
        b_rows = b_harm = b_ben = np.empty(0)

    e_g1 = preds_test["g1"][0][loc_idx] - y
    e_g2 = preds_test["g2"][0][loc_idx] - y
    rmse_g1 = float(np.sqrt(np.mean(e_g1 * e_g1)))
    rmse_g2 = float(np.sqrt(np.mean(e_g2 * e_g2)))
    mae_g1 = float(np.mean(np.abs(e_g1)))
    mae_g2 = float(np.mean(np.abs(e_g2)))
    if has_boot:
        b_rmse_g1 = np.sqrt(safe_div(w @ np.bincount(inv_g, weights=e_g1 * e_g1, minlength=n_g), b_rows))
        b_rmse_g2 = np.sqrt(safe_div(w @ np.bincount(inv_g, weights=e_g2 * e_g2, minlength=n_g), b_rows))
        b_mae_g1 = safe_div(w @ np.bincount(inv_g, weights=np.abs(e_g1), minlength=n_g), b_rows)
        b_mae_g2 = safe_div(w @ np.bincount(inv_g, weights=np.abs(e_g2), minlength=n_g), b_rows)
    else:
        b_rmse_g1 = b_rmse_g2 = b_mae_g1 = b_mae_g2 = np.empty(0)

    out_rows: list[dict[str, Any]] = []
    est_order = (
        "g1", "shrink_025", "shrink_050", "shrink_075", "g2",
        "naive", "pp", "cov_pp", "cf_half_pp", "cf_half_cov_pp",
        "cf_full_pp", "cf_full_cov_pp", "fit_global", "fit_stratum",
        "adaptive_learned", "eb_tuned", "adaptive_val_selected",
        "oracle_approx", "test_posthoc_global",
    )

    for est in est_order:
        if est not in preds_test:
            continue
        pred_all, lam_all, se_all = preds_test[est]
        pred = pred_all[loc_idx]
        lam = lam_all[loc_idx]
        se = se_all[loc_idx]
        err = pred - y

        # Separate structural approximation error (at batch's lambda) from finite-sample estimation error
        g_pop_at_lam = og1 + lam * opair
        e_struct = g_pop_at_lam - y
        e_samp = pred - g_pop_at_lam
        mse_tot = float(np.mean(err * err))
        mse_struct = float(np.mean(e_struct * e_struct))
        mse_samp = float(np.mean(e_samp * e_samp))
        cross_term = float(2.0 * np.mean(e_struct * e_samp))

        rmse = float(math.sqrt(mse_tot))
        mae = float(np.mean(np.abs(err)))
        bias = float(np.mean(err))
        var_est = float(np.var(err, ddof=0))
        mean_lam = float(np.mean(lam))
        mae_lam_oracle = float(np.mean(np.abs(lam - lam_ora)))

        # Section 17 raw decision rule: predicted_gain > 0
        acc_raw = pred > 0.0
        far = float(np.mean(acc_raw[harm])) if tot_harm > 0 else None
        frr = float(np.mean(~acc_raw[ben])) if tot_ben > 0 else None
        cov = float(np.mean(acc_raw))
        mean_acc_gain = float(np.mean(y[acc_raw])) if acc_raw.any() else None
        harm_fa_mask = harm & acc_raw
        ben_fr_mask = ben & (~acc_raw)
        fa_harm_mag = float(np.mean(np.abs(y[harm_fa_mask]))) if harm_fa_mask.any() else None
        fr_ben_gain = float(np.mean(y[ben_fr_mask])) if ben_fr_mask.any() else None
        cov_95 = float(np.mean(np.abs(err) <= 1.96 * se)) if np.all(np.isfinite(se)) else None

        if has_boot:
            b_rmse = np.sqrt(safe_div(w @ np.bincount(inv_g, weights=err * err, minlength=n_g), b_rows))
            b_mae = safe_div(w @ np.bincount(inv_g, weights=np.abs(err), minlength=n_g), b_rows)
            b_far = safe_div(w @ np.bincount(inv_g, weights=(harm & acc_raw).astype(np.float64), minlength=n_g), b_harm)
            b_frr = safe_div(w @ np.bincount(inv_g, weights=(ben & ~acc_raw).astype(np.float64), minlength=n_g), b_ben)
            dr1_lo, dr1_hi = ci_bounds(b_rmse - b_rmse_g1)
            dr2_lo, dr2_hi = ci_bounds(b_rmse - b_rmse_g2)
            dm1_lo, dm1_hi = ci_bounds(b_mae - b_mae_g1)
            dm2_lo, dm2_hi = ci_bounds(b_mae - b_mae_g2)
        else:
            b_rmse = b_mae = b_far = b_frr = np.empty(0)
            dr1_lo = dr1_hi = dr2_lo = dr2_hi = dm1_lo = dm1_hi = dm2_lo = dm2_hi = None

        rmse_lo, rmse_hi = ci_bounds(b_rmse)
        mae_lo, mae_hi = ci_bounds(b_mae)
        far_lo, far_hi = ci_bounds(b_far) if far is not None else (None, None)
        frr_lo, frr_hi = ci_bounds(b_frr) if frr is not None else (None, None)

        out_rows.append({
            "stratum": stratum_name,
            "value": stratum_value,
            "estimator": est,
            "is_oracle_or_posthoc": est in ("oracle_approx", "test_posthoc_global"),
            "is_simulator_metadata": est == "fit_stratum",
            "n_groups": n_g,
            "n_batches": int(loc_idx.size),
            "harmful_candidates": harm_cands,
            "beneficial_candidates": ben_cands,
            "far_low_support": 0 < harm_cands < min_support_cands,
            "frr_low_support": 0 < ben_cands < min_support_cands,
            "mean_lambda": mean_lam,
            "mean_oracle_lambda_approx": float(np.mean(lam_ora)),
            "mae_lambda_vs_oracle": mae_lam_oracle,
            "rmse": rmse,
            "rmse_ci_lo": rmse_lo,
            "rmse_ci_hi": rmse_hi,
            "struct_rmse": float(math.sqrt(mse_struct)),
            "sample_rmse": float(math.sqrt(mse_samp)),
            "two_cov_struct_sample": cross_term,
            "error_var": var_est,
            "mae": mae,
            "mae_ci_lo": mae_lo,
            "mae_ci_hi": mae_hi,
            "bias": bias,
            "d_rmse_vs_g1": rmse - rmse_g1,
            "d_rmse_vs_g1_ci_lo": dr1_lo,
            "d_rmse_vs_g1_ci_hi": dr1_hi,
            "d_rmse_vs_g2": rmse - rmse_g2,
            "d_rmse_vs_g2_ci_lo": dr2_lo,
            "d_rmse_vs_g2_ci_hi": dr2_hi,
            "d_mae_vs_g1": mae - mae_g1,
            "d_mae_vs_g1_ci_lo": dm1_lo,
            "d_mae_vs_g1_ci_hi": dm1_hi,
            "d_mae_vs_g2": mae - mae_g2,
            "d_mae_vs_g2_ci_lo": dm2_lo,
            "d_mae_vs_g2_ci_hi": dm2_hi,
            "far": far,
            "far_ci_lo": far_lo,
            "far_ci_hi": far_hi,
            "frr": frr,
            "frr_ci_lo": frr_lo,
            "frr_ci_hi": frr_hi,
            "coverage": cov,
            "mean_accepted_gain": mean_acc_gain,
            "mean_accepted_harmful_mag": fa_harm_mag,
            "mean_rejected_beneficial_gain": fr_ben_gain,
            "interval_coverage_95": cov_95,
        })
    return out_rows


def _evaluate_decision_penalties_and_coverage(
    t: dict[str, Any],
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    preds_by_split: dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]],
    tol: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate uncertainty penalties c in {0, 0.5, 1.0, 1.96}, matched coverage, and risk-coverage."""
    eval_ests = ("g1", "shrink_050", "g2", "pp", "cov_pp", "cf_full_cov_pp", "fit_global", "adaptive_learned", "eb_tuned")
    y_te = t["true_gain"][test_idx]
    harm_te = y_te < -tol
    ben_te = y_te > tol
    subsets = [
        ("all_test", np.ones(test_idx.size, dtype=bool)),
        ("destructive_interference", t["destructive_interference"][test_idx]),
        ("destructive_strict", t["destructive_strict"][test_idx]),
    ]

    penalty_rows: list[dict[str, Any]] = []
    for sub_name, sm in subsets:
        if not sm.any():
            continue
        ys = y_te[sm]
        hs = ys < -tol
        bs = ys > tol
        for est in eval_ests:
            pred, _, se_plug = preds_by_split["test"][est]
            ps = pred[sm]
            ses = se_plug[sm]
            for se_kind, se_arr, mask_eff in [
                ("plugin", ses, np.ones(ps.size, dtype=bool)),
                *(
                    [("boot_trans", t["se_boot_" + est][test_idx][sm][np.isfinite(t["se_boot_" + est][test_idx][sm])], np.isfinite(t["se_boot_" + est][test_idx][sm]))]
                    if est in ("cov_pp", "cf_full_cov_pp") and np.isfinite(t["se_boot_" + est][test_idx][sm]).any()
                    else []
                ),
            ]:
                for c_pen in (0.0, 0.5, 1.0, 1.96):
                    score = ps[mask_eff] - c_pen * se_arr
                    acc = score > 0.0
                    ym = ys[mask_eff]
                    hm = hs[mask_eff]
                    bm = bs[mask_eff]
                    penalty_rows.append({
                        "subset": sub_name,
                        "estimator": est,
                        "se_type": se_kind,
                        "c_penalty": c_pen,
                        "n_batches": int(mask_eff.sum()),
                        "coverage": float(np.mean(acc)),
                        "far": float(np.mean(acc[hm])) if hm.any() else None,
                        "frr": float(np.mean(~acc[bm])) if bm.any() else None,
                        "mean_accepted_gain": float(np.mean(ym[acc])) if acc.any() else None,
                    })

    # Risk-coverage & matched-coverage operate on ordinary test rows (excluding stress enrichment)
    ord_va = t["suite"][val_idx] != "gradient_overshoot_stress"
    ord_te = t["suite"][test_idx] != "gradient_overshoot_stress"
    if not ord_va.any():
        ord_va = np.ones(val_idx.size, dtype=bool)
    if not ord_te.any():
        ord_te = np.ones(test_idx.size, dtype=bool)
    y_ord_te = y_te[ord_te]
    harm_ord = y_ord_te < -tol
    ben_ord = y_ord_te > tol

    # Risk-coverage curves across quantiles of predicted gain (on test) and val-selected matched coverage
    rc_rows: list[dict[str, Any]] = []
    for est in ("g1", "g2", "cov_pp", "cf_full_cov_pp", "fit_global", "eb_tuned"):
        pred = preds_by_split["test"][est][0][ord_te]
        order = np.argsort(-pred)
        y_ord = y_ord_te[order]
        n_tot = int(ord_te.sum())
        n_h = int(harm_ord.sum())
        n_b = int(ben_ord.sum())
        for target_cov in np.linspace(0.2, 0.9, 15):
            k = max(1, min(n_tot, int(round(target_cov * n_tot))))
            acc_prefix = np.zeros(n_tot, dtype=bool)
            acc_prefix[order[:k]] = True
            rc_rows.append({
                "estimator": est,
                "coverage": float(k / n_tot),
                "far": float(np.mean(acc_prefix[harm_ord])) if n_h > 0 else None,
                "frr": float(np.mean(~acc_prefix[ben_ord])) if n_b > 0 else None,
                "mean_accepted_gain": float(np.mean(y_ord[:k])),
            })

    # Matched-coverage evaluation: fit acceptance threshold on val targeting val coverage of g2 (>0) and fixed 60%/70%
    g2_val_cov = float(np.mean(preds_by_split["val"]["g2"][0][ord_va] > 0.0))
    targets = [("g2_val_matched", g2_val_cov), ("target_60pct", 0.60), ("target_70pct", 0.70)]
    matched_rows: list[dict[str, Any]] = []
    for tgt_label, tgt_cov in targets:
        q = max(0.0, min(100.0, 100.0 * (1.0 - tgt_cov)))
        for est in ("g1", "g2", "pp", "cov_pp", "cf_full_cov_pp", "fit_global", "eb_tuned"):
            val_pred = preds_by_split["val"][est][0][ord_va]
            tau = float(np.percentile(val_pred, q))
            te_pred = preds_by_split["test"][est][0][ord_te]
            acc = te_pred >= tau
            matched_rows.append({
                "coverage_target_name": tgt_label,
                "val_target_coverage": tgt_cov,
                "val_threshold_tau": tau,
                "estimator": est,
                "test_coverage": float(np.mean(acc)),
                "test_far": float(np.mean(acc[harm_ord])) if harm_ord.any() else None,
                "test_frr": float(np.mean(~acc[ben_ord])) if ben_ord.any() else None,
                "test_mean_accepted_gain": float(np.mean(y_ord_te[acc])) if acc.any() else None,
            })

    return penalty_rows, rc_rows, matched_rows


def _evaluate_pr3_heldout_models(
    t: dict[str, Any],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    tol: float,
) -> list[dict[str, Any]]:
    """Compare strictly train->val->test predictive utility: M0(KL), M1(G1+KL), M2(G1+KL+I2), M3(extended)."""
    def _build_X(idxs: np.ndarray) -> dict[str, np.ndarray]:
        ones = np.ones(idxs.size, dtype=np.float64)
        return {
            "m0_kl": np.column_stack([ones, t["team_kl"][idxs]]),
            "m1_g1_kl": np.column_stack([ones, t["g1"][idxs], t["team_kl"][idxs]]),
            "m2_g1_kl_pair": np.column_stack([ones, t["g1"][idxs], t["team_kl"][idxs], t["pair"][idxs]]),
            "m3_practical_ext": np.column_stack([
                ones,
                t["g1"][idxs],
                t["team_kl"][idxs],
                t["pair"][idxs],
                t["lam_cov_pp"][idxs] * t["pair"][idxs],
                np.log(t["agents"][idxs].astype(np.float64)),
                np.log(t["samples"][idxs].astype(np.float64)),
                np.sqrt(np.maximum(t["sigma1_sq_hat"][idxs], 0.0)),
                np.sqrt(np.maximum(t["sigma2_sq_hat"][idxs], 0.0)),
                t["sigma12_hat"][idxs],
                t["agent_kl_cv"][idxs],
            ]),
        }

    X_tr = _build_X(train_idx)
    X_va = _build_X(val_idx)
    X_te = _build_X(test_idx)
    y_tr, y_va, y_te = t["true_gain"][train_idx], t["true_gain"][val_idx], t["true_gain"][test_idx]
    yh_tr = (y_tr < -tol).astype(np.float64)
    yh_va = (y_va < -tol).astype(np.float64)
    yh_te = (y_te < -tol).astype(np.float64)
    harm_te = y_te < -tol
    ben_te = y_te > tol
    var_y = float(np.var(y_te))

    rows: list[dict[str, Any]] = []
    for mname in ("m0_kl", "m1_g1_kl", "m2_g1_kl_pair", "m3_practical_ext"):
        # Select ridge / L2 regularization strictly on val
        best_beta = None
        best_val_mse = float("inf")
        best_ridge = 1e-8
        for ridge in (1e-10, 1e-6, 1e-3, 1e-1, 1.0):
            beta = _fit_ols(X_tr[mname], y_tr, ridge=ridge)
            mse_v = float(np.mean((X_va[mname] @ beta - y_va) ** 2))
            if mse_v < best_val_mse:
                best_val_mse = mse_v
                best_beta = beta
                best_ridge = ridge
        assert best_beta is not None
        pred_te = X_te[mname] @ best_beta
        err = pred_te - y_te
        mse_te = float(np.mean(err * err))
        _, slope = _calibration_line(y_te, pred_te)
        acc = pred_te > 0.0

        best_log = None
        best_val_ll = float("inf")
        best_l2 = 1e-2
        for l2 in (1e-4, 1e-2, 1e-1, 1.0):
            w, mu, sd = _fit_logistic(X_tr[mname], yh_tr, l2=l2)
            p_v = np.clip(_predict_logistic(X_va[mname], w, mu, sd), 1e-15, 1.0 - 1e-15)
            ll_v = float(-np.mean(yh_va * np.log(p_v) + (1.0 - yh_va) * np.log(1.0 - p_v)))
            if ll_v < best_val_ll:
                best_val_ll = ll_v
                best_log = (w, mu, sd)
                best_l2 = l2
        assert best_log is not None
        p_te = np.clip(_predict_logistic(X_te[mname], *best_log), 1e-15, 1.0 - 1e-15)

        rows.append({
            "model": mname,
            "ridge_selected": best_ridge,
            "l2_selected": best_l2,
            "n_test_batches": int(test_idx.size),
            "rmse": float(math.sqrt(mse_te)),
            "mae": float(np.mean(np.abs(err))),
            "r2_oos": float(1.0 - mse_te / var_y) if var_y > 1e-18 else None,
            "cal_slope": slope,
            "far": float(np.mean(acc[harm_te])) if harm_te.any() else None,
            "frr": float(np.mean(~acc[ben_te])) if ben_te.any() else None,
            "auroc": _auroc(yh_te, p_te),
            "auprc": _auprc(yh_te, p_te),
            "brier": float(np.mean((p_te - yh_te) ** 2)),
            "log_loss": float(-np.mean(yh_te * np.log(p_te) + (1.0 - yh_te) * np.log(1.0 - p_te))),
            "ece": _ece(yh_te, p_te),
        })
    return rows


def analyze_additive_cov_suite(add_dir: Path, n_boot: int = 1000, seed: int = 0) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Summarize controlled additive covariance regimes and lambda-variance curves."""
    rows = _read_csv_dicts(add_dir / "additive_cov.csv")
    cands = _col_int(rows, "candidate_id")
    unique_c, inv_c = np.unique(cands, return_inverse=True)

    summary_rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []

    regimes = ("uniform", "reward_aligned", "reward_opposed", "mixed")
    norms = sorted({str(r["norm_mode"]) for r in rows})
    boot_w = make_bootstrap_weights(np.zeros(unique_c.size, dtype=np.int64), n_boot=n_boot, seed=seed, stratify_by_cell=False)

    for nm in ["all", *norms]:
        for reg in regimes:
            idx = np.array(
                [i for i, r in enumerate(rows) if r["regime"] == reg and (nm == "all" or r["norm_mode"] == nm)],
                dtype=np.int64,
            )
            if idx.size == 0:
                continue
            y = np.array([float(rows[i]["true_gain"]) for i in idx])
            c_ana = np.array([float(rows[i]["c12_analytical"]) for i in idx])
            c_emp = np.array([float(rows[i]["c12"]) for i in idx])
            s12_ana = np.array([float(rows[i]["sigma12_analytical"]) for i in idx])
            s12_emp = np.array([float(rows[i]["sigma12_hat"]) for i in idx])
            e_g1 = np.array([float(rows[i]["g1"]) for i in idx]) - y

            sub_c, sub_inv = np.unique(inv_c[idx], return_inverse=True)
            w = boot_w[:, sub_c]
            b_rows = w @ np.bincount(sub_inv, minlength=sub_c.size).astype(np.float64)
            mse_g1 = float(np.mean(e_g1 * e_g1))

            for est, col_g, col_l in [
                ("g1", "g1", None),
                ("g2", "g2", None),
                ("pp", "g_pp", "lam_pp"),
                ("cov_pp", "g_cov_pp", "lam_cov_pp"),
                ("cf_half_cov", "g_cf_half_cov", "lam_cf_half_cov"),
                ("cf_full_cov", "g_cf_full_cov", "lam_cf_full_cov"),
                ("oracle_cov", "g_oracle_cov", "lam_oracle_cov"),
            ]:
                err = np.array([float(rows[i][col_g]) for i in idx]) - y
                mse = float(np.mean(err * err))
                b_mse = safe_div(w @ np.bincount(sub_inv, weights=err * err, minlength=sub_c.size), b_rows)
                b_mse_g1 = safe_div(w @ np.bincount(sub_inv, weights=e_g1 * e_g1, minlength=sub_c.size), b_rows)
                lo, hi = ci_bounds(b_mse)
                dlo, dhi = ci_bounds(b_mse - b_mse_g1)
                mean_l = 0.0 if est == "g1" else (1.0 if est == "g2" else float(np.mean([float(rows[i][col_l]) for i in idx])))
                lam_err = (
                    float(np.mean([abs(float(rows[i][col_l]) - float(rows[i]["lam_oracle_cov"])) for i in idx]))
                    if col_l is not None
                    else float(np.mean([abs((0.0 if est == "g1" else 1.0) - float(rows[i]["lam_oracle_cov"])) for i in idx]))
                )
                summary_rows.append({
                    "norm_mode": nm,
                    "regime": reg,
                    "estimator": est,
                    "n_candidates": int(sub_c.size),
                    "n_batches": int(idx.size),
                    "mean_c12_analytical": float(np.mean(c_ana)),
                    "mean_c12_empirical": float(np.mean(c_emp)),
                    "mean_sigma12_analytical": float(np.mean(s12_ana)),
                    "mean_sigma12_empirical": float(np.mean(s12_emp)),
                    "corr_c12_ana_emp": float(np.corrcoef(c_ana, c_emp)[0, 1]) if np.std(c_ana) > 1e-12 else None,
                    "mean_lambda": mean_l,
                    "mae_lambda_vs_oracle": lam_err,
                    "mse": mse,
                    "mse_ci_lo": lo,
                    "mse_ci_hi": hi,
                    "rmse": float(math.sqrt(mse)),
                    "d_mse_vs_g1": mse - mse_g1,
                    "d_mse_vs_g1_ci_lo": dlo,
                    "d_mse_vs_g1_ci_hi": dhi,
                    "mse_pct_change_vs_g1": float(100.0 * (mse - mse_g1) / mse_g1) if mse_g1 > 1e-18 else 0.0,
                })

            for l_grid in np.linspace(0.0, 1.0, 11):
                col = f"g_lam_{int(round(l_grid * 100)):03d}"
                err_l = np.array([float(rows[i][col]) for i in idx]) - y
                mse_l = float(np.mean(err_l * err_l))
                curve_rows.append({
                    "norm_mode": nm,
                    "regime": reg,
                    "lambda": float(round(l_grid, 2)),
                    "mse": mse_l,
                    "rmse": float(math.sqrt(mse_l)),
                    "rel_mse_to_g1": float(mse_l / mse_g1) if mse_g1 > 1e-18 else 1.0,
                })

    return summary_rows, curve_rows


def _build_pr3_strata(t: dict[str, Any], te_idx: np.ndarray) -> list[tuple[str, str, np.ndarray]]:
    """Build test-split slice definitions separating ordinary suites from enriched stress tests."""
    ord_mask = t["suite"][te_idx] != "gradient_overshoot_stress"
    if not ord_mask.any():
        ord_mask = np.ones(te_idx.size, dtype=bool)
    strata: list[tuple[str, str, np.ndarray]] = [("overall", "all", np.flatnonzero(ord_mask))]
    if (~ord_mask).any():
        strata.append(("overall_incl_stress", "all", np.arange(te_idx.size, dtype=np.int64)))

    for v in sorted({str(t["suite"][i]) for i in te_idx}):
        loc = np.flatnonzero(t["suite"][te_idx] == v)
        if loc.size > 0:
            strata.append(("suite", v, loc))

    for col in ("samples", "agents", "coupling", "topology", "kl_regime", "norm_mode", "direction"):
        vals = sorted({t[col][i] for i in te_idx[ord_mask]}, key=lambda x: (float(x) if isinstance(x, (int, float, np.integer, np.floating)) else str(x)))
        for v in vals:
            loc = np.flatnonzero(ord_mask & (t[col][te_idx] == v))
            if loc.size > 0:
                strata.append((col, str(v), loc))

    # Matched sample-budget stratum: candidates observed at every sample budget (no cross-suite mixing)
    all_ord_bs = sorted({int(t["samples"][i]) for i in te_idx[ord_mask]})
    if len(all_ord_bs) >= 2:
        cand_budgets: dict[int, set[int]] = {}
        for i in te_idx[ord_mask]:
            cand_budgets.setdefault(int(t["trial"][i]), set()).add(int(t["samples"][i]))
        matched_trials = {tid for tid, bs in cand_budgets.items() if len(bs) == len(all_ord_bs)}
        if matched_trials:
            is_matched = np.array([int(t["trial"][i]) in matched_trials for i in te_idx], dtype=bool)
            for b_val in all_ord_bs:
                loc = np.flatnonzero(ord_mask & is_matched & (t["samples"][te_idx] == b_val))
                if loc.size > 0:
                    strata.append(("samples_matched", str(b_val), loc))

    c = t["coupling"][te_idx]
    tr = t["triple"][te_idx]
    q = t["fourway"][te_idx]
    n = t["agents"][te_idx]
    for r_lbl, m in [
        ("additive", ord_mask & (c == 0.0) & (tr == 0.0) & (q == 0.0)),
        ("pairwise", ord_mask & (c > 0.0) & (tr == 0.0) & (q == 0.0)),
        ("threeway", ord_mask & (tr > 0.0) & (q == 0.0) & (n >= 4)),
        ("fourway", ord_mask & (q > 0.0)),
        ("destructive_interference", ord_mask & t["destructive_interference"][te_idx]),
        ("destructive_strict", ord_mask & t["destructive_strict"][te_idx]),
        ("destructive_incl_stress", t["destructive_interference"][te_idx]),
    ]:
        loc = np.flatnonzero(m)
        if loc.size > 0:
            strata.append(("game_regime", r_lbl, loc))

    # Interaction SNR bins (observable plug-in |pair| / pair_se) on ordinary rows
    snr_obs = np.abs(t["pair"][te_idx]) / np.maximum(t["pair_se"][te_idx], 1e-12)
    for b_lbl, m in [
        ("low_snr (<1)", ord_mask & (snr_obs < 1.0)),
        ("mid_snr (1..3)", ord_mask & (snr_obs >= 1.0) & (snr_obs < 3.0)),
        ("high_snr (>=3)", ord_mask & (snr_obs >= 3.0)),
    ]:
        loc = np.flatnonzero(m)
        if loc.size > 0:
            strata.append(("snr_bin", b_lbl, loc))

    # Higher-order truncation summary strata: (suite, kl_regime, norm_mode, agents)
    for a_v in sorted({float(t["alpha_kl_scale"][i]) for i in te_idx[ord_mask]}):
        for n_v in sorted({int(t["agents"][i]) for i in te_idx[ord_mask]}):
            for nm in sorted({str(t["norm_mode"][i]) for i in te_idx[ord_mask]}):
                loc = np.flatnonzero(
                    ord_mask
                    & (t["alpha_kl_scale"][te_idx] == a_v)
                    & (t["agents"][te_idx] == n_v)
                    & (t["norm_mode"][te_idx] == nm)
                )
                if loc.size > 0:
                    strata.append(("scaling_cell", f"alpha={a_v},N={n_v},norm={nm}", loc))

    return strata


def _summarize_truncation_and_scaling(
    t: dict[str, Any],
    boot_w: np.ndarray | None = None,
    row_to_grp: np.ndarray | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Summarize higher-order truncation bounds and N=2..64 KL/normalization scaling."""
    trunc_rows: list[dict[str, Any]] = []
    ord_m = t["suite"] != "gradient_overshoot_stress"
    ho_mask = ord_m if ord_m.any() else np.ones(t["n_rows"], dtype=bool)
    c = t["coupling"]
    tr = t["triple"]
    q = t["fourway"]
    regimes = [
        ("pairwise", (tr == 0.0) & (q == 0.0)),
        ("threeway (t=1)", (np.isclose(tr, 1.0)) & (q == 0.0) & (t["agents"] >= 4)),
        ("strong_threeway (t>1)", (tr > 1.0) & (q == 0.0) & (t["agents"] >= 4)),
        ("fourway (q>0)", q > 0.0),
    ]
    kls = sorted({float(x) for x in t["kl_target"] if x in (0.02, 0.05, 0.2, 0.35)} or {float(x) for x in t["kl_target"][:5]})
    for r_name, r_mask in regimes:
        if not r_mask.any():
            continue
        for topo in sorted({str(x) for x in t["topology"]}):
            sub = ho_mask & r_mask & (t["topology"] == topo)
            if not sub.any():
                continue
            r3 = np.abs(t["oracle_remainder"][sub])
            bnd = t["anova_r3_bound"][sub]
            rel = t["rel_trunc_err_r3_over_i2"][sub]
            rel_fin = rel[np.isfinite(rel)]
            trunc_rows.append({
                "regime": r_name,
                "topology": topo,
                "n_batches": int(sub.sum()),
                "mean_abs_r3": float(np.mean(r3)),
                "p95_abs_r3": float(np.percentile(r3, 95)),
                "mean_anova_bound": float(np.mean(bnd)),
                "mean_ratio_r3_over_bound": float(np.mean(r3 / np.maximum(bnd, 1e-18))) if (bnd > 1e-12).any() else None,
                "bound_satisfied_frac": float(np.mean(t["anova_bound_satisfied"][sub])),
                "median_rel_r3_over_i2": float(np.median(rel_fin)) if rel_fin.size > 0 else None,
                "n_valid_rel_ratio": int(rel_fin.size),
                "neg_i2_r3_frac": float(np.mean(t["i2_r3_sign"][sub] < 0)),
                "destructive_frac": float(np.mean(t["destructive_interference"][sub])),
            })
        for kl in kls:
            sub_kl = ho_mask & r_mask & np.isclose(t["kl_target"], kl)
            if not sub_kl.any():
                continue
            r3 = np.abs(t["oracle_remainder"][sub_kl])
            bnd = t["anova_r3_bound"][sub_kl]
            trunc_rows.append({
                "regime": f"{r_name}|kl={kl}",
                "topology": "all",
                "n_batches": int(sub_kl.sum()),
                "mean_abs_r3": float(np.mean(r3)),
                "p95_abs_r3": float(np.percentile(r3, 95)),
                "mean_anova_bound": float(np.mean(bnd)),
                "mean_ratio_r3_over_bound": float(np.mean(r3 / np.maximum(bnd, 1e-18))) if (bnd > 1e-12).any() else None,
                "bound_satisfied_frac": float(np.mean(t["anova_bound_satisfied"][sub_kl])),
                "median_rel_r3_over_i2": None,
                "n_valid_rel_ratio": int(np.isfinite(t["rel_trunc_err_r3_over_i2"][sub_kl]).sum()),
                "neg_i2_r3_frac": float(np.mean(t["i2_r3_sign"][sub_kl] < 0)),
                "destructive_frac": float(np.mean(t["destructive_interference"][sub_kl])),
            })

    # Scope team-size/KL scaling table strictly to the balanced team_scaling suite when present
    ts_mask = t["suite"] == "team_scaling"
    sc_base = ts_mask if ts_mask.any() else np.ones(t["n_rows"], dtype=bool)
    scaling_rows: list[dict[str, Any]] = []
    for kr in sorted({str(x) for x in t["kl_regime"][sc_base]}):
        for nm in sorted({str(x) for x in t["norm_mode"][sc_base]}):
            for n_val in sorted({int(x) for x in t["agents"][sc_base]}):
                m = sc_base & (t["kl_regime"] == kr) & (t["norm_mode"] == nm) & (t["agents"] == n_val)
                if not m.any():
                    continue
                y = t["true_gain"][m]
                valid_jis = t["joint_is_valid"][m] & np.isfinite(t["joint_is"][m])
                e_jis = t["joint_is"][m][valid_jis] - y[valid_jis]
                cov_err = t["g_cov_pp"][m] - y
                cov_lo = cov_hi = None
                if boot_w is not None and row_to_grp is not None and boot_w.shape[0] > 0:
                    grps_m, inv_m = np.unique(row_to_grp[m], return_inverse=True)
                    wm = boot_w[:, grps_m]
                    bm = wm @ np.bincount(inv_m, minlength=grps_m.size).astype(np.float64)
                    b_cov = np.sqrt(safe_div(wm @ np.bincount(inv_m, weights=cov_err * cov_err, minlength=grps_m.size), bm))
                    cov_lo, cov_hi = ci_bounds(b_cov)
                scaling_rows.append({
                    "kl_regime": kr,
                    "norm_mode": nm,
                    "agents": n_val,
                    "n_batches": int(m.sum()),
                    "mean_kl_target": float(np.mean(t["kl_target"][m])),
                    "mean_chi2_sum": float(np.mean(t["chi2_sum"][m])),
                    "mean_ratio_var_pair": float(np.mean(t["ratio_var_pair"][m])),
                    "mean_ratio_higher_moment": float(np.mean(t["ratio_higher_moment"][m])),
                    "oracle_g1_rmse": float(np.sqrt(np.mean((t["oracle_g1"][m] - y) ** 2))),
                    "oracle_g2_rmse": float(np.sqrt(np.mean((t["oracle_g2"][m] - y) ** 2))),
                    "g1_rmse": float(np.sqrt(np.mean((t["g1"][m] - y) ** 2))),
                    "g2_rmse": float(np.sqrt(np.mean((t["g2"][m] - y) ** 2))),
                    "cov_pp_rmse": float(np.sqrt(np.mean(cov_err * cov_err))),
                    "cov_pp_rmse_ci_lo": cov_lo,
                    "cov_pp_rmse_ci_hi": cov_hi,
                    "cf_full_cov_rmse": float(np.sqrt(np.mean((t["g_cf_full_cov_pp"][m] - y) ** 2))),
                    "joint_is_rmse": float(np.sqrt(np.mean(e_jis * e_jis))) if e_jis.size > 0 else None,
                    "joint_is_valid_frac": float(np.mean(t["joint_is_valid"][m])),
                    "mean_ess_fraction": float(np.mean(t["ess_fraction"][m])),
                    "mean_abs_c12": float(np.mean(np.abs(t["c12"][m]))),
                })
    return trunc_rows, scaling_rows


def _compute_paired_and_interval_diagnostics(
    t: dict[str, Any],
    test_idx: np.ndarray,
    preds_test: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    boot_w: np.ndarray,
    row_to_grp: np.ndarray,
    tol: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute key paired cluster-bootstrap contrasts and empirical 95% interval coverage."""
    ord_mask = t["suite"][test_idx] != "gradient_overshoot_stress"
    if not ord_mask.any():
        ord_mask = np.ones(test_idx.size, dtype=bool)
    loc = np.flatnonzero(ord_mask)
    grows = test_idx[loc]
    y = t["true_gain"][grows]
    harm = y < -tol
    grps_sub, inv_g = np.unique(row_to_grp[grows], return_inverse=True)
    n_g = int(grps_sub.size)
    w = boot_w[:, grps_sub] if boot_w.shape[0] > 0 else np.empty((0, n_g))
    has_boot = w.shape[0] > 0
    n_b_g = np.bincount(inv_g, minlength=n_g).astype(np.float64)
    n_h_g = np.bincount(inv_g, weights=harm.astype(np.float64), minlength=n_g)
    b_rows = (w @ n_b_g) if has_boot else np.empty(0)
    b_harm = (w @ n_h_g) if has_boot else np.empty(0)

    def _rmse_boot(est: str) -> tuple[float, np.ndarray]:
        err = preds_test[est][0][loc] - y
        pt = float(math.sqrt(float(np.mean(err * err))))
        if not has_boot:
            return pt, np.empty(0)
        b_vals = np.sqrt(safe_div(w @ np.bincount(inv_g, weights=err * err, minlength=n_g), b_rows))
        return pt, b_vals

    def _far_boot(est: str) -> tuple[float | None, np.ndarray]:
        if not harm.any():
            return None, np.empty(0)
        acc_h = (preds_test[est][0][loc] > 0.0) & harm
        pt = float(np.mean(acc_h[harm]))
        if not has_boot:
            return pt, np.empty(0)
        b_vals = safe_div(w @ np.bincount(inv_g, weights=acc_h.astype(np.float64), minlength=n_g), b_harm)
        return pt, b_vals

    contrasts: list[dict[str, Any]] = []
    for lhs, rhs in [
        ("cov_pp", "g1"),
        ("cov_pp", "g2"),
        ("cov_pp", "pp"),
        ("cov_pp", "fit_global"),
        ("eb_tuned", "fit_global"),
        ("adaptive_learned", "fit_global"),
        ("cf_full_cov_pp", "cov_pp"),
        ("cf_full_cov_pp", "cf_half_cov_pp"),
        ("cf_full_cov_pp", "g2"),
    ]:
        if lhs not in preds_test or rhs not in preds_test:
            continue
        pt_l, b_l = _rmse_boot(lhs)
        pt_r, b_r = _rmse_boot(rhs)
        lo, hi = ci_bounds(b_l - b_r) if has_boot else (None, None)
        far_l, bf_l = _far_boot(lhs)
        far_r, bf_r = _far_boot(rhs)
        flo, fhi = ci_bounds(bf_l - bf_r) if (has_boot and far_l is not None and far_r is not None) else (None, None)
        contrasts.append({
            "lhs": lhs,
            "rhs": rhs,
            "n_groups": n_g,
            "n_batches": int(loc.size),
            "lhs_rmse": pt_l,
            "rhs_rmse": pt_r,
            "d_rmse": pt_l - pt_r,
            "d_rmse_ci_lo": lo,
            "d_rmse_ci_hi": hi,
            "d_far": (far_l - far_r) if (far_l is not None and far_r is not None) else None,
            "d_far_ci_lo": flo,
            "d_far_ci_hi": fhi,
        })

    # Empirical 95% nominal CI coverage comparing plug-in SE vs transition bootstrap SE
    cov_rows: list[dict[str, Any]] = []
    for est, se_type, col_boot in [
        ("g1", "plugin", None),
        ("g2", "plugin", None),
        ("pp", "plugin", None),
        ("cov_pp", "plugin", None),
        ("cf_half_cov_pp", "plugin", None),
        ("cf_full_cov_pp", "plugin", None),
        ("fit_global", "plugin", None),
        ("eb_tuned", "plugin", None),
        ("cov_pp", "boot_trans", "se_boot_cov_pp"),
        ("cf_full_cov_pp", "boot_trans", "se_boot_cf_full_cov_pp"),
    ]:
        if est not in preds_test:
            continue
        pred = preds_test[est][0][loc]
        se = t[col_boot][grows] if col_boot is not None else preds_test[est][2][loc]
        valid = np.isfinite(se)
        if not valid.any():
            continue
        cov_rows.append({
            "scope": "all_ordinary_test" if col_boot is None else "finite_boot_test",
            "samples_bin": "all",
            "estimator": est,
            "se_type": se_type,
            "n_batches": int(valid.sum()),
            "mean_se": float(np.mean(se[valid])),
            "empirical_coverage_95": float(np.mean(np.abs(pred[valid] - y[valid]) <= 1.96 * se[valid])),
        })

    # Matched subset & by-sample-budget comparison between plug-in and boot_trans
    for est, col_boot in [("cov_pp", "se_boot_cov_pp"), ("cf_full_cov_pp", "se_boot_cf_full_cov_pp")]:
        b_se = t[col_boot][grows]
        m = np.isfinite(b_se)
        if not m.any():
            continue
        p_se = preds_test[est][2][loc]
        err = np.abs(preds_test[est][0][loc] - y)
        cov_rows.append({
            "scope": "matched_boot_subset",
            "samples_bin": "all",
            "estimator": est,
            "se_type": "plugin",
            "n_batches": int(m.sum()),
            "mean_se": float(np.mean(p_se[m])),
            "empirical_coverage_95": float(np.mean(err[m] <= 1.96 * p_se[m])),
        })
        for b_val in sorted({int(x) for x in t["samples"][grows][m]}):
            mb = m & (t["samples"][grows] == b_val)
            for se_lbl, s_vec in [("plugin", p_se), ("boot_trans", b_se)]:
                cov_rows.append({
                    "scope": "matched_boot_subset",
                    "samples_bin": str(b_val),
                    "estimator": est,
                    "se_type": se_lbl,
                    "n_batches": int(mb.sum()),
                    "mean_se": float(np.mean(s_vec[mb])),
                    "empirical_coverage_95": float(np.mean(err[mb] <= 1.96 * s_vec[mb])),
                })

    return contrasts, cov_rows


def _combine_tables(paths: list[Path], tol: float = 1e-8) -> dict[str, Any]:
    """Combine multiple PR #3 trials.csv tables with globally unique trial and group IDs."""
    tables = [_load_suite_table(p) for p in paths]
    if len(tables) == 1:
        return tables[0]
    offset_trial = 0
    offset_group = 0
    adjusted: list[dict[str, Any]] = []
    for src_idx, tb in enumerate(tables):
        t_copy = dict(tb)
        t_copy["trial"] = tb["trial"] + offset_trial
        t_copy["group_id"] = tb["group_id"] + offset_group
        offset_trial = int(t_copy["trial"].max()) + 1
        offset_group = int(t_copy["group_id"].max()) + 1
        adjusted.append(t_copy)

    merged: dict[str, Any] = {"n_rows": sum(tb["n_rows"] for tb in adjusted)}
    for k in adjusted[0]:
        if k == "n_rows":
            continue
        merged[k] = np.concatenate([tb[k] for tb in adjusted])
    validate_pr3_table(merged, tol=max(float(tol), 1e-8))
    return merged


def run_pr3_analysis(
    suite_dirs: dict[str, Path],
    output_dir: Path,
    n_boot: int = 2000,
    seed: int = 0,
    tol: float = 1e-10,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Run unified PR #3 statistical, covariance, shrinkage, decision, and scaling analysis."""
    output_dir.mkdir(parents=True, exist_ok=True)
    requested_suites = list(suite_dirs.keys())
    present_suites: list[str] = []
    missing_requested_suites: list[str] = []
    trial_tables: dict[str, Path] = {}
    for k, p in suite_dirs.items():
        art_name = _expected_suite_artifact(k)
        art_path = p / art_name
        if not art_path.is_file():
            missing_requested_suites.append(k)
            continue
        present_suites.append(k)
        if (p / "trials.csv").is_file():
            trial_tables[k] = p / "trials.csv"

    if missing_requested_suites and not allow_partial:
        raise FileNotFoundError(
            f"Missing required artifact(s) for requested PR #3 suite(s): {missing_requested_suites}. "
            "Pass allow_partial=True / --allow-partial to analyze available subsets."
        )
    if not trial_tables:
        raise ValueError("No trials.csv found in suite_dirs")

    missing_canonical_suites = [s for s in CANONICAL_PR3_SUITES if s not in present_suites]
    suite_coverage = {
        "canonical_suites": list(CANONICAL_PR3_SUITES),
        "requested_suites": requested_suites,
        "present_suites": present_suites,
        "trial_suites_loaded": list(trial_tables.keys()),
        "missing_requested_suites": missing_requested_suites,
        "missing_canonical_suites": missing_canonical_suites,
        "is_complete_phase05": (len(missing_requested_suites) == 0 and len(missing_canonical_suites) == 0),
        "allow_partial": bool(allow_partial),
    }

    t_all = _combine_tables(list(trial_tables.values()), tol=max(float(tol), 1e-8))
    train_idx = np.flatnonzero(t_all["split"] == "train")
    val_idx = np.flatnonzero(t_all["split"] == "val")
    test_idx = np.flatnonzero(t_all["split"] == "test")
    if train_idx.size == 0 or val_idx.size == 0 or test_idx.size == 0:
        raise ValueError("PR #3 analysis requires non-empty train, val, and test partitions")

    # Independent group-cluster bootstrap weights respecting shared group_id across budgets/norms
    _, row_to_grp = np.unique(t_all["group_id"], return_inverse=True)
    n_grp = int(row_to_grp.max()) + 1
    grp_first = np.array([int(np.flatnonzero(row_to_grp == g)[0]) for g in range(n_grp)], dtype=np.int64)
    cell_tups = [
        (str(t_all["suite"][i]), int(t_all["agents"][i]), float(t_all["coupling"][i]), str(t_all["kl_regime"][i]))
        for i in grp_first
    ]
    cell_map = {k: idx for idx, k in enumerate(sorted(set(cell_tups)))}
    grp_cells = np.array([cell_map[k] for k in cell_tups], dtype=np.int64)
    boot_w = make_bootstrap_weights(grp_cells, n_boot=n_boot, seed=seed, stratify_by_cell=True)

    preds_by_split, shrink_meta = _fit_and_predict_shrinkage_family(t_all, train_idx, val_idx, test_idx)

    # Stratified evaluation on untouched test split ONLY
    strata = _build_pr3_strata(t_all, test_idx)
    strat_rows: list[dict[str, Any]] = []
    for s_name, s_val, loc in strata:
        strat_rows.extend(
            _summarize_pr3_slice(s_name, s_val, loc, test_idx, t_all, preds_by_split["test"], boot_w, row_to_grp, tol)
        )

    penalty_rows, rc_rows, matched_rows = _evaluate_decision_penalties_and_coverage(
        t_all, val_idx, test_idx, preds_by_split, tol
    )
    # Run M0/M1/M2/M3 predictive comparison on ordinary distribution (not enriched overshoot stress)
    ord_tr = train_idx[t_all["suite"][train_idx] != "gradient_overshoot_stress"]
    ord_va = val_idx[t_all["suite"][val_idx] != "gradient_overshoot_stress"]
    ord_te = test_idx[t_all["suite"][test_idx] != "gradient_overshoot_stress"]
    heldout_rows = _evaluate_pr3_heldout_models(
        t_all,
        ord_tr if ord_tr.size > 0 else train_idx,
        ord_va if ord_va.size > 0 else val_idx,
        ord_te if ord_te.size > 0 else test_idx,
        tol,
    )
    trunc_rows, scaling_rows = _summarize_truncation_and_scaling(t_all, boot_w=boot_w, row_to_grp=row_to_grp)
    paired_contrasts, interval_cov_rows = _compute_paired_and_interval_diagnostics(
        t_all, test_idx, preds_by_split["test"], boot_w, row_to_grp, tol
    )

    add_cov_summary: list[dict[str, Any]] = []
    add_cov_curves: list[dict[str, Any]] = []
    for k in ("additive_covariance", "pilot"):
        if k in suite_dirs and (suite_dirs[k] / "additive_cov.csv").is_file():
            add_cov_summary, add_cov_curves = analyze_additive_cov_suite(suite_dirs[k], n_boot=min(n_boot, 1000), seed=seed)
            if k == "additive_covariance":
                break

    bench_rows: list[dict[str, Any]] = []
    for k in ("team_scaling", "pilot"):
        if k in suite_dirs and (suite_dirs[k] / "benchmarks.csv").is_file():
            bench_rows = _read_csv_dicts(suite_dirs[k] / "benchmarks.csv")
            if k == "team_scaling":
                break

    uneq_rows: list[dict[str, Any]] = []
    if "pilot" in suite_dirs and (suite_dirs["pilot"] / "crossfit_unequal.csv").is_file():
        uneq_rows = _read_csv_dicts(suite_dirs["pilot"] / "crossfit_unequal.csv")

    write_csv(output_dir / "pr3_stratified_shrinkage.csv", strat_rows)
    write_csv(output_dir / "pr3_decision_penalties.csv", penalty_rows)
    write_csv(output_dir / "pr3_risk_coverage.csv", rc_rows)
    write_csv(output_dir / "pr3_matched_coverage.csv", matched_rows)
    write_csv(output_dir / "pr3_heldout_models.csv", heldout_rows)
    write_csv(output_dir / "pr3_truncation.csv", trunc_rows)
    write_csv(output_dir / "pr3_team_scaling.csv", scaling_rows)
    write_csv(output_dir / "pr3_paired_contrasts.csv", paired_contrasts)
    write_csv(output_dir / "pr3_interval_coverage.csv", interval_cov_rows)
    if add_cov_summary:
        write_csv(output_dir / "pr3_additive_cov_summary.csv", add_cov_summary)
        write_csv(output_dir / "pr3_additive_cov_curves.csv", add_cov_curves)
    if bench_rows:
        write_csv(output_dir / "pr3_benchmarks.csv", bench_rows)
    if uneq_rows:
        write_csv(output_dir / "pr3_crossfit_unequal.csv", uneq_rows)

    meta_out = {
        "n_total_rows": t_all["n_rows"],
        "n_groups": n_grp,
        "n_boot": n_boot,
        "suite_coverage": suite_coverage,
        "shrinkage_meta": shrink_meta,
        "paired_contrasts": paired_contrasts,
        "validation": validate_pr3_table(t_all, tol=max(float(tol), 1e-8)),
    }
    (output_dir / "pr3_meta.json").write_text(json.dumps(meta_out, indent=2) + "\n")

    return {
        "meta": meta_out,
        "stratified": strat_rows,
        "penalties": penalty_rows,
        "risk_coverage": rc_rows,
        "matched_coverage": matched_rows,
        "heldout": heldout_rows,
        "truncation": trunc_rows,
        "scaling": scaling_rows,
        "paired_contrasts": paired_contrasts,
        "interval_coverage": interval_cov_rows,
        "add_cov_summary": add_cov_summary,
        "add_cov_curves": add_cov_curves,
        "benchmarks": bench_rows,
        "unequal_cf": uneq_rows,
        "raw_test": {k: v[test_idx] if isinstance(v, np.ndarray) else v for k, v in t_all.items()},
        "preds_test": preds_by_split["test"],
    }
