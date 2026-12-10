"""Stratified error decomposition, paired tests, FDR correction, and matched-KL exploratory metrics."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .bootstrap import ci_bounds, safe_div
from .data import ESTIMATORS, METHODS, ORACLE_FOR, CandidateTable, TrialTable
from .validation import validate_trials


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction evaluation for incomplete beta (Lentz's method)."""
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) for x in [0, 1]."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def paired_cluster_ttest_pvalue(cluster_diffs: np.ndarray) -> float | None:
    """Two-sided paired t-test p-value across independent candidate clusters."""
    vals = np.asarray(cluster_diffs, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    k = int(vals.size)
    if k < 2:
        return None
    mean = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1))
    if sd <= 1e-15:
        return 1.0 if abs(mean) <= 1e-15 else 0.0
    t_stat = abs(mean) / (sd / math.sqrt(k))
    df = k - 1
    x = df / (df + t_stat * t_stat)
    return float(min(1.0, max(0.0, regularized_betainc(0.5 * df, 0.5, x))))


def benjamini_hochberg(p_values: list[float | None]) -> list[float | None]:
    """Benjamini-Hochberg FDR adjusted q-values preserving None positions."""
    valid_idx = [i for i, p in enumerate(p_values) if p is not None and np.isfinite(p)]
    out: list[float | None] = [None] * len(p_values)
    m = len(valid_idx)
    if m == 0:
        return out
    ordered = sorted(valid_idx, key=lambda i: float(p_values[i]))  # type: ignore[arg-type]
    running_min = 1.0
    for rank_rev, orig_idx in enumerate(reversed(ordered)):
        rank = m - rank_rev
        p = float(p_values[orig_idx])  # type: ignore[arg-type]
        q = min(running_min, (m * p) / rank)
        running_min = q
        out[orig_idx] = min(1.0, max(0.0, q))
    return out


def build_candidate_table(trials: TrialTable, tol: float = 1e-10) -> CandidateTable:
    """Aggregate batch rows into candidate-level cluster totals after structural validation."""
    validate_trials(trials, check_invariants=False, tol=tol)
    unique_trials, inv = np.unique(trials.trial, return_inverse=True)
    n_cand = int(unique_trials.size)

    first_idx = np.empty(n_cand, dtype=np.int64)
    for c in range(n_cand):
        first_idx[c] = int(np.flatnonzero(inv == c)[0])

    cell_tuples_first = [
        (
            int(trials.agents[i]),
            str(trials.topology[i]),
            float(trials.coupling[i]),
            float(trials.triple[i]),
            float(trials.kl_target[i]),
            str(trials.direction[i]),
        )
        for i in first_idx
    ]
    unique_cells = sorted(set(cell_tuples_first), key=lambda x: (x[0], x[1], x[2], x[3], x[4], x[5]))
    cell_to_id = {k: i for i, k in enumerate(unique_cells)}
    cell_ids = np.array([cell_to_id[k] for k in cell_tuples_first], dtype=np.int64)

    def sum_by_cand(values: np.ndarray) -> np.ndarray:
        return np.bincount(inv, weights=values.astype(np.float64), minlength=n_cand)

    true = trials.true_gain
    harm = (true < -tol).astype(np.float64)
    ben = (true > tol).astype(np.float64)
    dec = ((true < -tol) | (true > tol)).astype(np.float64)

    true_cand = trials.true_gain[first_idx]
    is_harm_cand = (true_cand < -tol).astype(np.float64)
    is_ben_cand = (true_cand > tol).astype(np.float64)

    sum_sq_err: dict[str, np.ndarray] = {}
    sum_abs_err: dict[str, np.ndarray] = {}
    sum_err: dict[str, np.ndarray] = {}
    sum_oracle_sq_err: dict[str, np.ndarray] = {}
    sum_sample_sq_err: dict[str, np.ndarray] = {}
    sum_sampling_se: dict[str, np.ndarray] = {}
    sum_fa: dict[str, np.ndarray] = {}
    sum_fr: dict[str, np.ndarray] = {}
    sum_sign_err: dict[str, np.ndarray] = {}
    sum_accept: dict[str, np.ndarray] = {}

    for m in METHODS:
        pred = getattr(trials, m)
        oracle = getattr(trials, ORACLE_FOR[m])
        err = pred - true
        e_ora = oracle - true
        e_smp = pred - oracle
        acc = (pred >= -tol).astype(np.float64)

        sum_sq_err[m] = sum_by_cand(err ** 2)
        sum_abs_err[m] = sum_by_cand(np.abs(err))
        sum_err[m] = sum_by_cand(err)
        sum_oracle_sq_err[m] = sum_by_cand(e_ora ** 2)
        sum_sample_sq_err[m] = sum_by_cand(e_smp ** 2)
        sum_sampling_se[m] = (
            sum_by_cand(getattr(trials, m + "_se"))
            if m in ESTIMATORS
            else np.zeros(n_cand, dtype=np.float64)
        )
        sum_fa[m] = sum_by_cand(harm * acc)
        sum_fr[m] = sum_by_cand(ben * (1.0 - acc))
        sum_sign_err[m] = sum_by_cand(dec * (acc != (ben > 0.5)).astype(np.float64))
        sum_accept[m] = sum_by_cand(acc)

    e1 = trials.g1 - true
    e2 = trials.g2 - true
    ej = trials.joint_is - true
    acc1 = trials.g1 >= -tol
    acc2 = trials.g2 >= -tol
    harm_b = true < -tol
    ben_b = true > tol

    return CandidateTable(
        n_candidates=n_cand,
        trial_ids=unique_trials,
        cell_ids=cell_ids,
        cell_keys=unique_cells,
        agents=trials.agents[first_idx],
        topology=trials.topology[first_idx],
        coupling=trials.coupling[first_idx],
        triple=trials.triple[first_idx],
        kl_target=trials.kl_target[first_idx],
        direction=trials.direction[first_idx],
        n_batches=np.bincount(inv, minlength=n_cand).astype(np.float64),
        n_harmful=sum_by_cand(harm),
        n_beneficial=sum_by_cand(ben),
        n_decisive=sum_by_cand(dec),
        is_harmful_cand=is_harm_cand,
        is_beneficial_cand=is_ben_cand,
        sum_sq_err=sum_sq_err,
        sum_abs_err=sum_abs_err,
        sum_err=sum_err,
        sum_oracle_sq_err=sum_oracle_sq_err,
        sum_sample_sq_err=sum_sample_sq_err,
        sum_sampling_se=sum_sampling_se,
        sum_fa=sum_fa,
        sum_fr=sum_fr,
        sum_sign_err=sum_sign_err,
        sum_accept=sum_accept,
        pair_d_sq_21=sum_by_cand(e2 ** 2 - e1 ** 2),
        pair_d_abs_21=sum_by_cand(np.abs(e2) - np.abs(e1)),
        pair_win_ae_21=sum_by_cand((np.abs(e2) < np.abs(e1)).astype(np.float64)),
        pair_d_sq_j1=sum_by_cand(ej ** 2 - e1 ** 2),
        pair_d_abs_j1=sum_by_cand(np.abs(ej) - np.abs(e1)),
        pair_win_ae_j1=sum_by_cand((np.abs(ej) < np.abs(e1)).astype(np.float64)),
        pair_d_sq_2j=sum_by_cand(e2 ** 2 - ej ** 2),
        pair_d_abs_2j=sum_by_cand(np.abs(e2) - np.abs(ej)),
        pair_win_ae_2j=sum_by_cand((np.abs(e2) < np.abs(ej)).astype(np.float64)),
        mcnemar_harm_both_fa=sum_by_cand((harm_b & acc1 & acc2).astype(np.float64)),
        mcnemar_harm_g1_only_fa=sum_by_cand((harm_b & acc1 & ~acc2).astype(np.float64)),
        mcnemar_harm_g2_only_fa=sum_by_cand((harm_b & ~acc1 & acc2).astype(np.float64)),
        mcnemar_harm_both_rej=sum_by_cand((harm_b & ~acc1 & ~acc2).astype(np.float64)),
        mcnemar_ben_both_fr=sum_by_cand((ben_b & ~acc1 & ~acc2).astype(np.float64)),
        mcnemar_ben_g1_only_fr=sum_by_cand((ben_b & ~acc1 & acc2).astype(np.float64)),
        mcnemar_ben_g2_only_fr=sum_by_cand((ben_b & acc1 & ~acc2).astype(np.float64)),
        mcnemar_ben_both_acc=sum_by_cand((ben_b & acc1 & acc2).astype(np.float64)),
    )


def compute_matched_kl_utility(trials: TrialTable, row_mask: np.ndarray) -> dict[str, float | None]:
    """Exploratory within-cell association and raw uncalibrated skill scores (in-sample)."""
    idx = np.flatnonzero(row_mask)
    if idx.size < 3:
        return {
            "within_cell_skill_g1": None,
            "within_cell_skill_g2": None,
            "within_cell_partial_r_pair": None,
            "within_cell_ols_slope_pair": None,
            "pair_snr": None,
        }

    cells = trials.cell_tuples()
    cell_groups: dict[tuple[Any, ...], list[int]] = {}
    for i in idx:
        cell_groups.setdefault(cells[i], []).append(int(i))

    y_c_list, g1_c_list, pair_c_list = [], [], []
    tot_var_y = 0.0
    tot_sse_1 = 0.0
    tot_sse_2 = 0.0

    for g_idx in cell_groups.values():
        arr_idx = np.asarray(g_idx, dtype=np.int64)
        y = trials.true_gain[arr_idx]
        g1 = trials.g1[arr_idx]
        g2 = trials.g2[arr_idx]
        p = trials.pair[arr_idx]

        yc = y - np.mean(y)
        tot_var_y += float(np.sum(yc ** 2))
        tot_sse_1 += float(np.sum((g1 - y) ** 2))
        tot_sse_2 += float(np.sum((g2 - y) ** 2))

        y_c_list.append(yc)
        g1_c_list.append(g1 - np.mean(g1))
        pair_c_list.append(p - np.mean(p))

    yc_all = np.concatenate(y_c_list)
    g1c_all = np.concatenate(g1_c_list)
    pc_all = np.concatenate(pair_c_list)

    denom_g1 = float(g1c_all @ g1c_all)
    if denom_g1 > 1e-18:
        y_res = yc_all - ((yc_all @ g1c_all) / denom_g1) * g1c_all
        p_res = pc_all - ((pc_all @ g1c_all) / denom_g1) * g1c_all
    else:
        y_res = yc_all
        p_res = pc_all

    norm_y = float(np.sqrt(y_res @ y_res))
    norm_p = float(np.sqrt(p_res @ p_res))
    partial_r = float((y_res @ p_res) / (norm_y * norm_p)) if (norm_y > 1e-15 and norm_p > 1e-15) else None
    ols_slope = float((y_res @ p_res) / (p_res @ p_res)) if (p_res @ p_res) > 1e-18 else None

    op = trials.oracle_pair[idx]
    pe = trials.pair[idx] - op
    pe_rms = float(np.sqrt(np.mean(pe ** 2)))
    op_rms = float(np.sqrt(np.mean(op ** 2)))
    pair_snr = float(op_rms / pe_rms) if pe_rms > 0 else None

    return {
        "within_cell_skill_g1": float(1.0 - tot_sse_1 / tot_var_y) if tot_var_y > 1e-18 else None,
        "within_cell_skill_g2": float(1.0 - tot_sse_2 / tot_var_y) if tot_var_y > 1e-18 else None,
        "within_cell_partial_r_pair": partial_r,
        "within_cell_ols_slope_pair": ols_slope,
        "pair_snr": pair_snr,
    }


def analyze_stratum(
    stratum_name: str,
    stratum_value: str,
    cand: CandidateTable,
    cand_mask: np.ndarray,
    boot_weights: np.ndarray,
    trials: TrialTable | None = None,
    row_mask: np.ndarray | None = None,
    min_support_candidates: int = 20,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute stratified metrics and paired comparisons with candidate-cluster bootstrap CIs."""
    c_idx = np.flatnonzero(cand_mask)
    if c_idx.size == 0:
        return [], []

    w = boot_weights[:, c_idx]
    has_boot = w.shape[0] > 0

    tot_b = float(cand.n_batches[c_idx].sum())
    tot_harm = float(cand.n_harmful[c_idx].sum())
    tot_ben = float(cand.n_beneficial[c_idx].sum())
    tot_dec = float(cand.n_decisive[c_idx].sum())
    harm_cands = int(cand.is_harmful_cand[c_idx].sum())
    ben_cands = int(cand.is_beneficial_cand[c_idx].sum())
    far_low_support = 0 < harm_cands < min_support_candidates
    frr_low_support = 0 < ben_cands < min_support_candidates

    if has_boot:
        b_batches = w @ cand.n_batches[c_idx]
        b_harm = w @ cand.n_harmful[c_idx]
        b_ben = w @ cand.n_beneficial[c_idx]
        b_dec = w @ cand.n_decisive[c_idx]
    else:
        b_batches = b_harm = b_ben = b_dec = np.empty(0)

    method_rows: list[dict[str, Any]] = []
    boot_rmse: dict[str, np.ndarray] = {}
    boot_far: dict[str, np.ndarray] = {}
    boot_frr: dict[str, np.ndarray] = {}
    point_metrics: dict[str, dict[str, float | None]] = {}

    for m in METHODS:
        mse = float(cand.sum_sq_err[m][c_idx].sum() / tot_b)
        rmse = float(np.sqrt(mse))
        mae = float(cand.sum_abs_err[m][c_idx].sum() / tot_b)
        bias = float(cand.sum_err[m][c_idx].sum() / tot_b)
        oracle_rmse = float(np.sqrt(cand.sum_oracle_sq_err[m][c_idx].sum() / tot_b))
        sample_rmse = float(np.sqrt(cand.sum_sample_sq_err[m][c_idx].sum() / tot_b))
        far = float(cand.sum_fa[m][c_idx].sum() / tot_harm) if tot_harm > 0 else None
        frr = float(cand.sum_fr[m][c_idx].sum() / tot_ben) if tot_ben > 0 else None
        sign_err = float(cand.sum_sign_err[m][c_idx].sum() / tot_dec) if tot_dec > 0 else None
        accept_rate = float(cand.sum_accept[m][c_idx].sum() / tot_b)
        mean_se = float(cand.sum_sampling_se[m][c_idx].sum() / tot_b) if m in ESTIMATORS else None

        if has_boot:
            brmse = np.sqrt(safe_div(w @ cand.sum_sq_err[m][c_idx], b_batches))
            bmae = safe_div(w @ cand.sum_abs_err[m][c_idx], b_batches)
            bbias = safe_div(w @ cand.sum_err[m][c_idx], b_batches)
            bfar = safe_div(w @ cand.sum_fa[m][c_idx], b_harm)
            bfrr = safe_div(w @ cand.sum_fr[m][c_idx], b_ben)
            bsign = safe_div(w @ cand.sum_sign_err[m][c_idx], b_dec)
        else:
            brmse = bmae = bbias = bfar = bfrr = bsign = np.empty(0)

        boot_rmse[m] = brmse
        boot_far[m] = bfar
        boot_frr[m] = bfrr

        rmse_lo, rmse_hi = ci_bounds(brmse)
        mae_lo, mae_hi = ci_bounds(bmae)
        bias_lo, bias_hi = ci_bounds(bbias)
        far_lo, far_hi = ci_bounds(bfar) if far is not None else (None, None)
        frr_lo, frr_hi = ci_bounds(bfrr) if frr is not None else (None, None)
        sign_lo, sign_hi = ci_bounds(bsign) if sign_err is not None else (None, None)

        point_metrics[m] = {"rmse": rmse, "mse": mse, "mae": mae, "far": far, "frr": frr}
        method_rows.append({
            "stratum": stratum_name,
            "value": stratum_value,
            "method": m,
            "n_candidates": int(c_idx.size),
            "n_batches": int(tot_b),
            "harmful_candidates": harm_cands,
            "beneficial_candidates": ben_cands,
            "harmful_batches": int(tot_harm),
            "beneficial_batches": int(tot_ben),
            "far_low_support": far_low_support,
            "frr_low_support": frr_low_support,
            "rmse": rmse,
            "rmse_ci_lo": rmse_lo,
            "rmse_ci_hi": rmse_hi,
            "oracle_rmse": oracle_rmse,
            "sample_rmse": sample_rmse,
            "mae": mae,
            "mae_ci_lo": mae_lo,
            "mae_ci_hi": mae_hi,
            "bias": bias,
            "bias_ci_lo": bias_lo,
            "bias_ci_hi": bias_hi,
            "far": far,
            "far_ci_lo": far_lo,
            "far_ci_hi": far_hi,
            "frr": frr,
            "frr_ci_lo": frr_lo,
            "frr_ci_hi": frr_hi,
            "sign_error": sign_err,
            "sign_error_ci_lo": sign_lo,
            "sign_error_ci_hi": sign_hi,
            "mean_sampling_se": mean_se,
            "accept_rate": accept_rate,
        })

    mk_util = (
        compute_matched_kl_utility(trials, row_mask)
        if trials is not None and row_mask is not None
        else {
            "within_cell_skill_g1": None,
            "within_cell_skill_g2": None,
            "within_cell_partial_r_pair": None,
            "within_cell_ols_slope_pair": None,
            "pair_snr": None,
        }
    )

    comparisons = [
        ("g2_vs_g1", "g2", "g1", cand.pair_d_abs_21, cand.pair_d_sq_21, cand.pair_win_ae_21),
        ("joint_is_vs_g1", "joint_is", "g1", cand.pair_d_abs_j1, cand.pair_d_sq_j1, cand.pair_win_ae_j1),
        ("g2_vs_joint_is", "g2", "joint_is", cand.pair_d_abs_2j, cand.pair_d_sq_2j, cand.pair_win_ae_2j),
    ]
    paired_rows: list[dict[str, Any]] = []
    for comp_name, a, b, d_abs_arr, d_sq_arr, win_arr in comparisons:
        d_ae = float(d_abs_arr[c_idx].sum() / tot_b)
        d_se = float(d_sq_arr[c_idx].sum() / tot_b)
        d_rmse = float(point_metrics[a]["rmse"] - point_metrics[b]["rmse"])  # type: ignore[operator]
        far_a, far_b = point_metrics[a]["far"], point_metrics[b]["far"]
        frr_a, frr_b = point_metrics[a]["frr"], point_metrics[b]["frr"]
        d_far = float(far_a - far_b) if (far_a is not None and far_b is not None) else None
        d_frr = float(frr_a - frr_b) if (frr_a is not None and frr_b is not None) else None

        cand_mean_dae = d_abs_arr[c_idx] / cand.n_batches[c_idx]
        cand_mean_dse = d_sq_arr[c_idx] / cand.n_batches[c_idx]
        cand_win_ae = float(np.mean(cand_mean_dae < 0.0))
        batch_win_ae = float(win_arr[c_idx].sum() / tot_b)
        p_val_mae = paired_cluster_ttest_pvalue(cand_mean_dae)
        p_val_mse = paired_cluster_ttest_pvalue(cand_mean_dse)

        if has_boot:
            b_dae = safe_div(w @ d_abs_arr[c_idx], b_batches)
            b_dse = safe_div(w @ d_sq_arr[c_idx], b_batches)
            b_drmse = boot_rmse[a] - boot_rmse[b]
            b_dfar = boot_far[a] - boot_far[b]
            b_dfrr = boot_frr[a] - boot_frr[b]
        else:
            b_dae = b_dse = b_drmse = b_dfar = b_dfrr = np.empty(0)

        dae_lo, dae_hi = ci_bounds(b_dae)
        dse_lo, dse_hi = ci_bounds(b_dse)
        drmse_lo, drmse_hi = ci_bounds(b_drmse)
        dfar_lo, dfar_hi = ci_bounds(b_dfar) if d_far is not None else (None, None)
        dfrr_lo, dfrr_hi = ci_bounds(b_dfrr) if d_frr is not None else (None, None)

        if comp_name == "g2_vs_g1":
            extra_mcnemar = {
                "harm_both_fa": int(cand.mcnemar_harm_both_fa[c_idx].sum()),
                "harm_b_only_fa": int(cand.mcnemar_harm_g1_only_fa[c_idx].sum()),
                "harm_a_only_fa": int(cand.mcnemar_harm_g2_only_fa[c_idx].sum()),
                "harm_both_rej": int(cand.mcnemar_harm_both_rej[c_idx].sum()),
                "ben_both_fr": int(cand.mcnemar_ben_both_fr[c_idx].sum()),
                "ben_b_only_fr": int(cand.mcnemar_ben_g1_only_fr[c_idx].sum()),
                "ben_a_only_fr": int(cand.mcnemar_ben_g2_only_fr[c_idx].sum()),
                "ben_both_acc": int(cand.mcnemar_ben_both_acc[c_idx].sum()),
            }
        else:
            extra_mcnemar = {
                "harm_both_fa": None,
                "harm_b_only_fa": None,
                "harm_a_only_fa": None,
                "harm_both_rej": None,
                "ben_both_fr": None,
                "ben_b_only_fr": None,
                "ben_a_only_fr": None,
                "ben_both_acc": None,
            }

        paired_rows.append({
            "stratum": stratum_name,
            "value": stratum_value,
            "comparison": comp_name,
            "n_candidates": int(c_idx.size),
            "n_batches": int(tot_b),
            "harmful_candidates": harm_cands,
            "beneficial_candidates": ben_cands,
            "far_low_support": far_low_support,
            "frr_low_support": frr_low_support,
            "d_mae": d_ae,
            "d_mae_ci_lo": dae_lo,
            "d_mae_ci_hi": dae_hi,
            "d_mse": d_se,
            "d_mse_ci_lo": dse_lo,
            "d_mse_ci_hi": dse_hi,
            "d_rmse": d_rmse,
            "d_rmse_ci_lo": drmse_lo,
            "d_rmse_ci_hi": drmse_hi,
            "p_value_mae": p_val_mae,
            "p_value_mse": p_val_mse,
            "d_far": d_far,
            "d_far_ci_lo": dfar_lo,
            "d_far_ci_hi": dfar_hi,
            "d_frr": d_frr,
            "d_frr_ci_lo": dfrr_lo,
            "d_frr_ci_hi": dfrr_hi,
            "batch_win_rate_ae": batch_win_ae,
            "candidate_win_rate_ae": cand_win_ae,
            **extra_mcnemar,
            **mk_util,
        })

    return method_rows, paired_rows


def build_strata_specs(cand: CandidateTable, trials: TrialTable) -> list[tuple[str, str, np.ndarray, np.ndarray]]:
    """Build ordered (stratum_name, stratum_value, cand_mask, row_mask) specifications."""
    specs: list[tuple[str, str, np.ndarray, np.ndarray]] = [
        ("overall", "all", np.ones(cand.n_candidates, dtype=bool), np.ones(trials.n_rows, dtype=bool))
    ]

    marginal_cols = [
        ("agents", sorted({int(x) for x in cand.agents})),
        ("topology", sorted({str(x) for x in cand.topology})),
        ("coupling", sorted({float(x) for x in cand.coupling})),
        ("triple", sorted({float(x) for x in cand.triple})),
        ("kl_target", sorted({float(x) for x in cand.kl_target})),
        ("direction", sorted({str(x) for x in cand.direction})),
    ]
    for col, vals in marginal_cols:
        c_arr = getattr(cand, col)
        r_arr = getattr(trials, col)
        for v in vals:
            specs.append((col, str(v), c_arr == v, r_arr == v))

    regime_defs = [
        (
            "additive (c=0,t=0)",
            (cand.coupling == 0.0) & (cand.triple == 0.0),
            (trials.coupling == 0.0) & (trials.triple == 0.0),
        ),
        (
            "pairwise (c>0,t=0)",
            (cand.coupling > 0.0) & (cand.triple == 0.0),
            (trials.coupling > 0.0) & (trials.triple == 0.0),
        ),
        (
            "threeway_n2 (t>0,N=2)",
            (cand.triple > 0.0) & (cand.agents == 2),
            (trials.triple > 0.0) & (trials.agents == 2),
        ),
        (
            "threeway_n>=4 (t>0,N>=4)",
            (cand.triple > 0.0) & (cand.agents >= 4),
            (trials.triple > 0.0) & (trials.agents >= 4),
        ),
    ]
    for label, cm, rm in regime_defs:
        if cm.any():
            specs.append(("regime", label, cm, rm))

    for n in sorted({int(x) for x in cand.agents}):
        for c in sorted({float(x) for x in cand.coupling}):
            cm = (cand.agents == n) & (cand.coupling == c)
            if cm.any():
                specs.append(("agents_x_coupling", f"N={n},c={c}", cm, (trials.agents == n) & (trials.coupling == c)))

    for n in sorted({int(x) for x in cand.agents}):
        for kl in sorted({float(x) for x in cand.kl_target}):
            cm = (cand.agents == n) & (cand.kl_target == kl)
            if cm.any():
                specs.append(("agents_x_kl", f"N={n},kl={kl}", cm, (trials.agents == n) & (trials.kl_target == kl)))

    for label, cm, rm in regime_defs:
        if not cm.any():
            continue
        for kl in sorted({float(x) for x in cand.kl_target}):
            sub_cm = cm & (cand.kl_target == kl)
            sub_rm = rm & (trials.kl_target == kl)
            if sub_cm.any():
                specs.append(("regime_x_kl", f"{label},kl={kl}", sub_cm, sub_rm))

    for topo in sorted({str(x) for x in cand.topology}):
        for c in sorted({float(x) for x in cand.coupling}):
            cm = (cand.topology == topo) & (cand.coupling == c)
            if cm.any():
                specs.append(("topology_x_coupling", f"{topo},c={c}", cm, (trials.topology == topo) & (trials.coupling == c)))

    for d in sorted({str(x) for x in cand.direction}):
        for c in sorted({float(x) for x in cand.coupling}):
            cm = (cand.direction == d) & (cand.coupling == c)
            if cm.any():
                specs.append(("direction_x_coupling", f"{d},c={c}", cm, (trials.direction == d) & (trials.coupling == c)))

    return specs


def evaluate_cells(
    cand: CandidateTable,
    trials: TrialTable,
    boot_weights: np.ndarray,
    fdr_alpha: float = 0.05,
) -> list[dict[str, Any]]:
    """Compute exploratory per-cell statistics plus Benjamini-Hochberg FDR q-values."""
    cell_tuples = trials.cell_tuples()
    cell_row_map: dict[tuple[Any, ...], np.ndarray] = {}
    grouped: dict[tuple[Any, ...], list[int]] = {}
    for idx, ct in enumerate(cell_tuples):
        grouped.setdefault(ct, []).append(idx)
    for ct, idxs in grouped.items():
        mask = np.zeros(trials.n_rows, dtype=bool)
        mask[idxs] = True
        cell_row_map[ct] = mask

    out: list[dict[str, Any]] = []
    for cid, key in enumerate(cand.cell_keys):
        cm = cand.cell_ids == cid
        rm = cell_row_map[key]
        m_rows, p_rows = analyze_stratum("cell", str(key), cand, cm, boot_weights, trials=trials, row_mask=rm)
        by_m = {r["method"]: r for r in m_rows}
        by_p = {r["comparison"]: r for r in p_rows}
        p21 = by_p["g2_vs_g1"]
        g1, g2, jis, og1, og2 = (by_m[m] for m in METHODS)
        out.append({
            "agents": key[0],
            "topology": key[1],
            "coupling": key[2],
            "triple": key[3],
            "kl_target": key[4],
            "direction": key[5],
            "n_candidates": g1["n_candidates"],
            "n_batches": g1["n_batches"],
            "harmful_candidates": g1["harmful_candidates"],
            "beneficial_candidates": g1["beneficial_candidates"],
            "harmful_batches": g1["harmful_batches"],
            "beneficial_batches": g1["beneficial_batches"],
            "g1_rmse": g1["rmse"],
            "g2_rmse": g2["rmse"],
            "joint_is_rmse": jis["rmse"],
            "oracle_g1_rmse": og1["rmse"],
            "oracle_g2_rmse": og2["rmse"],
            "g1_mae": g1["mae"],
            "g2_mae": g2["mae"],
            "g1_far": g1["far"],
            "g2_far": g2["far"],
            "g1_frr": g1["frr"],
            "g2_frr": g2["frr"],
            "d_rmse_g2_g1": p21["d_rmse"],
            "d_rmse_ci_lo": p21["d_rmse_ci_lo"],
            "d_rmse_ci_hi": p21["d_rmse_ci_hi"],
            "d_mae_g2_g1": p21["d_mae"],
            "d_mae_ci_lo": p21["d_mae_ci_lo"],
            "d_mae_ci_hi": p21["d_mae_ci_hi"],
            "d_mse_g2_g1": p21["d_mse"],
            "d_mse_ci_lo": p21["d_mse_ci_lo"],
            "d_mse_ci_hi": p21["d_mse_ci_hi"],
            "p_value_mae": p21["p_value_mae"],
            "p_value_mse": p21["p_value_mse"],
            "pair_snr": p21["pair_snr"],
            "within_cell_skill_g1": p21["within_cell_skill_g1"],
            "within_cell_skill_g2": p21["within_cell_skill_g2"],
            "within_cell_partial_r_pair": p21["within_cell_partial_r_pair"],
            "g2_worse_rmse": g2["rmse"] > g1["rmse"],
            "g2_worse_mae": g2["mae"] > g1["mae"],
            "g2_worse_far": (
                g2["far"] > g1["far"]
                if (g2["far"] is not None and g1["far"] is not None)
                else None
            ),
        })

    q_mae = benjamini_hochberg([r["p_value_mae"] for r in out])
    q_mse = benjamini_hochberg([r["p_value_mse"] for r in out])
    for row, qm, qs in zip(out, q_mae, q_mse):
        row["q_value_mae"] = qm
        row["q_value_mse"] = qs
        row["fdr_sig_better_mae"] = (qm is not None) and (qm < fdr_alpha) and (row["d_mae_g2_g1"] < 0.0)
        row["fdr_sig_worse_mae"] = (qm is not None) and (qm < fdr_alpha) and (row["d_mae_g2_g1"] > 0.0)
        row["fdr_sig_better_mse"] = (qs is not None) and (qs < fdr_alpha) and (row["d_mse_g2_g1"] < 0.0)
        row["fdr_sig_worse_mse"] = (qs is not None) and (qs < fdr_alpha) and (row["d_mse_g2_g1"] > 0.0)

    return out
