"""Reproducible statistical analysis for IA-MAPPO Phase 0 experiments."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

KEYS = ("agents", "topology", "coupling", "triple", "kl_target", "direction")
METHODS = ("g1", "g2", "joint_is", "oracle_g1", "oracle_g2")
ESTIMATORS = ("g1", "g2", "joint_is")

ORACLE_FOR = {
    "g1": "oracle_g1",
    "g2": "oracle_g2",
    "joint_is": "true_gain",
    "oracle_g1": "oracle_g1",
    "oracle_g2": "oracle_g2",
}


@dataclass(frozen=True)
class TrialTable:
    """Typed columnar view of Phase 0 trials.csv."""

    agents: np.ndarray
    topology: np.ndarray
    coupling: np.ndarray
    triple: np.ndarray
    kl_target: np.ndarray
    direction: np.ndarray
    trial: np.ndarray
    replicate: np.ndarray
    team_kl: np.ndarray
    true_gain: np.ndarray
    oracle_g1: np.ndarray
    oracle_pair: np.ndarray
    oracle_g2: np.ndarray
    oracle_remainder: np.ndarray
    g1: np.ndarray
    g1_se: np.ndarray
    pair: np.ndarray
    pair_se: np.ndarray
    g2: np.ndarray
    g2_se: np.ndarray
    joint_is: np.ndarray
    joint_is_se: np.ndarray

    @property
    def n_rows(self) -> int:
        return int(self.trial.shape[0])

    def cell_tuples(self) -> list[tuple[Any, ...]]:
        return list(
            zip(
                self.agents.tolist(),
                self.topology.tolist(),
                self.coupling.tolist(),
                self.triple.tolist(),
                self.kl_target.tolist(),
                self.direction.tolist(),
            )
        )


@dataclass(frozen=True)
class CandidateTable:
    """Candidate-cluster sufficient statistics preserving within-candidate MC batches."""

    n_candidates: int
    trial_ids: np.ndarray
    cell_ids: np.ndarray
    cell_keys: list[tuple[Any, ...]]
    agents: np.ndarray
    topology: np.ndarray
    coupling: np.ndarray
    triple: np.ndarray
    kl_target: np.ndarray
    direction: np.ndarray
    n_batches: np.ndarray
    n_harmful: np.ndarray
    n_beneficial: np.ndarray
    n_decisive: np.ndarray
    sum_sq_err: dict[str, np.ndarray]
    sum_abs_err: dict[str, np.ndarray]
    sum_err: dict[str, np.ndarray]
    sum_oracle_sq_err: dict[str, np.ndarray]
    sum_sample_sq_err: dict[str, np.ndarray]
    sum_sampling_se: dict[str, np.ndarray]
    sum_fa: dict[str, np.ndarray]
    sum_fr: dict[str, np.ndarray]
    sum_sign_err: dict[str, np.ndarray]
    sum_accept: dict[str, np.ndarray]
    pair_d_sq_21: np.ndarray
    pair_d_abs_21: np.ndarray
    pair_win_ae_21: np.ndarray
    pair_d_sq_j1: np.ndarray
    pair_d_abs_j1: np.ndarray
    pair_win_ae_j1: np.ndarray
    pair_d_sq_2j: np.ndarray
    pair_d_abs_2j: np.ndarray
    pair_win_ae_2j: np.ndarray
    mcnemar_harm_both_fa: np.ndarray
    mcnemar_harm_g1_only_fa: np.ndarray
    mcnemar_harm_g2_only_fa: np.ndarray
    mcnemar_harm_both_rej: np.ndarray
    mcnemar_ben_both_fr: np.ndarray
    mcnemar_ben_g1_only_fr: np.ndarray
    mcnemar_ben_g2_only_fr: np.ndarray
    mcnemar_ben_both_acc: np.ndarray


def load_trials(path: Path) -> TrialTable:
    """Load trials.csv into typed NumPy arrays."""
    with Path(path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"no rows in {path}")
    return TrialTable(
        agents=np.array([int(r["agents"]) for r in rows], dtype=np.int64),
        topology=np.array([r["topology"] for r in rows], dtype=object),
        coupling=np.array([float(r["coupling"]) for r in rows], dtype=np.float64),
        triple=np.array([float(r["triple"]) for r in rows], dtype=np.float64),
        kl_target=np.array([float(r["kl_target"]) for r in rows], dtype=np.float64),
        direction=np.array([r["direction"] for r in rows], dtype=object),
        trial=np.array([int(r["trial"]) for r in rows], dtype=np.int64),
        replicate=np.array([int(r["replicate"]) for r in rows], dtype=np.int64),
        team_kl=np.array([float(r["team_kl"]) for r in rows], dtype=np.float64),
        true_gain=np.array([float(r["true_gain"]) for r in rows], dtype=np.float64),
        oracle_g1=np.array([float(r["oracle_g1"]) for r in rows], dtype=np.float64),
        oracle_pair=np.array([float(r["oracle_pair"]) for r in rows], dtype=np.float64),
        oracle_g2=np.array([float(r["oracle_g2"]) for r in rows], dtype=np.float64),
        oracle_remainder=np.array([float(r["oracle_remainder"]) for r in rows], dtype=np.float64),
        g1=np.array([float(r["g1"]) for r in rows], dtype=np.float64),
        g1_se=np.array([float(r["g1_se"]) for r in rows], dtype=np.float64),
        pair=np.array([float(r["pair"]) for r in rows], dtype=np.float64),
        pair_se=np.array([float(r["pair_se"]) for r in rows], dtype=np.float64),
        g2=np.array([float(r["g2"]) for r in rows], dtype=np.float64),
        g2_se=np.array([float(r["g2_se"]) for r in rows], dtype=np.float64),
        joint_is=np.array([float(r["joint_is"]) for r in rows], dtype=np.float64),
        joint_is_se=np.array([float(r["joint_is_se"]) for r in rows], dtype=np.float64),
    )


def load_summary(path: Path) -> list[dict[str, Any]]:
    """Load summary.csv preserving blank rates as None."""
    with Path(path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    parsed: list[dict[str, Any]] = []
    for r in rows:
        parsed.append({
            "agents": int(r["agents"]),
            "topology": r["topology"],
            "coupling": float(r["coupling"]),
            "triple": float(r["triple"]),
            "kl_target": float(r["kl_target"]),
            "direction": r["direction"],
            "method": r["method"],
            "n_candidates": int(r["n_candidates"]),
            "n_batches": int(r["n_batches"]),
            "harmful_batches": int(r["harmful_batches"]),
            "beneficial_batches": int(r["beneficial_batches"]),
            "rmse": float(r["rmse"]),
            "bias": float(r["bias"]),
            "mae": float(r["mae"]),
            "sign_error": None if r["sign_error"] == "" else float(r["sign_error"]),
            "false_accept_rate": None if r["false_accept_rate"] == "" else float(r["false_accept_rate"]),
            "false_reject_rate": None if r["false_reject_rate"] == "" else float(r["false_reject_rate"]),
            "mean_sampling_se": None if r["mean_sampling_se"] == "" else float(r["mean_sampling_se"]),
            "accept_rate": float(r["accept_rate"]),
        })
    return parsed


def verify_summary_consistency(trials: TrialTable, summary_rows: list[dict[str, Any]], tol: float = 1e-10) -> dict[str, Any]:
    """Cross-check summary.csv against recomputed per-cell metrics from trials.csv."""
    cells = trials.cell_tuples()
    cell_indices: dict[tuple[Any, ...], list[int]] = {}
    for idx, cell in enumerate(cells):
        cell_indices.setdefault(cell, []).append(idx)

    expected_rows = len(cell_indices) * len(METHODS)
    if len(summary_rows) != expected_rows:
        raise AssertionError(f"summary row count mismatch: {len(summary_rows)} != {expected_rows}")

    max_diff = 0.0
    checked = 0
    for row in summary_rows:
        key = tuple(row[k] for k in KEYS)
        idx = np.asarray(cell_indices[key], dtype=np.int64)
        method = row["method"]
        true = trials.true_gain[idx]
        pred = getattr(trials, method)[idx]
        err = pred - true
        harm = true < -tol
        ben = true > tol
        dec = harm | ben
        acc = pred >= -tol

        recomputed = {
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "bias": float(np.mean(err)),
            "mae": float(np.mean(np.abs(err))),
            "sign_error": float(np.mean((acc != ben)[dec])) if dec.any() else None,
            "false_accept_rate": float(np.mean(acc[harm])) if harm.any() else None,
            "false_reject_rate": float(np.mean(~acc[ben])) if ben.any() else None,
            "mean_sampling_se": float(np.mean(getattr(trials, method + "_se")[idx])) if method in ESTIMATORS else None,
            "accept_rate": float(np.mean(acc)),
        }
        if row["n_candidates"] != int(np.unique(trials.trial[idx]).size):
            raise AssertionError(f"n_candidates mismatch for {key}")
        if row["n_batches"] != int(idx.size):
            raise AssertionError(f"n_batches mismatch for {key}")
        if row["harmful_batches"] != int(harm.sum()):
            raise AssertionError(f"harmful_batches mismatch for {key}")
        if row["beneficial_batches"] != int(ben.sum()):
            raise AssertionError(f"beneficial_batches mismatch for {key}")

        for metric, val in recomputed.items():
            ref = row[metric]
            if val is None or ref is None:
                if val is not ref:
                    raise AssertionError(f"None mismatch for {key} {method} {metric}: {val} vs {ref}")
            else:
                diff = abs(val - ref)
                max_diff = max(max_diff, diff)
                if diff > 1e-12:
                    raise AssertionError(f"Value mismatch for {key} {method} {metric}: {val} vs {ref}")
        checked += 1

    return {"checked_summary_rows": checked, "max_abs_diff": max_diff}


def compute_analytical_checks(trials: TrialTable, tol: float = 1e-10) -> dict[str, Any]:
    """Verify exact mathematical properties on trials.csv."""
    additive = (trials.coupling == 0.0) & (trials.triple == 0.0)
    pairwise = trials.triple == 0.0
    threeway_ge4 = (trials.triple > 0.0) & (trials.agents >= 4)
    threeway_n2 = (trials.triple > 0.0) & (trials.agents == 2)

    checks: dict[str, Any] = {
        "n_batches": trials.n_rows,
        "n_candidates": int(np.unique(trials.trial).size),
        "max_abs_kl_error": float(np.max(np.abs(trials.team_kl - trials.kl_target))),
        "additive_max_abs_oracle_pair": float(np.max(np.abs(trials.oracle_pair[additive]))) if additive.any() else None,
        "additive_max_abs_oracle_remainder": float(np.max(np.abs(trials.oracle_remainder[additive]))) if additive.any() else None,
        "pairwise_max_abs_oracle_remainder": float(np.max(np.abs(trials.oracle_remainder[pairwise]))) if pairwise.any() else None,
        "threeway_n2_max_abs_oracle_remainder": float(np.max(np.abs(trials.oracle_remainder[threeway_n2]))) if threeway_n2.any() else None,
        "threeway_ge4_max_abs_oracle_remainder": float(np.max(np.abs(trials.oracle_remainder[threeway_ge4]))) if threeway_ge4.any() else None,
        "threeway_ge4_nonzero_remainder_frac": float(np.mean(np.abs(trials.oracle_remainder[threeway_ge4]) > tol)) if threeway_ge4.any() else None,
        "oracle_expansion_max_abs_diff": float(np.max(np.abs((trials.oracle_g2 + trials.oracle_remainder) - trials.true_gain))),
        "g2_identity_max_abs_diff": float(np.max(np.abs((trials.g1 + trials.pair) - trials.g2))),
    }

    decomp_check = {}
    for m in ESTIMATORS:
        pred = getattr(trials, m)
        oracle = getattr(trials, ORACLE_FOR[m])
        e_tot = pred - trials.true_gain
        e_ora = oracle - trials.true_gain
        e_smp = pred - oracle
        lhs = float(np.mean(e_tot ** 2))
        rhs = float(np.mean(e_ora ** 2) + np.mean(e_smp ** 2) + 2.0 * np.mean(e_ora * e_smp))
        decomp_check[m] = {
            "mse_total": lhs,
            "mse_oracle": float(np.mean(e_ora ** 2)),
            "mse_sample": float(np.mean(e_smp ** 2)),
            "two_cov_oracle_sample": float(2.0 * np.mean(e_ora * e_smp)),
            "identity_abs_diff": abs(lhs - rhs),
        }
    checks["mse_decomposition"] = decomp_check
    return checks


def build_candidate_table(trials: TrialTable, tol: float = 1e-10) -> CandidateTable:
    """Aggregate batch rows into candidate-level cluster totals."""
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

    all_cells = trials.cell_tuples()
    for row_idx, c in enumerate(inv):
        if all_cells[row_idx] != cell_tuples_first[c]:
            raise ValueError(f"Candidate {unique_trials[c]} spans multiple design cells")

    def sum_by_cand(values: np.ndarray) -> np.ndarray:
        return np.bincount(inv, weights=values.astype(np.float64), minlength=n_cand)

    true = trials.true_gain
    harm = (true < -tol).astype(np.float64)
    ben = (true > tol).astype(np.float64)
    dec = ((true < -tol) | (true > tol)).astype(np.float64)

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


def make_bootstrap_weights(
    cell_ids: np.ndarray,
    n_boot: int,
    seed: int = 0,
    stratify_by_cell: bool = True,
) -> np.ndarray:
    """Draw candidate-cluster bootstrap multiplicities of shape (n_boot, n_candidates)."""
    n_cand = int(cell_ids.shape[0])
    rng = np.random.default_rng(seed)
    weights = np.zeros((n_boot, n_cand), dtype=np.float64)
    if n_boot <= 0:
        return weights

    groups = (
        [np.flatnonzero(cell_ids == c) for c in np.unique(cell_ids)]
        if stratify_by_cell
        else [np.arange(n_cand, dtype=np.int64)]
    )
    for idx in groups:
        k = int(idx.size)
        probs = np.full(k, 1.0 / k, dtype=np.float64)
        weights[:, idx] = rng.multinomial(k, probs, size=n_boot).astype(np.float64)
    return weights


def _ci_bounds(samples: np.ndarray) -> tuple[float | None, float | None]:
    valid = samples[np.isfinite(samples)]
    if valid.size == 0:
        return None, None
    lo, hi = np.percentile(valid, [2.5, 97.5])
    return float(lo), float(hi)


def _safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.full_like(num, np.nan, dtype=np.float64)
    mask = den > 0
    out[mask] = num[mask] / den[mask]
    return out


def compute_matched_kl_utility(trials: TrialTable, row_mask: np.ndarray) -> dict[str, float | None]:
    """Compute within-cell (matched-KL) incremental predictive utility of pair beyond g1."""
    idx = np.flatnonzero(row_mask)
    if idx.size < 3:
        return {
            "within_cell_r2_g1": None,
            "within_cell_r2_g2": None,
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

    # Frisch-Waugh-Lovell residualization within fixed-KL cells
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
        "within_cell_r2_g1": float(1.0 - tot_sse_1 / tot_var_y) if tot_var_y > 1e-18 else None,
        "within_cell_r2_g2": float(1.0 - tot_sse_2 / tot_var_y) if tot_var_y > 1e-18 else None,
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
            brmse = np.sqrt(_safe_div(w @ cand.sum_sq_err[m][c_idx], b_batches))
            bmae = _safe_div(w @ cand.sum_abs_err[m][c_idx], b_batches)
            bbias = _safe_div(w @ cand.sum_err[m][c_idx], b_batches)
            bfar = _safe_div(w @ cand.sum_fa[m][c_idx], b_harm)
            bfrr = _safe_div(w @ cand.sum_fr[m][c_idx], b_ben)
            bsign = _safe_div(w @ cand.sum_sign_err[m][c_idx], b_dec)
        else:
            brmse = bmae = bbias = bfar = bfrr = bsign = np.empty(0)

        boot_rmse[m] = brmse
        boot_far[m] = bfar
        boot_frr[m] = bfrr

        rmse_lo, rmse_hi = _ci_bounds(brmse)
        mae_lo, mae_hi = _ci_bounds(bmae)
        bias_lo, bias_hi = _ci_bounds(bbias)
        far_lo, far_hi = _ci_bounds(bfar) if far is not None else (None, None)
        frr_lo, frr_hi = _ci_bounds(bfrr) if frr is not None else (None, None)
        sign_lo, sign_hi = _ci_bounds(bsign) if sign_err is not None else (None, None)

        point_metrics[m] = {"rmse": rmse, "mse": mse, "mae": mae, "far": far, "frr": frr}
        method_rows.append({
            "stratum": stratum_name,
            "value": stratum_value,
            "method": m,
            "n_candidates": int(c_idx.size),
            "n_batches": int(tot_b),
            "harmful_batches": int(tot_harm),
            "beneficial_batches": int(tot_ben),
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
            "within_cell_r2_g1": None,
            "within_cell_r2_g2": None,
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
        cand_win_ae = float(np.mean(cand_mean_dae < 0.0))
        batch_win_ae = float(win_arr[c_idx].sum() / tot_b)

        if has_boot:
            b_dae = _safe_div(w @ d_abs_arr[c_idx], b_batches)
            b_dse = _safe_div(w @ d_sq_arr[c_idx], b_batches)
            b_drmse = boot_rmse[a] - boot_rmse[b]
            b_dfar = boot_far[a] - boot_far[b]
            b_dfrr = boot_frr[a] - boot_frr[b]
        else:
            b_dae = b_dse = b_drmse = b_dfar = b_dfrr = np.empty(0)

        dae_lo, dae_hi = _ci_bounds(b_dae)
        dse_lo, dse_hi = _ci_bounds(b_dse)
        drmse_lo, drmse_hi = _ci_bounds(b_drmse)
        dfar_lo, dfar_hi = _ci_bounds(b_dfar) if d_far is not None else (None, None)
        dfrr_lo, dfrr_hi = _ci_bounds(b_dfrr) if d_frr is not None else (None, None)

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
            "d_mae": d_ae,
            "d_mae_ci_lo": dae_lo,
            "d_mae_ci_hi": dae_hi,
            "d_mse": d_se,
            "d_mse_ci_lo": dse_lo,
            "d_mse_ci_hi": dse_hi,
            "d_rmse": d_rmse,
            "d_rmse_ci_lo": drmse_lo,
            "d_rmse_ci_hi": drmse_hi,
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


def _build_strata_specs(cand: CandidateTable, trials: TrialTable) -> list[tuple[str, str, np.ndarray, np.ndarray]]:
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
) -> list[dict[str, Any]]:
    """Compute per-cell statistics and g2 vs g1 paired bootstrap tests across all design cells."""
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
            "pair_snr": p21["pair_snr"],
            "within_cell_r2_g1": p21["within_cell_r2_g1"],
            "within_cell_r2_g2": p21["within_cell_r2_g2"],
            "within_cell_partial_r_pair": p21["within_cell_partial_r_pair"],
            "g2_worse_rmse": g2["rmse"] > g1["rmse"],
            "g2_worse_mae": g2["mae"] > g1["mae"],
            "g2_worse_far": (
                g2["far"] > g1["far"]
                if (g2["far"] is not None and g1["far"] is not None)
                else None
            ),
        })
    return out


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# Publication-quality figures (PDF + PNG)
# ---------------------------------------------------------------------------

_PALETTE = {
    "g1": "#0072B2",
    "g2": "#D55E00",
    "joint_is": "#009E73",
    "oracle_g1": "#56B4E9",
    "oracle_g2": "#E69F00",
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
) -> list[dict[str, str]]:
    """Generate publication-quality PDF and PNG figures."""
    _configure_mpl()
    s_idx = _index_rows(stratified_rows, ("stratum", "value", "method"))
    p_idx = _index_rows(paired_rows, ("stratum", "value", "comparison"))
    manifest: list[dict[str, str]] = []

    ns = sorted({int(r["value"]) for r in stratified_rows if r["stratum"] == "agents"})
    coups = sorted({float(r["value"]) for r in stratified_rows if r["stratum"] == "coupling"})
    kls = [str(k) for k in sorted({float(r["value"]) for r in stratified_rows if r["stratum"] == "kl_target"})]
    topos = sorted({str(r["value"]) for r in stratified_rows if r["stratum"] == "topology"})
    dirs = sorted({str(r["value"]) for r in stratified_rows if r["stratum"] == "direction"})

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

    # ---- Figure 2: Team Size x Coupling Crossover & Cell-Level Wins/Losses ----
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4), gridspec_kw={"width_ratios": [1.1, 1.0]})
    xn = np.arange(len(ns))
    ax = axes[0]
    palette_c = ["#0072B2", "#E69F00", "#D55E00", "#CC79A7"]
    markers_c = ["o", "s", "^", "D"]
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
    ax.text(0.98, 0.97, "Above 0: G2 worse than G1", transform=ax.transAxes, ha="right", va="top", fontsize=8, color="#8B0000")
    ax.text(0.98, 0.03, "Below 0: G2 better than G1", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="#006400")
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
    ax.set_title("B. Cells Where G2 RMSE > G1 RMSE (Count & Mean d_MAE)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("% of cells where G2 worse")

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig2_team_size_coupling_crossover")
    manifest.append({
        "figure": "fig2_team_size_coupling_crossover",
        "title": "Team-Size and Coupling Crossover: Paired RMSE Differences and Cell Losses",
    })

    # ---- Figure 3: Decision Error Rates (FAR & FRR) ----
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
    ax.set_xticklabels([f"N = {n}" for n in ns])
    ax.set_ylabel("False Acceptance Rate (%)")
    ax.set_title("A. False Acceptance Rate (Harmful Candidates Accepted)")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper left")

    ax = axes[1]
    dir_specs = []
    for d_val in dirs:
        if s_idx[("direction", d_val, "g1")]["far"] is not None:
            n_h = s_idx[("direction", d_val, "g1")]["harmful_batches"]
            dir_specs.append((d_val, "far", f"{d_val.title()}\nFAR (n={n_h})"))
        if s_idx[("direction", d_val, "g1")]["frr"] is not None and d_val == "random":
            n_b = s_idx[("direction", d_val, "g1")]["beneficial_batches"]
            dir_specs.append((d_val, "frr", f"{d_val.title()}\nFRR (n={n_b})"))
    if dir_specs:
        xg = np.arange(len(dir_specs))
        w_d = 0.25
        for offset, m, lbl in [(-w_d, "g1", "G1"), (0.0, "g2", "G2"), (w_d, "oracle_g2", "Oracle G2")]:
            rows_d = [s_idx[("direction", dv, m)] for dv, _, _ in dir_specs]
            vals = [100.0 * r[met] for r, (_, met, _) in zip(rows_d, dir_specs)]
            lo_err = [max(0.0, 100.0 * (r[met] - (r[met] if r[met + "_ci_lo"] is None else r[met + "_ci_lo"]))) for r, (_, met, _) in zip(rows_d, dir_specs)]
            hi_err = [max(0.0, 100.0 * ((r[met] if r[met + "_ci_hi"] is None else r[met + "_ci_hi"]) - r[met])) for r, (_, met, _) in zip(rows_d, dir_specs)]
            ax.bar(xg + offset, vals, width=w_d * 0.9, color=_PALETTE[m], label=lbl)
            ax.errorbar(xg + offset, vals, yerr=[lo_err, hi_err], fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.5)
            for xi, v, h in zip(xg + offset, vals, hi_err):
                ax.text(xi, v + h + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.0)
        ax.set_xticks(xg)
        ax.set_xticklabels([lbl for _, _, lbl in dir_specs])
        ax.set_ylim(0, max(118, max(vals) * 1.15))
    ax.set_ylabel("Error Rate (%)")
    ax.set_title("B. Decision Error Rates by Candidate Direction")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper right")

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig3_decision_error_rates")
    manifest.append({
        "figure": "fig3_decision_error_rates",
        "title": "False Acceptance and False Rejection Rates Across Team Size and Direction",
    })

    # ---- Figure 4: Matched-KL Incremental Utility & Signal-to-Noise Attenuation ----
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))
    ax = axes[0]
    for idx_c, c_val in enumerate(coups):
        pts = []
        for n in ns:
            key = ("agents_x_coupling", f"N={n},c={c_val}", "g2_vs_g1")
            if key in p_idx and p_idx[key]["pair_snr"] is not None and p_idx[key]["within_cell_partial_r_pair"] is not None:
                pts.append((n, p_idx[key]["pair_snr"], p_idx[key]["within_cell_partial_r_pair"]))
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
    ax.set_xlim(-0.08, max([pt[1] for c_val in coups for pt in [(c_val, p_idx[("agents_x_coupling", f"N={n},c={c_val}", "g2_vs_g1")]["pair_snr"]) for n in ns if ("agents_x_coupling", f"N={n},c={c_val}", "g2_vs_g1") in p_idx] if pt[1] is not None] + [1.0]) * 1.35)
    ax.set_xticks([0, 0.5, 1, 2, 5, 10, 20])
    ax.set_xticklabels(["0", "0.5", "1", "2", "5", "10", "20"])
    ax.set_xlabel("Pairwise SNR: RMS(oracle_pair) / RMS(pair - oracle_pair)")
    ax.set_ylabel("Matched-KL Partial Corr. r(true_gain, pair | G1, cell)")
    ax.set_title("A. Matched-KL Incremental Signal vs. Pairwise SNR")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="lower right")

    ax = axes[1]
    max_kl = max(float(k) for k in kls)
    max_c = max(coups)
    min_n, max_n = min(ns), max(ns)
    high_mask = (trials.agents == min_n) & (trials.coupling == max_c) & (trials.kl_target == max_kl)
    mid_c = coups[1] if len(coups) > 2 else coups[0]
    low_mask = (trials.agents == max_n) & (trials.coupling == mid_c) & (trials.kl_target == max_kl)
    if high_mask.any():
        ax.scatter(
            trials.true_gain[high_mask],
            trials.g1[high_mask] - trials.true_gain[high_mask],
            alpha=0.35, s=16, color=_PALETTE["g1"], label=f"N={min_n}, c={max_c}: G1 error",
        )
        ax.scatter(
            trials.true_gain[high_mask],
            trials.g2[high_mask] - trials.true_gain[high_mask],
            alpha=0.45, s=16, color=_PALETTE["g2"], label=f"N={min_n}, c={max_c}: G2 error",
        )
    if low_mask.any() and max_n != min_n:
        ax.scatter(
            trials.true_gain[low_mask],
            trials.g2[low_mask] - trials.true_gain[low_mask],
            alpha=0.30, s=14, marker="x", color=_PALETTE["joint_is"], label=f"N={max_n}, c={mid_c}: G2 error",
        )
    ax.axhline(0.0, color="#111111", linestyle="--", linewidth=1.0)
    ax.axvline(0.0, color="#666666", linestyle=":", linewidth=1.0)
    ax.set_xlabel(f"Exact True Gain J(new) - J(old)  [at KL = {max_kl}]")
    ax.set_ylabel("Estimation Error (Estimate - True Gain)")
    ax.set_title("B. Matched-KL Error Contrast: Strong Coupling vs. Large Team")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper right")

    fig.tight_layout()
    _save_fig(fig, fig_dir, "fig4_matched_kl_utility")
    manifest.append({
        "figure": "fig4_matched_kl_utility",
        "title": "Matched-KL Incremental Predictive Utility and Signal-to-Noise Attenuation",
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


# ---------------------------------------------------------------------------
# Markdown research report generator
# ---------------------------------------------------------------------------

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


def render_report(
    config: dict[str, Any] | None,
    checks: dict[str, Any],
    summary_check: dict[str, Any],
    stratified_rows: list[dict[str, Any]],
    paired_rows: list[dict[str, Any]],
    cell_rows: list[dict[str, Any]],
    n_boot: int,
) -> str:
    """Build a balanced, reproducible Markdown research report from analyzed Phase 0 tables."""
    s_idx = _index_rows(stratified_rows, ("stratum", "value", "method"))
    p_idx = _index_rows(paired_rows, ("stratum", "value", "comparison"))

    ov = {m: s_idx[("overall", "all", m)] for m in METHODS}
    ov_p = p_idx[("overall", "all", "g2_vs_g1")]
    ov_pj = p_idx[("overall", "all", "g2_vs_joint_is")]

    worse_rmse_cells = [r for r in cell_rows if r["g2_worse_rmse"]]
    worse_mae_cells = [r for r in cell_rows if r["g2_worse_mae"]]
    sig_worse_mae_cells = [r for r in cell_rows if r["d_mae_ci_lo"] is not None and r["d_mae_ci_lo"] > 0.0]
    sig_better_mae_cells = [r for r in cell_rows if r["d_mae_ci_hi"] is not None and r["d_mae_ci_hi"] < 0.0]

    far_summary = (
        f"Overall False Acceptance Rate (FAR) changes from **{_fmt(ov['g1']['far'] * 100, 2)}%** to **{_fmt(ov['g2']['far'] * 100, 2)}%** "
        f"(`d_FAR` = {_fmt_ci(ov_p['d_far'], ov_p['d_far_ci_lo'], ov_p['d_far_ci_hi'], digits=2, signed=True, scale=100.0)} pp)."
        if ov["g1"]["far"] is not None and ov["g2"]["far"] is not None
        else "Overall FAR is unavailable (no harmful batches)."
    )

    lines = [
        "# IA-MAPPO Phase 0 Statistical Analysis Report",
        "",
        "## 1. Executive Summary & Decision Gate",
        "",
        f"Across **{checks['n_candidates']:,} candidate policies** (**{checks['n_batches']:,} independent Monte Carlo batches**, "
        f"{config.get('repeats', 'N/A') if config else 'N/A'} replicates per candidate, "
        f"{config.get('samples', 'N/A') if config else 'N/A'} samples per batch), the second-order interaction estimator (`G2`) "
        f"changes overall return-gain RMSE from **{_fmt(ov['g1']['rmse'])}** (`G1`, 95% cluster CI [{_fmt(ov['g1']['rmse_ci_lo'])}, {_fmt(ov['g1']['rmse_ci_hi'])}]) "
        f"to **{_fmt(ov['g2']['rmse'])}** (95% CI [{_fmt(ov['g2']['rmse_ci_lo'])}, {_fmt(ov['g2']['rmse_ci_hi'])}]), "
        f"with paired error difference `d_MAE(G2 - G1)` = **{_fmt_ci(ov_p['d_mae'], ov_p['d_mae_ci_lo'], ov_p['d_mae_ci_hi'], signed=True)}** "
        f"and `d_RMSE(G2 - G1)` = **{_fmt_ci(ov_p['d_rmse'], ov_p['d_rmse_ci_lo'], ov_p['d_rmse_ci_hi'], signed=True)}**. "
        f"{far_summary}",
        "",
        "**Positive & negative findings:**",
        f"- **Exact variance-bias tradeoff across cells**: `G2` has higher RMSE than `G1` in **{len(worse_rmse_cells)} / {len(cell_rows)}** experimental cells "
        f"({100.0 * len(worse_rmse_cells) / len(cell_rows):.1f}%), with statistically significant higher MAE (`d_MAE` 95% CI > 0) in **{len(sig_worse_mae_cells)}** cells "
        f"and significantly lower MAE (`d_MAE` 95% CI < 0) in **{len(sig_better_mae_cells)}** cells.",
    ]

    if ("agents", "2", "oracle_g1") in s_idx and ("agents", "16", "oracle_g1") in s_idx:
        lines.append(
            f"- **Team-size dilution under fixed team KL**: As team size increases from $N=2$ to $N=16$, `G1` oracle approximation RMSE shrinks from "
            f"**{_fmt(s_idx[('agents', '2', 'oracle_g1')]['rmse'])}** to **{_fmt(s_idx[('agents', '16', 'oracle_g1')]['rmse'])}**, while `G2` finite-sample noise remains ~**{_fmt(s_idx[('agents', '16', 'g2')]['sample_rmse'])}**. "
            f"At $N=16$, `G2` reduces RMSE modestly (**{_fmt(s_idx[('agents', '16', 'g1')]['rmse'])}** -> **{_fmt(s_idx[('agents', '16', 'g2')]['rmse'])}**) and worsens FAR "
            f"(**{_fmt(s_idx[('agents', '16', 'g1')]['far'] * 100, 2)}%** -> **{_fmt(s_idx[('agents', '16', 'g2')]['far'] * 100, 2)}%**)."
        )

    if ("direction", "gradient", "g1") in s_idx and s_idx[("direction", "gradient", "g1")]["far"] is not None:
        g_harm = s_idx[("direction", "gradient", "g1")]["harmful_batches"]
        lines.append(
            f"- **Gradient-aligned overshoot**: Along the exact old logit gradient, {g_harm}/{s_idx[('direction', 'gradient', 'g1')]['n_batches']} batches were harmful. "
            f"First-order `G1` accepts **{_fmt(s_idx[('direction', 'gradient', 'g1')]['far'] * 100, 2)}%** of them, whereas `G2` accepts "
            f"**{_fmt(s_idx[('direction', 'gradient', 'g2')]['far'] * 100, 2)}%** (`Oracle G2` **{_fmt(s_idx[('direction', 'gradient', 'oracle_g2')]['far'] * 100, 2)}%**)."
        )

    lines.extend([
        "",
        "**Gate 2 Verdict**: **Conditional proceed to passive MAPPO instrumentation (Gate 3) only — do not adopt `G2` as an unconditional acceptance gate or penalty term yet.** Phase 0 confirms exact algebraic recovery and genuine predictive utility when pairwise SNR is high (strong coupling, small/moderate teams, or gradient overshoot), alongside real finite-sample variance inflation when pairwise SNR is low ($\\mathrm{SNR} \\lesssim 1$–$2$, e.g. additive games or large teams under fixed team KL).",
        "",
        "---",
        "",
        "## 2. Analytical Verification & Summary Cross-Check",
        "",
        f"- `summary.csv` exact cross-check: **{summary_check['checked_summary_rows']}** rows verified, max absolute difference = `{summary_check['max_abs_diff']:.3e}`.",
        f"- Team KL budget fidelity: `max |team_kl - kl_target|` = `{checks['max_abs_kl_error']:.3e}`.",
        f"- Additive games (`c=0, t=0`): `max |oracle_pair|` = `{_fmt(checks['additive_max_abs_oracle_pair'], 6)}`, `max |oracle_remainder|` = `{_fmt(checks['additive_max_abs_oracle_remainder'], 6)}`.",
        f"- Pairwise games (`t=0`): `max |oracle_remainder|` = `{_fmt(checks['pairwise_max_abs_oracle_remainder'], 6)}`.",
        f"- Three-way games (`t=1, N>=4`): `max |oracle_remainder|` = `{_fmt(checks['threeway_ge4_max_abs_oracle_remainder'], 5)}` (nonzero fraction = `{_fmt(checks['threeway_ge4_nonzero_remainder_frac'], 3)}`).",
        f"- Three-way `N=2` note: `max |oracle_remainder|` = `{_fmt(checks['threeway_n2_max_abs_oracle_remainder'], 6)}` because `make_game` generates sliding triples `(i, i+1, i+2)`, which is empty at $N=2$.",
        "",
        "---",
        "",
        "## 3. Overall Error Decomposition & Paired Comparison",
        "",
        f"All 95% confidence intervals use **{n_boot:,} cell-stratified candidate-cluster bootstrap replicates**, resampling candidate policies (`trial`) with replacement while preserving all Monte Carlo batches per candidate.",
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
        f"- **Oracle vs. finite-sample MSE**: `G1` (`mse_oracle` = `{checks['mse_decomposition']['g1']['mse_oracle']:.6f}`, `mse_sample` = `{checks['mse_decomposition']['g1']['mse_sample']:.6f}`) vs `G2` (`mse_oracle` = `{checks['mse_decomposition']['g2']['mse_oracle']:.6f}`, `mse_sample` = `{checks['mse_decomposition']['g2']['mse_sample']:.6f}`).",
        f"- **`G2` vs. `Joint IS`**: `d_RMSE` = {_fmt_ci(ov_pj['d_rmse'], ov_pj['d_rmse_ci_lo'], ov_pj['d_rmse_ci_hi'], signed=True)}, `d_MAE` = {_fmt_ci(ov_pj['d_mae'], ov_pj['d_mae_ci_lo'], ov_pj['d_mae_ci_hi'], signed=True)}.",
        f"- **McNemar decision agreement (`G2` vs `G1`)**: harmful (`both_FA`={ov_p['harm_both_fa']}, `G1_only_FA`={ov_p['harm_b_only_fa']}, `G2_only_FA`={ov_p['harm_a_only_fa']}, `both_rej`={ov_p['harm_both_rej']}); beneficial (`both_FR`={ov_p['ben_both_fr']}, `G1_only_FR`={ov_p['ben_b_only_fr']}, `G2_only_FR`={ov_p['ben_a_only_fr']}, `both_acc`={ov_p['ben_both_acc']}).",
        "",
        "![Error decomposition across game families and KL budgets](figures/fig1_error_decomposition.png)",
        "",
        "---",
        "",
        "## 4. Stratified Results & Matched-KL Predictive Utility",
        "",
        "### 4.1 By Game Regime",
        "",
        "| Regime | G1 RMSE | G2 RMSE | Joint IS RMSE | Oracle G1 RMSE | Oracle G2 RMSE | d_MAE (G2-G1) [95% CI] | Pair SNR | Partial r(true, pair \\| G1, cell) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for rk, lbl in [
        ("additive (c=0,t=0)", "Additive (c=0, t=0)"),
        ("pairwise (c>0,t=0)", "Pairwise (c>0, t=0)"),
        ("threeway_n2 (t>0,N=2)", "Three-way N=2 (0 triples)"),
        ("threeway_n>=4 (t>0,N>=4)", "Three-way N>=4"),
    ]:
        if ("regime", rk, "g1") not in s_idx:
            continue
        pr = p_idx[("regime", rk, "g2_vs_g1")]
        lines.append(
            f"| {lbl} | {_fmt(s_idx[('regime', rk, 'g1')]['rmse'])} | {_fmt(s_idx[('regime', rk, 'g2')]['rmse'])} | "
            f"{_fmt(s_idx[('regime', rk, 'joint_is')]['rmse'])} | {_fmt(s_idx[('regime', rk, 'oracle_g1')]['rmse'])} | "
            f"{_fmt(s_idx[('regime', rk, 'oracle_g2')]['rmse'])} | "
            f"{_fmt_ci(pr['d_mae'], pr['d_mae_ci_lo'], pr['d_mae_ci_hi'], signed=True)} | "
            f"{_fmt(pr['pair_snr'], 2)} | {_fmt(pr['within_cell_partial_r_pair'], 3, signed=True)} |"
        )

    lines.extend([
        "",
        "### 4.2 By Team Size, Coupling, Topology, KL Budget, and Direction",
        "",
        "| Stratum | Value | G1 RMSE | G2 RMSE | d_RMSE (G2-G1) [95% CI] | G1 FAR (%) | G2 FAR (%) | Pair SNR | Partial r |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for s_name in ("agents", "coupling", "topology", "kl_target", "direction"):
        vals = sorted({r["value"] for r in stratified_rows if r["stratum"] == s_name}, key=lambda x: float(x) if x.replace(".", "", 1).isdigit() else x)
        for v in vals:
            g1r = s_idx[(s_name, v, "g1")]
            g2r = s_idx[(s_name, v, "g2")]
            pr = p_idx[(s_name, v, "g2_vs_g1")]
            lines.append(
                f"| `{s_name}` | `{v}` | {_fmt(g1r['rmse'])} | {_fmt(g2r['rmse'])} | "
                f"{_fmt_ci(pr['d_rmse'], pr['d_rmse_ci_lo'], pr['d_rmse_ci_hi'], signed=True)} | "
                f"{_fmt(g1r['far'] * 100 if g1r['far'] is not None else None, 2)} | "
                f"{_fmt(g2r['far'] * 100 if g2r['far'] is not None else None, 2)} | "
                f"{_fmt(pr['pair_snr'], 2)} | {_fmt(pr['within_cell_partial_r_pair'], 3, signed=True)} |"
            )

    lines.extend([
        "",
        "![Team size and coupling crossover](figures/fig2_team_size_coupling_crossover.png)",
        "",
        "![Decision error rates across team size and direction](figures/fig3_decision_error_rates.png)",
        "",
        "![Matched-KL incremental predictive utility](figures/fig4_matched_kl_utility.png)",
        "",
        "![Topology and three-way negative control](figures/fig5_topology_and_threeway_control.png)",
        "",
        "---",
        "",
        "## 5. Conditions Where `G2` Performs Worse Than `G1`",
        "",
        f"Across all {len(cell_rows)} design cells, `G2` exhibits higher RMSE than `G1` in **{len(worse_rmse_cells)}** cells and higher MAE in **{len(worse_mae_cells)}** cells. This occurs reliably when the pairwise term has low SNR relative to finite-sample ratio variance:",
        "1. **Additive games (`c=0, t=0`)**: `oracle_pair = 0`, so `pair` adds pure zero-mean variance.",
        "2. **Large teams under fixed team KL (`N=16`, especially `c <= 0.5`)**: per-agent perturbation scales as $O(1/\\sqrt{N})$ and pairwise oracle bias shrinks as $O(1/N)$, whereas sampling noise remains $O(\\mathrm{KL}/\\sqrt{M})$, reducing SNR and increasing `N=16` FAR.",
        "3. **Large KL (`kl=0.20`) with weak/zero coupling**: ratio variance grows with KL while pairwise signal is absent or small.",
        "",
        "### Top 10 Experimental Cells Where `G2` Underperforms `G1` Most (by `d_RMSE`)",
        "",
        "| Cell (`N, topo, c, t, kl, dir`) | G1 RMSE | G2 RMSE | d_RMSE | d_MAE [95% CI] | Pair SNR |",
        "|---|---:|---:|---:|---:|---:|",
    ])

    for r in sorted(cell_rows, key=lambda x: x["d_rmse_g2_g1"], reverse=True)[:10]:
        cell_lbl = f"({r['agents']}, {r['topology']}, {r['coupling']}, {r['triple']}, {r['kl_target']}, {r['direction']})"
        lines.append(
            f"| `{cell_lbl}` | {_fmt(r['g1_rmse'], 5)} | {_fmt(r['g2_rmse'], 5)} | "
            f"{_fmt(r['d_rmse_g2_g1'], 5, signed=True)} | "
            f"{_fmt_ci(r['d_mae_g2_g1'], r['d_mae_ci_lo'], r['d_mae_ci_hi'], digits=5, signed=True)} | "
            f"{_fmt(r['pair_snr'], 2)} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 6. Reproducibility",
        "",
        "```bash",
        "uv sync",
        "uv run pytest -v",
        "uv run python -m ia_mappo.sweep --output results/phase0",
        "uv run python -m ia_mappo.analysis --input results/phase0 --output results/phase0/analysis",
        "```",
        "",
    ])
    return "\n".join(lines)


def run_analysis(
    input_dir: Path,
    output_dir: Path,
    n_boot: int = 2000,
    seed: int = 0,
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Run full Phase 0 statistical analysis without modifying input_dir."""
    trials = load_trials(input_dir / "trials.csv")
    summary_path = input_dir / "summary.csv"
    config_path = input_dir / "config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else None
    summary_check: dict[str, Any] = {"checked_summary_rows": 0, "max_abs_diff": 0.0}
    if summary_path.exists():
        summary_rows = load_summary(summary_path)
        summary_check = verify_summary_consistency(trials, summary_rows, tol=tol)

    checks = compute_analytical_checks(trials, tol=tol)
    cand = build_candidate_table(trials, tol=tol)
    boot_weights = make_bootstrap_weights(cand.cell_ids, n_boot=n_boot, seed=seed, stratify_by_cell=True)

    stratified_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    for s_name, s_val, cm, rm in _build_strata_specs(cand, trials):
        m_rows, p_rows = analyze_stratum(s_name, s_val, cand, cm, boot_weights, trials=trials, row_mask=rm)
        stratified_rows.extend(m_rows)
        paired_rows.extend(p_rows)

    cell_rows = evaluate_cells(cand, trials, boot_weights)

    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = output_dir / "figures"
    fig_manifest = generate_figures(stratified_rows, paired_rows, cell_rows, trials, fig_dir)
    report_text = render_report(config, checks, summary_check, stratified_rows, paired_rows, cell_rows, n_boot)

    _write_csv(output_dir / "stratified_metrics.csv", stratified_rows)
    _write_csv(output_dir / "paired_comparisons.csv", paired_rows)
    _write_csv(output_dir / "cell_comparisons.csv", cell_rows)
    (output_dir / "validation.json").write_text(
        json.dumps({"analytical_checks": checks, "summary_consistency": summary_check, "figures": fig_manifest}, indent=2) + "\n"
    )
    (output_dir / "report.md").write_text(report_text)

    return {
        "n_stratified_rows": len(stratified_rows),
        "n_paired_rows": len(paired_rows),
        "n_cell_rows": len(cell_rows),
        "figures": fig_manifest,
        "output_dir": str(output_dir),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("results/phase0"))
    p.add_argument("--output", type=Path, default=Path("results/phase0/analysis"))
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tol", type=float, default=1e-10)
    args = p.parse_args()
    if args.bootstrap < 0 or args.tol < 0:
        p.error("bootstrap and tol must be non-negative")
    res = run_analysis(args.input, args.output, n_boot=args.bootstrap, seed=args.seed, tol=args.tol)
    print(f"Wrote Phase 0 analysis, {len(res['figures'])} figures (PDF+PNG), and report.md to {args.output}")


if __name__ == "__main__":
    main()
