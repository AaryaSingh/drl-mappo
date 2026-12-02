"""Fail-fast validation of structural integrity, summary consistency, and analytical invariants."""
from __future__ import annotations

from typing import Any

import numpy as np

from .data import ESTIMATORS, KEYS, METHODS, ORACLE_FOR, TrialTable

FLOAT_FIELDS = (
    "coupling",
    "triple",
    "kl_target",
    "team_kl",
    "true_gain",
    "oracle_g1",
    "oracle_pair",
    "oracle_g2",
    "oracle_remainder",
    "g1",
    "g1_se",
    "pair",
    "pair_se",
    "g2",
    "g2_se",
    "joint_is",
    "joint_is_se",
)

CANDIDATE_CONSTANT_FIELDS = (
    "team_kl",
    "true_gain",
    "oracle_g1",
    "oracle_pair",
    "oracle_g2",
    "oracle_remainder",
)

VALID_SPLITS = ("train", "val", "eval", "test")


def validate_policy_probs(p: np.ndarray, name: str = "probs") -> np.ndarray:
    """Ensure policy probabilities are finite and strictly interior in (0, 1)."""
    arr = np.asarray(p, dtype=np.float64)
    if arr.size == 0:
        raise ValueError(f"Policy probability array '{name}' cannot be empty")
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite values found in policy probabilities '{name}'")
    if np.any((arr <= 0.0) | (arr >= 1.0)):
        raise ValueError(f"Invalid policy probabilities in '{name}': must lie strictly in (0, 1)")
    return arr


def validate_trials(
    trials: TrialTable,
    check_invariants: bool = True,
    tol: float = 1e-10,
    invariant_tol: float = 1e-8,
) -> dict[str, Any]:
    """Enforce finiteness, policy/sample/partition validity, metadata consistency, and analytical invariants."""
    if trials.n_rows == 0:
        raise ValueError("TrialTable cannot be empty")

    for field in FLOAT_FIELDS:
        arr = getattr(trials, field)
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values found in trials column '{field}'")

    for opt_float in ("min_old_p", "max_old_p", "min_new_p", "max_new_p", "reward_var_old", "reward_std", "scaled_reward_var_old"):
        arr = getattr(trials, opt_float)
        if arr is not None and not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values found in trials column '{opt_float}'")

    if np.any(trials.agents < 2):
        raise ValueError("agents must be >= 2 for all rows")
    if np.any(trials.coupling < 0) or np.any(trials.triple < 0) or np.any(trials.kl_target < 0) or np.any(trials.team_kl < 0):
        raise ValueError("coupling, triple, kl_target, and team_kl must be non-negative")
    if np.any(trials.replicate < 0):
        raise ValueError("replicate indices must be non-negative")
    if trials.samples is not None and np.any(trials.samples < 2):
        raise ValueError("Invalid sample counts: samples must be >= 2 for sample variances (ddof=1)")
    for se_col in ("g1_se", "pair_se", "g2_se", "joint_is_se"):
        if np.any(getattr(trials, se_col) < 0):
            raise ValueError(f"Negative standard error in column '{se_col}'")

    for p_col in ("min_old_p", "max_old_p", "min_new_p", "max_new_p"):
        p_arr = getattr(trials, p_col)
        if p_arr is not None:
            validate_policy_probs(p_arr, name=p_col)
    if trials.min_old_p is not None and trials.max_old_p is not None and np.any(trials.min_old_p > trials.max_old_p + 1e-12):
        raise ValueError("Inconsistent policy probability bounds: min_old_p > max_old_p")
    if trials.min_new_p is not None and trials.max_new_p is not None and np.any(trials.min_new_p > trials.max_new_p + 1e-12):
        raise ValueError("Inconsistent policy probability bounds: min_new_p > max_new_p")

    if trials.reward_var_old is not None and np.any(trials.reward_var_old < 0):
        raise ValueError("Negative reward variance in 'reward_var_old'")
    if trials.reward_std is not None and np.any(trials.reward_std < 0):
        raise ValueError("Negative reward standard deviation in 'reward_std'")
    if trials.reward_var_old is not None and trials.reward_std is not None:
        if np.max(np.abs(trials.reward_std - np.sqrt(trials.reward_var_old))) > invariant_tol:
            raise ValueError("Inconsistent reward_std vs sqrt(reward_var_old)")
    if trials.norm_mode is not None and trials.scaled_reward_var_old is not None:
        unit_mask = trials.norm_mode == "unit_var"
        if np.any(unit_mask):
            if trials.reward_var_old is not None and np.any(trials.reward_var_old[unit_mask] <= 1e-15):
                raise ValueError("Zero-variance game encountered under unit_var normalization")
            max_var_dev = float(np.max(np.abs(trials.scaled_reward_var_old[unit_mask] - 1.0)))
            if max_var_dev > invariant_tol:
                raise ValueError(f"Unit-variance normalized reward violates Var_old(A) == 1 (max dev={max_var_dev:.3e})")

    # Check duplicate (trial, replicate) or (trial, samples, replicate) if Phase 0.5 multi-M
    if trials.samples is not None:
        keys = list(zip(trials.trial.tolist(), trials.samples.tolist(), trials.replicate.tolist()))
    else:
        keys = list(zip(trials.trial.tolist(), trials.replicate.tolist()))
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate (trial, replicate) records detected in trials.csv")

    # Check candidate metadata and exact oracle values are invariant within each trial
    unique_trials, inv = np.unique(trials.trial, return_inverse=True)
    cells = trials.cell_tuples()
    first_cell: dict[int, tuple[Any, ...]] = {}
    for row_idx, cand_idx in enumerate(inv):
        c_cell = cells[row_idx]
        if cand_idx not in first_cell:
            first_cell[cand_idx] = c_cell
        elif first_cell[cand_idx] != c_cell:
            raise ValueError(
                f"Inconsistent candidate metadata for trial={int(unique_trials[cand_idx])}: "
                f"{first_cell[cand_idx]} vs {c_cell}"
            )

    for opt_meta in ("suite", "split", "group_id", "norm_mode"):
        arr = getattr(trials, opt_meta)
        if arr is None:
            continue
        seen_meta: dict[int, Any] = {}
        for row_idx, cand_idx in enumerate(inv):
            val = arr[row_idx]
            if cand_idx not in seen_meta:
                seen_meta[cand_idx] = val
            elif seen_meta[cand_idx] != val:
                raise ValueError(
                    f"Inconsistent candidate metadata '{opt_meta}' for trial={int(unique_trials[cand_idx])}: "
                    f"{seen_meta[cand_idx]} vs {val}"
                )

    if trials.split is not None:
        bad_splits = set(str(x) for x in trials.split) - set(VALID_SPLITS)
        if bad_splits:
            raise ValueError(f"Invalid partition label(s) in split column: {sorted(bad_splits)}")
        trial_splits: dict[int, set[str]] = {}
        for row_idx in range(trials.n_rows):
            tid = int(trials.trial[row_idx])
            trial_splits.setdefault(tid, set()).add(str(trials.split[row_idx]))
        leaked_trials = [tid for tid, sp in trial_splits.items() if len(sp) > 1]
        if leaked_trials:
            raise ValueError(f"Candidate partition leakage for trials: {leaked_trials[:5]}")
        if trials.group_id is not None:
            grp_splits: dict[int, set[str]] = {}
            for row_idx in range(trials.n_rows):
                gid = int(trials.group_id[row_idx])
                grp_splits.setdefault(gid, set()).add(str(trials.split[row_idx]))
            leaked_grps = [gid for gid, sp in grp_splits.items() if len(sp) > 1]
            if leaked_grps:
                raise ValueError(f"Group partition leakage across splits for group_id: {leaked_grps[:5]}")

    for col in CANDIDATE_CONSTANT_FIELDS:
        arr = getattr(trials, col)
        c_min = np.full(unique_trials.size, np.inf)
        c_max = np.full(unique_trials.size, -np.inf)
        np.minimum.at(c_min, inv, arr)
        np.maximum.at(c_max, inv, arr)
        max_spread = float(np.max(c_max - c_min))
        if max_spread > 1e-10:
            raise ValueError(
                f"Candidate-constant column '{col}' varies across replicates of the same trial "
                f"(max spread={max_spread:.3e})"
            )

    checks = compute_analytical_checks(trials, tol=tol)
    if check_invariants:
        if checks["max_abs_kl_error"] > invariant_tol:
            raise ValueError(f"KL matching invariant violated: max error={checks['max_abs_kl_error']:.3e}")
        if checks["additive_max_abs_oracle_pair"] is not None and checks["additive_max_abs_oracle_pair"] > invariant_tol:
            raise ValueError(
                f"Additive game has nonzero oracle_pair={checks['additive_max_abs_oracle_pair']:.3e}"
            )
        if checks["additive_max_abs_oracle_remainder"] is not None and checks["additive_max_abs_oracle_remainder"] > invariant_tol:
            raise ValueError(
                f"Additive game has nonzero oracle_remainder={checks['additive_max_abs_oracle_remainder']:.3e}"
            )
        if checks["pairwise_max_abs_oracle_remainder"] is not None and checks["pairwise_max_abs_oracle_remainder"] > invariant_tol:
            raise ValueError(
                f"Pairwise game has nonzero oracle_remainder={checks['pairwise_max_abs_oracle_remainder']:.3e}"
            )
        if checks["oracle_g2_identity_max_abs_diff"] > invariant_tol:
            raise ValueError(
                f"oracle_g1 + oracle_pair == oracle_g2 identity violated: max diff={checks['oracle_g2_identity_max_abs_diff']:.3e}"
            )
        if checks["oracle_expansion_max_abs_diff"] > invariant_tol:
            raise ValueError(
                f"Oracle expansion mismatch: max diff={checks['oracle_expansion_max_abs_diff']:.3e}"
            )
        if checks["g2_identity_max_abs_diff"] > invariant_tol:
            raise ValueError(
                f"g1 + pair == g2 identity violated: max diff={checks['g2_identity_max_abs_diff']:.3e}"
            )
        for est, dec in checks["mse_decomposition"].items():
            if dec["identity_abs_diff"] > 1e-12:
                raise ValueError(
                    f"MSE decomposition identity violated for {est}: diff={dec['identity_abs_diff']:.3e}"
                )

    return checks


def compute_analytical_checks(trials: TrialTable, tol: float = 1e-10) -> dict[str, Any]:
    """Compute exact mathematical diagnostic checks on trials.csv."""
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
        "oracle_g2_identity_max_abs_diff": float(np.max(np.abs((trials.oracle_g1 + trials.oracle_pair) - trials.oracle_g2))),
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


def verify_summary_consistency(
    trials: TrialTable,
    summary_rows: list[dict[str, Any]],
    tol: float = 1e-10,
) -> dict[str, Any]:
    """Fail-fast cross-check of summary.csv completeness, uniqueness, and exact values."""
    cells = trials.cell_tuples()
    cell_indices: dict[tuple[Any, ...], list[int]] = {}
    for idx, cell in enumerate(cells):
        cell_indices.setdefault(cell, []).append(idx)

    seen: set[tuple[tuple[Any, ...], str]] = set()
    max_diff = 0.0
    checked = 0
    for row in summary_rows:
        key = tuple(row[k] for k in KEYS)
        method = row["method"]
        if method not in METHODS:
            raise ValueError(f"Unknown method '{method}' in summary.csv")
        if key not in cell_indices:
            raise ValueError(f"Unexpected summary cell {key} absent from trials.csv")
        pair_key = (key, method)
        if pair_key in seen:
            raise ValueError(f"Duplicate summary row for cell={key}, method={method}")
        seen.add(pair_key)

        idx = np.asarray(cell_indices[key], dtype=np.int64)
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
            raise ValueError(f"n_candidates mismatch for {key}")
        if row["n_batches"] != int(idx.size):
            raise ValueError(f"n_batches mismatch for {key}")
        if row["harmful_batches"] != int(harm.sum()):
            raise ValueError(f"harmful_batches mismatch for {key}")
        if row["beneficial_batches"] != int(ben.sum()):
            raise ValueError(f"beneficial_batches mismatch for {key}")

        for metric, val in recomputed.items():
            ref = row[metric]
            if val is None or ref is None:
                if val is not ref:
                    raise ValueError(f"None mismatch for {key} {method} {metric}: {val} vs {ref}")
            else:
                if not np.isfinite(ref):
                    raise ValueError(f"Non-finite summary value for {key} {method} {metric}: {ref}")
                diff = abs(val - ref)
                max_diff = max(max_diff, diff)
                if diff > 1e-12:
                    raise ValueError(f"Value mismatch for {key} {method} {metric}: {val} vs {ref}")
        checked += 1

    expected_pairs = {(cell, m) for cell in cell_indices for m in METHODS}
    missing = expected_pairs - seen
    if missing:
        raise ValueError(f"Incomplete summary.csv: {len(missing)} missing (cell, method) pairs")

    return {"checked_summary_rows": checked, "max_abs_diff": max_diff}


def validate_all(
    trials: TrialTable,
    summary_rows: list[dict[str, Any]] | None = None,
    check_invariants: bool = True,
    tol: float = 1e-10,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run all trial and summary validations before any statistics or plots."""
    checks = validate_trials(trials, check_invariants=check_invariants, tol=tol)
    summary_check = (
        verify_summary_consistency(trials, summary_rows, tol=tol)
        if summary_rows is not None
        else {"checked_summary_rows": 0, "max_abs_diff": 0.0}
    )
    return checks, summary_check
