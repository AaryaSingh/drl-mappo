"""Data schemas and CSV I/O for Phase 0 and Phase 0.5 statistical analysis."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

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

REQUIRED_TRIAL_COLUMNS = (
    "agents",
    "topology",
    "coupling",
    "triple",
    "kl_target",
    "direction",
    "trial",
    "replicate",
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

REQUIRED_SUMMARY_COLUMNS = (
    "agents",
    "topology",
    "coupling",
    "triple",
    "kl_target",
    "direction",
    "method",
    "n_candidates",
    "n_batches",
    "harmful_batches",
    "beneficial_batches",
    "rmse",
    "bias",
    "mae",
    "sign_error",
    "false_accept_rate",
    "false_reject_rate",
    "mean_sampling_se",
    "accept_rate",
)


@dataclass(frozen=True)
class TrialTable:
    """Typed columnar view of Phase 0 / Phase 0.5 trials.csv."""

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
    samples: np.ndarray | None = None
    split: np.ndarray | None = None
    suite: np.ndarray | None = None
    group_id: np.ndarray | None = None
    min_old_p: np.ndarray | None = None
    max_old_p: np.ndarray | None = None
    min_new_p: np.ndarray | None = None
    max_new_p: np.ndarray | None = None
    reward_var_old: np.ndarray | None = None
    reward_std: np.ndarray | None = None
    scaled_reward_var_old: np.ndarray | None = None
    norm_mode: np.ndarray | None = None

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
    is_harmful_cand: np.ndarray
    is_beneficial_cand: np.ndarray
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
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        missing = [c for c in REQUIRED_TRIAL_COLUMNS if c not in fieldnames]
        if missing:
            raise ValueError(f"trials.csv missing required columns: {missing}")
        rows = list(reader)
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
        samples=np.array([int(r["samples"]) for r in rows], dtype=np.int64) if "samples" in fieldnames else None,
        split=np.array([r["split"] for r in rows], dtype=object) if "split" in fieldnames else None,
        suite=np.array([r["suite"] for r in rows], dtype=object) if "suite" in fieldnames else None,
        group_id=np.array([int(r["group_id"]) for r in rows], dtype=np.int64) if "group_id" in fieldnames else None,
        min_old_p=np.array([float(r["min_old_p"]) for r in rows], dtype=np.float64) if "min_old_p" in fieldnames else None,
        max_old_p=np.array([float(r["max_old_p"]) for r in rows], dtype=np.float64) if "max_old_p" in fieldnames else None,
        min_new_p=np.array([float(r["min_new_p"]) for r in rows], dtype=np.float64) if "min_new_p" in fieldnames else None,
        max_new_p=np.array([float(r["max_new_p"]) for r in rows], dtype=np.float64) if "max_new_p" in fieldnames else None,
        reward_var_old=np.array([float(r["reward_var_old"]) for r in rows], dtype=np.float64) if "reward_var_old" in fieldnames else None,
        reward_std=np.array([float(r["reward_std"]) for r in rows], dtype=np.float64) if "reward_std" in fieldnames else None,
        scaled_reward_var_old=np.array([float(r["scaled_reward_var_old"]) for r in rows], dtype=np.float64) if "scaled_reward_var_old" in fieldnames else None,
        norm_mode=np.array([r["norm_mode"] for r in rows], dtype=object) if "norm_mode" in fieldnames else None,
    )


def load_summary(path: Path) -> list[dict[str, Any]]:
    """Load summary.csv preserving blank rates as None."""
    with Path(path).open(newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        missing = [c for c in REQUIRED_SUMMARY_COLUMNS if c not in fieldnames]
        if missing:
            raise ValueError(f"summary.csv missing required columns: {missing}")
        rows = list(reader)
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


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a list of dictionaries to CSV."""
    if not rows:
        return
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
