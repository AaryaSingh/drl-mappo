"""Stage 1 feasibility gate: split-batch held-out first-order validation for PPO epoch stopping.

PR #4.1 and PR #4.2 (Experiments E & F) established that passive second-order interaction terms
(`I2`, `T2`) do not clear practical thresholds at realistic batch sizes and critic quality, whereas
same-batch rollout optimism is the single largest error source (`+0.81` to `+4.98 x |Delta J|` in
Experiment F; `4x` epoch inflation on SMAX `2s3z`).

This module tests whether an internal train/validation split of an existing rollout batch `B`
(zero extra environment samples) can detect epoch overfitting and improve realized exact return
change `Delta J` relative to fixed-epoch PPO and KL-threshold early stopping.

Methods compared at matched total trajectory budget `B`:
* Full-batch baselines (all `B` trajectories used for PPO clipped gradient ascent, `e = 0..E_max`):
  - `fixed_e4`, `fixed_e8`, `fixed_e16`: fixed epoch counts.
  - `kl_0015`, `kl_003`, `kl_005`: stop before empirical KL exceeds target (rollback to previous epoch).
  - `oracle_stream_b`: pick `argmax_e G1_hat(e)` on an extra independent `B`-trajectory Stream B
    batch (upper bound without the split-batch sample tax).
  - `oracle_best_full`: best exact `Delta J` along the full-batch epoch path.
* Zero-extra-sample split-batch methods (`B_train = (1 - val_frac) * B`, `B_val = val_frac * B`):
  - `split_peak_g1`: run PPO epochs on `B_train`, pick `argmax_e G1_val(e)` on `B_val` (rollback).
  - `split_early_g1`: stop at first epoch where `G1_val(e) < G1_val(e - 1)` (rollback to `e - 1`).
  - `split_peak_lclip`: pick `argmax_e L_clip_val(e)` on `B_val` (rollback).
  - `split_refit_g1`: use `e* = argmax_e G1_val(e)` from the split, then take `p_full[e*]` (zero
    training-sample tax, paying only extra gradient compute).

Pre-specified Stage 1 gate (fixed before running the sweep):
Primary slice: `H = 32`, `gae95_e2` and `gae95_e8`, `B in {64, 256}`, rewards pooled (and reported
separately). A zero-extra-sample split-batch method passes if:
1. In the `aggressive` regime, it achieves statistically significantly higher mean exact `Delta J`
   (95% MDP-clustered bootstrap CI > 0) than `fixed_e8` and `fixed_e16`, and lowers harmful-update
   rate `P(Delta J < 0)`.
2. In the `nominal` regime, it does not degrade mean exact `Delta J` by more than 5% relative to
   `fixed_e4`.
3. Across both regimes combined (without per-regime tuning), it matches or beats the best fixed
   KL-stopping threshold.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from .multistep_budget import advantage_rms, gae_advantages, perturbed_value_function
from .multistep_mdp import (
    CooperativeMDP,
    ExactPolicyEvaluation,
    evaluate_policy_exact,
    make_cooperative_mdp,
)
from .multistep_temporal import HARM_TOL, sample_old_trajectories, trajectory_advantages

ADV_SPECS: tuple[tuple[str, float | None, float | None], ...] = (
    ("exact", None, None),
    ("mc", None, None),
    ("gae95_e0", 0.95, 0.0),
    ("gae95_e2", 0.95, 2.0),
    ("gae95_e8", 0.95, 8.0),
)
ADV_NAMES: tuple[str, ...] = tuple(spec[0] for spec in ADV_SPECS)

# (name, step_size_logit_rms, clip_eps)
LR_REGIMES: tuple[tuple[str, float, float], ...] = (
    ("nominal", 0.06, 0.2),
    ("aggressive", 0.25, 0.5),
)
REGIME_NAMES: tuple[str, ...] = tuple(r[0] for r in LR_REGIMES)

KL_TARGETS: tuple[tuple[str, float], ...] = (
    ("kl_0015", 0.015),
    ("kl_003", 0.03),
    ("kl_005", 0.05),
)

METHODS: tuple[str, ...] = (
    "fixed_e4",
    "fixed_e8",
    "fixed_e16",
    "kl_0015",
    "kl_003",
    "kl_005",
    "split_peak_g1",
    "split_early_g1",
    "split_peak_lclip",
    "split_refit_g1",
    "oracle_stream_b",
    "oracle_best_full",
)
SPLIT_METHODS: tuple[str, ...] = (
    "split_peak_g1",
    "split_early_g1",
    "split_peak_lclip",
    "split_refit_g1",
)
KL_METHODS: tuple[str, ...] = tuple(k[0] for k in KL_TARGETS)


@dataclass(frozen=True)
class SplitStoppingConfig:
    sizes: tuple[tuple[int, int], ...] = ((3, 4), (5, 16))
    transition_modes: tuple[str, ...] = ("directional_chain", "random_softmax")
    couplings: tuple[float, ...] = (0.0, 1.0)
    horizons: tuple[int, ...] = (32,)
    batch_sizes: tuple[int, ...] = (64, 256)
    val_frac: float = 0.25
    max_epochs: int = 16
    mdps_per_cell: int = 4
    gamma: float = 0.95
    tau: float = 0.5


PRESETS: dict[str, SplitStoppingConfig] = {
    "smoke": SplitStoppingConfig(
        sizes=((3, 4),),
        transition_modes=("directional_chain",),
        couplings=(0.0, 1.0),
        horizons=(16,),
        batch_sizes=(64,),
        max_epochs=16,
        mdps_per_cell=2,
    ),
    "full": SplitStoppingConfig(),
}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _logit(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-7, 1.0 - 1e-7)
    return np.log(pc / (1.0 - pc))


def clipped_surrogate_gradient(
    mdp: CooperativeMDP,
    eval_old: ExactPolicyEvaluation,
    p_old: np.ndarray,
    p_now: np.ndarray,
    states: np.ndarray,
    actions: np.ndarray,
    advantages: np.ndarray,
    clip_eps: float,
) -> np.ndarray:
    """Gradient in logit space of the MAPPO clipped first-order surrogate on a rollout batch.

    Advantages are standardized on the training batch (matching standard MAPPO) before computing
    the clipped policy gradient.
    """
    adv_std = float(np.std(advantages))
    adv_norm = (advantages - float(np.mean(advantages))) / (adv_std + 1e-8)
    disc = np.power(mdp.gamma, np.arange(mdp.horizon, dtype=np.float64)) / eval_old.z_norm
    w = (adv_norm * disc[None, :]).ravel()
    flat_s = states.ravel()
    bits = mdp.action_bits[actions.ravel()]  # (n, N)
    pn = np.clip(p_now, 1e-7, 1.0 - 1e-7)[flat_s]
    po = np.clip(p_old, 1e-7, 1.0 - 1e-7)[flat_s]
    ratio = np.where(bits == 1, pn / po, (1.0 - pn) / (1.0 - po))

    # Subgradient of min(r * A, clip(r, 1 - eps, 1 + eps) * A) is active where unclipped is binding.
    active = np.where(w[:, None] >= 0.0, ratio < (1.0 + clip_eps), ratio > (1.0 - clip_eps))
    vals = np.where(active, w[:, None] * ratio * (bits - pn), 0.0)

    grad = np.empty((mdp.n_states, mdp.n_agents), dtype=np.float64)
    for i in range(mdp.n_agents):
        grad[:, i] = np.bincount(flat_s, weights=vals[:, i], minlength=mdp.n_states)
    return grad / float(states.shape[0])


def evaluate_batch_surrogates(
    mdp: CooperativeMDP,
    eval_old: ExactPolicyEvaluation,
    p_old: np.ndarray,
    p_now: np.ndarray,
    states: np.ndarray,
    actions: np.ndarray,
    advantages: np.ndarray,
    clip_eps: float,
) -> tuple[float, float, float]:
    """Compute `(G1_hat, L_clip_hat, emp_team_kl)` on a rollout batch for candidate `p_now`.

    Uses unnormalized `advantages` (matching `multistep_temporal` and `multistep_budget`) so `G1_hat`
    is an unbiased estimator of the local first-order return change `G1` when evaluated on a held-out
    batch. `emp_team_kl` is the discounted-occupancy empirical team KL `E_batch[sum_i KL(old || now)]`.
    """
    disc = np.power(mdp.gamma, np.arange(mdp.horizon, dtype=np.float64)) / eval_old.z_norm
    w = disc[None, :]  # (1, H)
    pn = np.clip(p_now, 1e-7, 1.0 - 1e-7)
    po = np.clip(p_old, 1e-7, 1.0 - 1e-7)

    # Empirical team KL over visited states (discounted).
    kl_state = np.sum(
        po * np.log(po / pn) + (1.0 - po) * np.log((1.0 - po) / (1.0 - pn)),
        axis=-1,
    )  # (S,)
    emp_kl = float(np.mean(np.sum(w * kl_state[states], axis=1)))

    # Per-agent importance ratios at visited (s, a).
    flat_s = states.ravel()
    bits = mdp.action_bits[actions.ravel()]  # (B*H, N)
    pn_sa = pn[flat_s]
    po_sa = po[flat_s]
    ratio = np.where(bits == 1, pn_sa / po_sa, (1.0 - pn_sa) / (1.0 - po_sa))  # (B*H, N)
    u = ratio - 1.0

    w_adv = (w * advantages).ravel()  # (B*H,)
    g1_hat = float(np.sum(w_adv * np.sum(u, axis=1)) / float(states.shape[0]))

    u_clip = np.clip(ratio, 1.0 - clip_eps, 1.0 + clip_eps) - 1.0
    term_unclip = w_adv[:, None] * u
    term_clip = w_adv[:, None] * u_clip
    l_clip_hat = float(np.sum(np.minimum(term_unclip, term_clip)) / float(states.shape[0]))
    return g1_hat, l_clip_hat, emp_kl


def run_ppo_epoch_path(
    mdp: CooperativeMDP,
    eval_old: ExactPolicyEvaluation,
    p_old: np.ndarray,
    states: np.ndarray,
    actions: np.ndarray,
    advantages: np.ndarray,
    *,
    max_epochs: int,
    step_size: float,
    clip_eps: float,
) -> list[np.ndarray]:
    """Run `max_epochs` RMS-normalized clipped-surrogate ascent steps on `(states, actions, advantages)`.

    Returns `[p_0, p_1, ..., p_{max_epochs}]` where `p_0 = p_old`.
    """
    theta = _logit(p_old).copy()
    path: list[np.ndarray] = [p_old.copy()]
    p_now = p_old.copy()
    for _ in range(int(max_epochs)):
        grad = clipped_surrogate_gradient(
            mdp, eval_old, p_old, p_now, states, actions, advantages, clip_eps
        )
        rms = float(np.sqrt(np.mean(grad ** 2)))
        if rms <= 1e-15:
            path.append(p_now.copy())
            continue
        theta = np.clip(theta + float(step_size) * (grad / rms), -8.0, 8.0)
        p_now = _sigmoid(theta)
        path.append(p_now.copy())
    return path


def _select_epoch_peak(scores: np.ndarray) -> int:
    """Epoch `e in 0..E` maximizing `scores[e]` (ties go to smaller `e`)."""
    return int(np.argmax(scores))


def _select_epoch_early_stop(scores: np.ndarray) -> int:
    """Stop at first epoch `e >= 1` where `scores[e] < scores[e - 1]`, returning `e - 1`."""
    best = 0
    for e in range(1, len(scores)):
        if scores[e] < scores[e - 1]:
            return best
        best = e
    return best


def _select_epoch_kl(kls: np.ndarray, target_kl: float) -> int:
    """Last epoch `e >= 0` before empirical KL exceeds `target_kl`."""
    chosen = 0
    for e in range(1, len(kls)):
        if kls[e] > target_kl:
            return chosen
        chosen = e
    return chosen


def _exact_delta_j(mdp: CooperativeMDP, eval_old: ExactPolicyEvaluation, p_cand: np.ndarray) -> float:
    ev = evaluate_policy_exact(mdp, p_cand)
    return float((ev.j - eval_old.j) / eval_old.z_norm)


def _all_advantages(
    mdp: CooperativeMDP,
    eval_old: ExactPolicyEvaluation,
    critics: dict[float, np.ndarray],
    states: np.ndarray,
    actions: np.ndarray,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name, lam, eps in ADV_SPECS:
        if lam is None or eps is None:
            out[name] = trajectory_advantages(mdp, eval_old, states, actions, name)
        else:
            out[name] = gae_advantages(mdp, critics[eps], states, actions, lam)
    return out


def run_split_stopping(
    output_dir: Path,
    *,
    seed: int,
    config: SplitStoppingConfig = PRESETS["full"],
    code_version: str = "",
) -> dict[str, Any]:
    """Run one seed (one Slurm array task) of the Stage 1 split-batch stopping sweep."""
    t0 = time.perf_counter()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(seed) * 2_000_003 + 73)

    n_methods = len(METHODS)
    keys: dict[str, list[Any]] = {
        "size": [],
        "transition_mode": [],
        "reward": [],
        "horizon": [],
        "batch_size": [],
        "adv_kind": [],
        "regime": [],
        "mdp_id": [],
    }
    delta_j_rows: list[np.ndarray] = []
    chosen_epoch_rows: list[np.ndarray] = []
    chosen_kl_rows: list[np.ndarray] = []
    train_g1_rows: list[np.ndarray] = []
    val_g1_rows: list[np.ndarray] = []

    max_b = max(config.batch_sizes)
    e_max = int(config.max_epochs)
    mdp_counter = 0

    for n_agents, n_states in config.sizes:
        size_label = f"{n_agents}x{n_states}"
        for mode in config.transition_modes:
            for coupling in config.couplings:
                reward_label = "additive" if coupling == 0.0 else "coupled"
                for h in config.horizons:
                    for _ in range(config.mdps_per_cell):
                        mdp = make_cooperative_mdp(
                            n_agents=n_agents,
                            n_states=n_states,
                            horizon=h,
                            gamma=config.gamma,
                            transition_dependence=config.tau,
                            reward_coupling=coupling,
                            triple_coupling=0.0,
                            rng=rng,
                            transition_mode=mode,
                        )
                        p_old = rng.uniform(0.2, 0.8, size=(n_states, n_agents))
                        eval_old = evaluate_policy_exact(mdp, p_old)
                        rms_a = advantage_rms(mdp, eval_old, p_old)
                        v_noise = rng.normal(size=(h, n_states))
                        critics = {
                            eps: perturbed_value_function(eval_old, eps * rms_a, v_noise)
                            for eps in {e for _, _, e in ADV_SPECS if e is not None}
                        }

                        # Sample main rollout pool and independent Stream B pool of size max_b.
                        st_main, ac_main = sample_old_trajectories(mdp, p_old, max_b, rng)
                        st_sb, ac_sb = sample_old_trajectories(mdp, p_old, max_b, rng)
                        adv_main_all = _all_advantages(mdp, eval_old, critics, st_main, ac_main)
                        adv_sb_all = _all_advantages(mdp, eval_old, critics, st_sb, ac_sb)

                        cluster_id = int(seed) * 100_000 + mdp_counter
                        mdp_counter += 1

                        for b in config.batch_sizes:
                            b_val = max(1, int(round(b * config.val_frac)))
                            b_tr = b - b_val
                            st_b, ac_b = st_main[:b], ac_main[:b]
                            st_tr, ac_tr = st_b[:b_tr], ac_b[:b_tr]
                            st_va, ac_va = st_b[b_tr:], ac_b[b_tr:]
                            st_sbb, ac_sbb = st_sb[:b], ac_sb[:b]

                            for adv_name in ADV_NAMES:
                                adv_b = adv_main_all[adv_name][:b]
                                adv_tr = adv_b[:b_tr]
                                adv_va = adv_b[b_tr:]
                                adv_sbb = adv_sb_all[adv_name][:b]

                                for reg_name, step_size, clip_eps in LR_REGIMES:
                                    path_full = run_ppo_epoch_path(
                                        mdp, eval_old, p_old, st_b, ac_b, adv_b,
                                        max_epochs=e_max, step_size=step_size, clip_eps=clip_eps,
                                    )
                                    path_split = run_ppo_epoch_path(
                                        mdp, eval_old, p_old, st_tr, ac_tr, adv_tr,
                                        max_epochs=e_max, step_size=step_size, clip_eps=clip_eps,
                                    )

                                    dj_full = np.empty(e_max + 1, dtype=np.float64)
                                    kl_full = np.empty(e_max + 1, dtype=np.float64)
                                    g1_train_full = np.empty(e_max + 1, dtype=np.float64)
                                    g1_sb_full = np.empty(e_max + 1, dtype=np.float64)

                                    dj_split = np.empty(e_max + 1, dtype=np.float64)
                                    kl_split = np.empty(e_max + 1, dtype=np.float64)
                                    g1_tr_split = np.empty(e_max + 1, dtype=np.float64)
                                    g1_va_split = np.empty(e_max + 1, dtype=np.float64)
                                    lclip_va_split = np.empty(e_max + 1, dtype=np.float64)

                                    dj_full[0] = 0.0
                                    kl_full[0] = 0.0
                                    g1_train_full[0] = 0.0
                                    g1_sb_full[0] = 0.0

                                    dj_split[0] = 0.0
                                    kl_split[0] = 0.0
                                    g1_tr_split[0] = 0.0
                                    g1_va_split[0] = 0.0
                                    lclip_va_split[0] = 0.0

                                    for e in range(1, e_max + 1):
                                        dj_full[e] = _exact_delta_j(mdp, eval_old, path_full[e])
                                        g1_f, _, kl_f = evaluate_batch_surrogates(
                                            mdp, eval_old, p_old, path_full[e], st_b, ac_b, adv_b, clip_eps
                                        )
                                        g1_sb, _, _ = evaluate_batch_surrogates(
                                            mdp, eval_old, p_old, path_full[e], st_sbb, ac_sbb, adv_sbb, clip_eps
                                        )
                                        g1_train_full[e] = g1_f
                                        kl_full[e] = kl_f
                                        g1_sb_full[e] = g1_sb

                                        dj_split[e] = _exact_delta_j(mdp, eval_old, path_split[e])
                                        g1_ts, _, kl_s = evaluate_batch_surrogates(
                                            mdp, eval_old, p_old, path_split[e], st_tr, ac_tr, adv_tr, clip_eps
                                        )
                                        g1_vs, lc_vs, _ = evaluate_batch_surrogates(
                                            mdp, eval_old, p_old, path_split[e], st_va, ac_va, adv_va, clip_eps
                                        )
                                        g1_tr_split[e] = g1_ts
                                        kl_split[e] = kl_s
                                        g1_va_split[e] = g1_vs
                                        lclip_va_split[e] = lc_vs

                                    e_peak_g1 = _select_epoch_peak(g1_va_split)
                                    e_early_g1 = _select_epoch_early_stop(g1_va_split)
                                    e_peak_lc = _select_epoch_peak(lclip_va_split)
                                    e_sb = _select_epoch_peak(g1_sb_full)
                                    e_best_full = _select_epoch_peak(dj_full)

                                    sel: dict[str, tuple[float, int, float, float, float]] = {
                                        "fixed_e4": (dj_full[min(4, e_max)], min(4, e_max), kl_full[min(4, e_max)], g1_train_full[min(4, e_max)], g1_sb_full[min(4, e_max)]),
                                        "fixed_e8": (dj_full[min(8, e_max)], min(8, e_max), kl_full[min(8, e_max)], g1_train_full[min(8, e_max)], g1_sb_full[min(8, e_max)]),
                                        "fixed_e16": (dj_full[e_max], e_max, kl_full[e_max], g1_train_full[e_max], g1_sb_full[e_max]),
                                        "split_peak_g1": (dj_split[e_peak_g1], e_peak_g1, kl_split[e_peak_g1], g1_tr_split[e_peak_g1], g1_va_split[e_peak_g1]),
                                        "split_early_g1": (dj_split[e_early_g1], e_early_g1, kl_split[e_early_g1], g1_tr_split[e_early_g1], g1_va_split[e_early_g1]),
                                        "split_peak_lclip": (dj_split[e_peak_lc], e_peak_lc, kl_split[e_peak_lc], g1_tr_split[e_peak_lc], g1_va_split[e_peak_lc]),
                                        "split_refit_g1": (dj_full[e_peak_g1], e_peak_g1, kl_full[e_peak_g1], g1_train_full[e_peak_g1], g1_va_split[e_peak_g1]),
                                        "oracle_stream_b": (dj_full[e_sb], e_sb, kl_full[e_sb], g1_train_full[e_sb], g1_sb_full[e_sb]),
                                        "oracle_best_full": (dj_full[e_best_full], e_best_full, kl_full[e_best_full], g1_train_full[e_best_full], g1_sb_full[e_best_full]),
                                    }
                                    for kl_name, kl_tgt in KL_TARGETS:
                                        ek = _select_epoch_kl(kl_full, kl_tgt)
                                        sel[kl_name] = (dj_full[ek], ek, kl_full[ek], g1_train_full[ek], g1_sb_full[ek])

                                    keys["size"].append(size_label)
                                    keys["transition_mode"].append(mode)
                                    keys["reward"].append(reward_label)
                                    keys["horizon"].append(h)
                                    keys["batch_size"].append(b)
                                    keys["adv_kind"].append(adv_name)
                                    keys["regime"].append(reg_name)
                                    keys["mdp_id"].append(cluster_id)

                                    delta_j_rows.append(np.array([sel[m][0] for m in METHODS], dtype=np.float64))
                                    chosen_epoch_rows.append(np.array([sel[m][1] for m in METHODS], dtype=np.int32))
                                    chosen_kl_rows.append(np.array([sel[m][2] for m in METHODS], dtype=np.float64))
                                    train_g1_rows.append(np.array([sel[m][3] for m in METHODS], dtype=np.float64))
                                    val_g1_rows.append(np.array([sel[m][4] for m in METHODS], dtype=np.float64))

    n_rows = len(delta_j_rows)
    arrays: dict[str, Any] = {
        "size": np.array(keys["size"]),
        "transition_mode": np.array(keys["transition_mode"]),
        "reward": np.array(keys["reward"]),
        "horizon": np.array(keys["horizon"], dtype=np.int32),
        "batch_size": np.array(keys["batch_size"], dtype=np.int32),
        "adv_kind": np.array(keys["adv_kind"]),
        "regime": np.array(keys["regime"]),
        "mdp_id": np.array(keys["mdp_id"], dtype=np.int64),
        "delta_j": np.vstack(delta_j_rows) if n_rows else np.empty((0, n_methods)),
        "chosen_epoch": np.vstack(chosen_epoch_rows) if n_rows else np.empty((0, n_methods), dtype=np.int32),
        "chosen_kl": np.vstack(chosen_kl_rows) if n_rows else np.empty((0, n_methods)),
        "train_g1": np.vstack(train_g1_rows) if n_rows else np.empty((0, n_methods)),
        "val_g1": np.vstack(val_g1_rows) if n_rows else np.empty((0, n_methods)),
        "methods": np.array(METHODS),
    }
    np.savez_compressed(output_dir / "trials.npz", **arrays)
    meta = {
        "seed": int(seed),
        "code_version": code_version,
        "n_rows": n_rows,
        "n_mdps": mdp_counter,
        "runtime_s": float(time.perf_counter() - t0),
        "config": {
            "sizes": [list(s) for s in config.sizes],
            "transition_modes": list(config.transition_modes),
            "couplings": list(config.couplings),
            "horizons": list(config.horizons),
            "batch_sizes": list(config.batch_sizes),
            "val_frac": config.val_frac,
            "max_epochs": config.max_epochs,
            "mdps_per_cell": config.mdps_per_cell,
            "gamma": config.gamma,
            "tau": config.tau,
        },
    }
    (output_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


# ---------------------------------------------------------------------------
# Aggregation & Report
# ---------------------------------------------------------------------------


def _pct(arr: np.ndarray, q: float) -> float:
    valid = arr[np.isfinite(arr)]
    return float(np.percentile(valid, q)) if valid.size else float("nan")


def _cluster_bootstrap_indices(clusters: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Return `(unique_clusters, weights)` where `weights` has shape `(n_boot + 1, n_clusters)`."""
    uniq, inv = np.unique(clusters, return_inverse=True)
    n_c = len(uniq)
    weights = np.ones((n_boot + 1, n_c), dtype=np.float64)
    if n_c > 1 and n_boot > 0:
        draws = rng.integers(0, n_c, size=(n_boot, n_c))
        for b in range(n_boot):
            weights[b + 1] = np.bincount(draws[b], minlength=n_c).astype(np.float64)
    return inv, weights


def summarize_split_stopping(
    input_dir: Path,
    output_dir: Path | None = None,
    *,
    n_boot: int = 500,
    seed: int = 0,
) -> dict[str, Any]:
    """Pool `seed_*/trials.npz` files, compute MDP-clustered bootstrap CIs, and write CSV + report."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir) if output_dir is not None else input_dir / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(input_dir.glob("seed_*/trials.npz"))
    if not paths:
        raise FileNotFoundError(f"No seed_*/trials.npz found under {input_dir}")

    loaded = [np.load(p, allow_pickle=False) for p in paths]
    str_keys = ("size", "transition_mode", "reward", "adv_kind", "regime")
    int_keys = ("horizon", "batch_size", "mdp_id")
    mat_keys = ("delta_j", "chosen_epoch", "chosen_kl", "train_g1", "val_g1")
    data: dict[str, np.ndarray] = {}
    for k in str_keys + int_keys:
        data[k] = np.concatenate([d[k] for d in loaded], axis=0)
    for k in mat_keys:
        data[k] = np.concatenate([d[k] for d in loaded], axis=0)

    n_rows = len(data["mdp_id"])
    rng = np.random.default_rng(int(seed) * 1009 + 17)
    m_idx = {m: i for i, m in enumerate(METHODS)}
    idx_e4 = m_idx["fixed_e4"]
    idx_e8 = m_idx["fixed_e8"]
    idx_e16 = m_idx["fixed_e16"]

    sizes = sorted(set(data["size"].tolist()))
    rewards = ["all"] + sorted(set(data["reward"].tolist()))
    horizons = sorted(set(data["horizon"].tolist()))
    batch_sizes = sorted(set(data["batch_size"].tolist()))
    adv_kinds = [a for a in ADV_NAMES if a in set(data["adv_kind"].tolist())]
    regimes = ["all"] + [r for r in REGIME_NAMES if r in set(data["regime"].tolist())]

    out_rows: list[dict[str, Any]] = []
    for size_ in sizes:
        for reward_ in rewards:
            for h in horizons:
                for b in batch_sizes:
                    for adv_ in adv_kinds:
                        for reg_ in regimes:
                            mask = (
                                (data["size"] == size_)
                                & (data["horizon"] == h)
                                & (data["batch_size"] == b)
                                & (data["adv_kind"] == adv_)
                            )
                            if reward_ != "all":
                                mask &= data["reward"] == reward_
                            if reg_ != "all":
                                mask &= data["regime"] == reg_
                            if not np.any(mask):
                                continue

                            dj = data["delta_j"][mask]  # (n, M)
                            ep = data["chosen_epoch"][mask].astype(np.float64)
                            kl = data["chosen_kl"][mask]
                            harm = (dj < -HARM_TOL).astype(np.float64)
                            clusters = data["mdp_id"][mask]
                            inv, w_c = _cluster_bootstrap_indices(clusters, n_boot, rng)
                            n_c = w_c.shape[1]

                            # Aggregate per cluster first for fast matrix bootstrap.
                            c_count = np.bincount(inv, minlength=n_c).astype(np.float64)
                            c_dj = np.zeros((n_c, len(METHODS)), dtype=np.float64)
                            c_harm = np.zeros((n_c, len(METHODS)), dtype=np.float64)
                            c_ep = np.zeros((n_c, len(METHODS)), dtype=np.float64)
                            c_kl = np.zeros((n_c, len(METHODS)), dtype=np.float64)
                            for m in range(len(METHODS)):
                                c_dj[:, m] = np.bincount(inv, weights=dj[:, m], minlength=n_c)
                                c_harm[:, m] = np.bincount(inv, weights=harm[:, m], minlength=n_c)
                                c_ep[:, m] = np.bincount(inv, weights=ep[:, m], minlength=n_c)
                                c_kl[:, m] = np.bincount(inv, weights=kl[:, m], minlength=n_c)

                            denom = (w_c @ c_count)[:, None]  # (B+1, 1)
                            mean_dj = (w_c @ c_dj) / denom
                            harm_rate = (w_c @ c_harm) / denom
                            mean_ep = (w_c @ c_ep) / denom
                            mean_kl = (w_c @ c_kl) / denom

                            row: dict[str, Any] = {
                                "size": size_,
                                "reward": reward_,
                                "horizon": int(h),
                                "batch_size": int(b),
                                "adv_kind": adv_,
                                "regime": reg_,
                                "n_obs": int(mask.sum()),
                                "n_clusters": int(n_c),
                            }
                            for i, m in enumerate(METHODS):
                                row[f"dj_{m}"] = float(mean_dj[0, i])
                                row[f"harm_{m}"] = float(harm_rate[0, i])
                                row[f"ep_{m}"] = float(mean_ep[0, i])
                                row[f"kl_{m}"] = float(mean_kl[0, i])

                                for ref_name, ref_i in (("e4", idx_e4), ("e8", idx_e8), ("e16", idx_e16)):
                                    diff = mean_dj[:, i] - mean_dj[:, ref_i]
                                    row[f"ddj_{m}_vs_{ref_name}"] = float(diff[0])
                                    row[f"ddj_{m}_vs_{ref_name}_lo"] = _pct(diff[1:], 2.5)
                                    row[f"ddj_{m}_vs_{ref_name}_hi"] = _pct(diff[1:], 97.5)
                                    rel = diff / np.maximum(np.abs(mean_dj[:, ref_i]), 1e-12)
                                    row[f"rel_{m}_vs_{ref_name}"] = float(rel[0])
                                    row[f"rel_{m}_vs_{ref_name}_lo"] = _pct(rel[1:], 2.5)
                                    row[f"rel_{m}_vs_{ref_name}_hi"] = _pct(rel[1:], 97.5)
                            out_rows.append(row)

    _write_csv(output_dir / "split_stopping_summary.csv", out_rows)
    report = render_split_stopping_report(out_rows, n_seeds=len(paths), n_rows=n_rows, n_boot=n_boot)
    (output_dir / "split_stopping_report.md").write_text(report)
    return {
        "n_seeds": len(paths),
        "n_rows": n_rows,
        "summary": out_rows,
        "report_path": str(output_dir / "split_stopping_report.md"),
    }


def render_split_stopping_report(
    rows: list[dict[str, Any]],
    *,
    n_seeds: int,
    n_rows: int,
    n_boot: int,
) -> str:
    sizes = sorted({r["size"] for r in rows})
    horizons = sorted({r["horizon"] for r in rows})
    batch_sizes = sorted({r["batch_size"] for r in rows})
    h0 = 32 if 32 in horizons else horizons[0]

    def _find(**kw: Any) -> dict[str, Any] | None:
        for r in rows:
            if all(r[k] == v for k, v in kw.items()):
                return r
        return None

    lines = [
        "# Stage 1 Feasibility Gate: Split-Batch Held-Out Early Stopping (Experiment G)",
        "",
        f"- Seeds pooled: **{n_seeds}**; rows: **{n_rows}**; bootstrap: {n_boot} resamples clustered by MDP.",
        "- All methods share the **same total trajectory budget `B`** (except `oracle_stream_b`, which uses an extra `B`-trajectory Stream B batch as an upper bound).",
        "- Split-batch methods hold out `25%` of trajectories for `G1_val` / `L_clip_val` monitoring; `split_refit_g1` applies the split-chosen epoch `e*` on the full batch `B`.",
        "- Values are mean exact `Delta J` (occupancy-normalized) and harmful-update rate `P(Delta J < 0)`. `*` marks a 95% CI vs the reference that excludes zero.",
        "",
        f"## 1. Pre-specified Gate Summary (rewards pooled, `H = {h0}`, `gae95_e2` & `gae95_e8`)",
        "",
        "| Size | B | Adv | Method | Aggressive `Delta J` (vs `fixed_e8` / `fixed_e16`) | Agg. harm | Nominal `Delta J` (vs `fixed_e4`) | Pooled `Delta J` vs best `kl_*` | Gate? |",
        "|---|---:|---|---|---|---:|---|---|---|",
    ]

    for size_ in sizes:
        for b in batch_sizes:
            for adv_ in ("gae95_e2", "gae95_e8"):
                r_agg = _find(size=size_, reward="all", horizon=h0, batch_size=b, adv_kind=adv_, regime="aggressive")
                r_nom = _find(size=size_, reward="all", horizon=h0, batch_size=b, adv_kind=adv_, regime="nominal")
                r_all = _find(size=size_, reward="all", horizon=h0, batch_size=b, adv_kind=adv_, regime="all")
                if r_agg is None or r_nom is None or r_all is None:
                    continue
                best_kl = max(KL_METHODS, key=lambda km: r_all[f"dj_{km}"])
                best_kl_dj = r_all[f"dj_{best_kl}"]
                for m in SPLIT_METHODS:
                    sig_e8 = r_agg[f"ddj_{m}_vs_e8_lo"] > 0.0
                    sig_e16 = r_agg[f"ddj_{m}_vs_e16_lo"] > 0.0
                    harm_ok = r_agg[f"harm_{m}"] <= r_agg["harm_fixed_e8"] and r_agg[f"harm_{m}"] <= r_agg["harm_fixed_e16"]
                    nom_ok = r_nom[f"rel_{m}_vs_e4"] >= -0.05
                    kl_ok = r_all[f"dj_{m}"] >= best_kl_dj - 1e-12
                    passed = sig_e8 and sig_e16 and harm_ok and nom_ok and kl_ok
                    s8 = "*" if (r_agg[f"ddj_{m}_vs_e8_lo"] > 0.0 or r_agg[f"ddj_{m}_vs_e8_hi"] < 0.0) else ""
                    s16 = "*" if (r_agg[f"ddj_{m}_vs_e16_lo"] > 0.0 or r_agg[f"ddj_{m}_vs_e16_hi"] < 0.0) else ""
                    s4 = "*" if (r_nom[f"ddj_{m}_vs_e4_lo"] > 0.0 or r_nom[f"ddj_{m}_vs_e4_hi"] < 0.0) else ""
                    lines.append(
                        f"| {size_} | {b} | `{adv_}` | `{m}` | "
                        f"{r_agg[f'dj_{m}']:+.5f} ({100 * r_agg[f'rel_{m}_vs_e8']:+.1f}%{s8} / {100 * r_agg[f'rel_{m}_vs_e16']:+.1f}%{s16}) | "
                        f"{100 * r_agg[f'harm_{m}']:.1f}% | "
                        f"{r_nom[f'dj_{m}']:+.5f} ({100 * r_nom[f'rel_{m}_vs_e4']:+.1f}%{s4}) | "
                        f"{r_all[f'dj_{m}']:+.5f} vs `{best_kl}` {best_kl_dj:+.5f} | "
                        f"{'PASS' if passed else 'no'} |"
                    )

    for reg_ in ("aggressive", "nominal"):
        lines.extend([
            "",
            f"## 2. Full Method Comparison — `{reg_}` regime (rewards pooled, `H = {h0}`)",
            "",
            "| Size | B | Adv | `fixed_e4` | `fixed_e8` | `fixed_e16` | `kl_0015` | `kl_003` | `kl_005` | `split_peak_g1` | `split_early_g1` | `split_peak_lclip` | `split_refit_g1` | `oracle_stream_b` | `oracle_best_full` |",
            "|---|---:|---|" + "---:|" * len(METHODS),
        ])
        for size_ in sizes:
            for b in batch_sizes:
                for adv_ in ADV_NAMES:
                    r = _find(size=size_, reward="all", horizon=h0, batch_size=b, adv_kind=adv_, regime=reg_)
                    if r is None:
                        continue
                    vals = " | ".join(
                        f"{r[f'dj_{m}']:+.5f} (e={r[f'ep_{m}']:.1f}, h={100 * r[f'harm_{m}']:.0f}%)"
                        for m in METHODS
                    )
                    lines.append(f"| {size_} | {b} | `{adv_}` | {vals} |")

    lines.extend([
        "",
        f"## 3. Breakdown by Reward Coupling (`additive` vs `coupled`, `aggressive` regime, `H = {h0}`)",
        "",
        "| Size | Reward | B | Adv | `fixed_e4` | `fixed_e8` | `fixed_e16` | `kl_003` | `split_peak_g1` | `split_peak_lclip` | `split_refit_g1` | `oracle_stream_b` |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    sub_methods = ("fixed_e4", "fixed_e8", "fixed_e16", "kl_003", "split_peak_g1", "split_peak_lclip", "split_refit_g1", "oracle_stream_b")
    for size_ in sizes:
        for rew_ in ("additive", "coupled"):
            for b in batch_sizes:
                for adv_ in ("gae95_e0", "gae95_e2", "gae95_e8", "mc"):
                    r = _find(size=size_, reward=rew_, horizon=h0, batch_size=b, adv_kind=adv_, regime="aggressive")
                    if r is None:
                        continue
                    vals = " | ".join(f"{r[f'dj_{m}']:+.5f}" for m in sub_methods)
                    lines.append(f"| {size_} | {rew_} | {b} | `{adv_}` | {vals} |")

    return "\n".join(lines) + "\n"


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (f"{v:.8g}" if isinstance(v, float) else v) for k, v in r.items()})


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1 feasibility gate: split-batch held-out PPO early stopping.")
    sub = p.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run", help="Sweep for one seed (one job-array task).")
    p_run.add_argument("--output", type=Path, required=True, help="Run directory; writes into <output>/seed_<seed>.")
    p_run.add_argument("--seed", type=int, required=True)
    p_run.add_argument("--preset", choices=sorted(PRESETS), default="full")
    p_run.add_argument("--code-version", type=str, default="")
    p_agg = sub.add_parser("aggregate", help="Pool seed_* outputs into a summary table and a report.")
    p_agg.add_argument("--input", type=Path, required=True)
    p_agg.add_argument("--output", type=Path, default=None)
    p_agg.add_argument("--bootstrap", type=int, default=500)
    p_agg.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.command == "run":
        out = args.output / f"seed_{args.seed}"
        meta = run_split_stopping(out, seed=args.seed, config=PRESETS[args.preset], code_version=args.code_version)
        print(f"Wrote {meta['n_rows']} rows to {out} in {meta['runtime_s']:.1f}s")
    else:
        out = args.output if args.output is not None else args.input / "analysis"
        res = summarize_split_stopping(args.input, out, n_boot=args.bootstrap, seed=args.seed)
        print(f"Pooled {res['n_seeds']} seeds ({res['n_rows']} rows) into {res['report_path']}")


if __name__ == "__main__":
    main()
