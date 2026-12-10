"""PR #5 Sections A & B: Exact population-surrogate ceiling and KL/importance-ratio diagnostics."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .multistep_mdp import (
    CooperativeMDP,
    ExactPolicyEvaluation,
    enumerate_binary_actions,
    evaluate_policy_exact,
    joint_action_probs,
)


def sample_ratio_diagnostics(
    ratios: np.ndarray,
    *,
    clip_eps: float = 0.2,
    eps: float = 1e-12,
) -> dict[str, float]:
    """Compute forward KL, reverse KL, chi^2(q||p), ESS, dispersion, and clip fraction from old-policy ratios r = q/p."""
    r = np.asarray(ratios, dtype=np.float64)
    if r.size == 0:
        raise ValueError("ratios must be non-empty")
    support_violation = np.any(~np.isfinite(r) | (r < 0.0))
    n_zero_q = int(np.sum(r <= eps))
    r_safe = np.maximum(r, eps)

    # Under p-sampling: E_p[(r - 1) - log(r)] = KL(p || q), E_p[r log(r) - r + 1] = KL(q || p), E_p[(r - 1)^2] = chi^2(q || p)
    fwd_contrib = (r_safe - 1.0) - np.log(r_safe)
    rev_contrib = r_safe * np.log(r_safe) - r_safe + 1.0
    chi2_contrib = (r_safe - 1.0) ** 2

    mean_r = float(np.mean(r))
    mean_r2 = float(np.mean(r * r))
    ess_frac = float((mean_r * mean_r) / mean_r2) if mean_r2 > eps else 0.0
    return {
        "forward_kl_p_q": float(np.mean(fwd_contrib)),
        "reverse_kl_q_p": float(np.mean(rev_contrib)),
        "chi2_q_p": float(np.mean(chi2_contrib)),
        "ratio_mean": mean_r,
        "ratio_std": float(np.std(r, ddof=1)) if r.size >= 2 else 0.0,
        "max_ratio": float(np.max(r)),
        "ess_fraction": ess_frac,
        "clip_fraction": float(np.mean(np.abs(r - 1.0) > clip_eps)),
        "n_zero_q": n_zero_q,
        "support_violation": float(support_violation),
    }


def categorical_kl_and_chi2_exact(
    p_old: np.ndarray,
    q_cand: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    eps: float = 1e-12,
) -> dict[str, float]:
    """Compute exact categorical KL(p||q), KL(q||p), and chi^2(q||p) with explicit support-violation tracking."""
    p = np.asarray(p_old, dtype=np.float64)
    q = np.asarray(q_cand, dtype=np.float64)
    if p.shape != q.shape or p.ndim < 2:
        raise ValueError(f"Expected matching >=2D categorical arrays, got {p.shape} vs {q.shape}")
    p = p / np.maximum(np.sum(p, axis=-1, keepdims=True), eps)
    q = q / np.maximum(np.sum(q, axis=-1, keepdims=True), eps)

    q_pos_p_zero = bool(np.any((q > eps) & (p <= eps)))
    p_pos_q_zero = bool(np.any((p > eps) & (q <= eps)))

    p_s = np.maximum(p, eps)
    q_s = np.maximum(q, eps)
    kl_pq = np.sum(np.where(p > eps, p * (np.log(p_s) - np.log(q_s)), 0.0), axis=-1)
    kl_qp = np.sum(np.where(q > eps, q * (np.log(q_s) - np.log(p_s)), 0.0), axis=-1)
    chi2_qp = np.sum(np.where(p > eps, (q * q) / p_s, 0.0), axis=-1) - 1.0
    chi2_qp = np.maximum(0.0, chi2_qp)

    if weights is None:
        w = np.ones(kl_pq.shape, dtype=np.float64) / float(kl_pq.size)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / np.maximum(np.sum(w), eps)

    return {
        "kl_p_q": float(np.sum(w * kl_pq)),
        "kl_q_p": float(np.sum(w * kl_qp)),
        "chi2_q_p": float(np.sum(w * chi2_qp)),
        "q_pos_p_zero": float(q_pos_p_zero),
        "p_pos_q_zero": float(p_pos_q_zero),
    }


def assert_identical_advantage_scaling(
    adv_train: np.ndarray,
    adv_val: np.ndarray,
    scale_train: tuple[float, float],
    scale_val: tuple[float, float],
    *,
    atol: float = 1e-12,
) -> None:
    """Enforce identical advantage scaling across training and validation so optimism is never confounded."""
    if abs(scale_train[0] - scale_val[0]) > atol or abs(scale_train[1] - scale_val[1]) > atol:
        raise ValueError(
            f"Validation advantages must use identical scaling to training: "
            f"train={scale_train}, val={scale_val}"
        )
    if adv_train.size == 0 or adv_val.size == 0:
        raise ValueError("Advantage arrays must be non-empty")


@dataclass(frozen=True)
class CeilingEvaluation:
    """Section A population-surrogate ceiling evaluation and 4-way error decomposition."""

    rows: list[dict[str, Any]]
    selections: dict[str, int]
    regrets: dict[str, float]


def _exact_first_order_surrogate(
    mdp: CooperativeMDP,
    eval_old: ExactPolicyEvaluation,
    p_old: np.ndarray,
    p_cand: np.ndarray,
    adv_sa: np.ndarray,
) -> float:
    """Compute exact population first-order surrogate sum_t gamma^t E_{d_old_t}[A(s,a) sum_i (q_i/p_i - 1)]."""
    bits = mdp.action_bits
    p_joint = joint_action_probs(p_old, bits)  # (S, K)
    p_e = np.clip(p_old, 1e-12, 1.0 - 1e-12)
    q_e = np.clip(p_cand, 1e-12, 1.0 - 1e-12)
    b = bits[None, :, :]
    u_sum = np.sum(
        np.where(b == 1, q_e[:, None, :], 1.0 - q_e[:, None, :])
        / np.where(b == 1, p_e[:, None, :], 1.0 - p_e[:, None, :])
        - 1.0,
        axis=-1,
    )  # (S, K)
    return float(np.sum(eval_old.d[:, :, None] * p_joint[None, :, :] * adv_sa * u_sum[None, :, :]))


def _exact_joint_surrogate(
    mdp: CooperativeMDP,
    eval_old: ExactPolicyEvaluation,
    p_old: np.ndarray,
    p_cand: np.ndarray,
) -> float:
    """Compute exact joint population surrogate G* = sum_t gamma^t E_{d_old_t}[(q/p - 1) A_old]."""
    p_joint = joint_action_probs(p_old, mdp.action_bits)
    q_joint = joint_action_probs(p_cand, mdp.action_bits)
    return float(np.sum(eval_old.d[:, :, None] * (q_joint - p_joint)[None, :, :] * eval_old.adv))


def _batch_first_order_surrogate(
    mdp: CooperativeMDP,
    traj_states: np.ndarray,
    traj_actions: np.ndarray,
    traj_adv: np.ndarray,
    p_old: np.ndarray,
    p_cand: np.ndarray,
) -> float:
    """Estimate first-order surrogate on finite trajectories with identical discounting/return scaling."""
    b_size, horizon = traj_states.shape
    discounts = np.power(mdp.gamma, np.arange(horizon, dtype=np.float64))[None, :]
    u_sum = np.zeros((b_size, horizon), dtype=np.float64)
    for t in range(horizon):
        st = traj_states[:, t]
        for i in range(mdp.n_agents):
            a_i = traj_actions[:, t, i]
            pi = np.where(a_i == 1, p_old[st, i], 1.0 - p_old[st, i])
            qi = np.where(a_i == 1, p_cand[st, i], 1.0 - p_cand[st, i])
            u_sum[:, t] += qi / np.maximum(pi, 1e-12) - 1.0
    return float(np.mean(np.sum(discounts * traj_adv * u_sum, axis=1)))


def evaluate_population_surrogate_ceiling(
    mdp: CooperativeMDP,
    p_old: np.ndarray,
    candidates: list[np.ndarray],
    *,
    v_frozen: np.ndarray | None = None,
    train_trajs: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    val_trajs: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    adv_scale: tuple[float, float] = (0.0, 1.0),
) -> CeilingEvaluation:
    """Compare candidate selection across exact return, population surrogates, and finite batches (Section A).

    Decomposes `g1_train - delta_j` into:
      1. `finite_sample_optimism = g1_train - g1_frozen_pop`
      2. `advantage_approx_error = g1_frozen_pop - g1_exact_pop`
      3. `joint_surrogate_error = g1_exact_pop - g_joint_pop`
      4. `state_visitation_shift = g_joint_pop - delta_j`
    """
    eval_old = evaluate_policy_exact(mdp, p_old)
    adv_exact = eval_old.adv

    v_fr = eval_old.v if v_frozen is None else np.asarray(v_frozen, dtype=np.float64)
    adv_frozen = np.zeros_like(adv_exact)
    for t in range(mdp.horizon):
        cont = mdp.transitions @ v_fr[t + 1]  # (S, K)
        adv_frozen[t] = mdp.rewards + mdp.gamma * cont - v_fr[t, :, None]

    scale_shift, scale_div = float(adv_scale[0]), float(adv_scale[1])
    if abs(scale_div) <= 1e-12:
        raise ValueError("adv_scale[1] must be nonzero")

    rows: list[dict[str, Any]] = []
    for k, p_cand in enumerate(candidates):
        eval_cand = evaluate_policy_exact(mdp, p_cand)
        delta_j = float(eval_cand.j - eval_old.j)
        g1_exact_pop = _exact_first_order_surrogate(mdp, eval_old, p_old, p_cand, adv_exact)
        g1_frozen_pop = _exact_first_order_surrogate(mdp, eval_old, p_old, p_cand, adv_frozen)
        g_joint_pop = _exact_joint_surrogate(mdp, eval_old, p_old, p_cand)

        if train_trajs is not None:
            tr_s, tr_a, tr_adv = train_trajs
            g1_train = _batch_first_order_surrogate(mdp, tr_s, tr_a, (tr_adv - scale_shift) / scale_div, p_old, p_cand)
        else:
            g1_train = g1_frozen_pop

        if val_trajs is not None:
            va_s, va_a, va_adv = val_trajs
            assert_identical_advantage_scaling(
                train_trajs[2] if train_trajs is not None else va_adv,
                va_adv,
                adv_scale,
                adv_scale,
            )
            g1_val = _batch_first_order_surrogate(mdp, va_s, va_a, (va_adv - scale_shift) / scale_div, p_old, p_cand)
        else:
            g1_val = g1_frozen_pop

        fin_opt = g1_train - g1_frozen_pop
        adv_err = g1_frozen_pop - g1_exact_pop
        joint_err = g1_exact_pop - g_joint_pop
        shift_err = g_joint_pop - delta_j

        rows.append({
            "candidate": k,
            "delta_j": delta_j,
            "g1_exact_pop": g1_exact_pop,
            "g1_frozen_pop": g1_frozen_pop,
            "g_joint_pop": g_joint_pop,
            "g1_train": g1_train,
            "g1_val": g1_val,
            "finite_sample_optimism": fin_opt,
            "advantage_approx_error": adv_err,
            "joint_surrogate_error": joint_err,
            "state_visitation_shift": shift_err,
            "total_train_error": g1_train - delta_j,
        })

    criteria = ("delta_j", "g1_exact_pop", "g1_frozen_pop", "g_joint_pop", "g1_val", "g1_train")
    oracle_dj = max(r["delta_j"] for r in rows)
    selections = {c: int(max(rows, key=lambda r: r[c])["candidate"]) for c in criteria}
    regrets = {c: float(oracle_dj - rows[selections[c]]["delta_j"]) for c in criteria}
    return CeilingEvaluation(rows=rows, selections=selections, regrets=regrets)
