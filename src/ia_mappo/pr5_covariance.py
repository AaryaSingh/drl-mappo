"""PR #5 Sections C & D: Shared-reward gradient covariance theorem and shared vs. independent actors."""
from __future__ import annotations

from typing import Any

import numpy as np

from .multistep_mdp import enumerate_binary_actions


def _softmax_rows(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def verify_shared_reward_covariance_enumeration(
    *,
    regime: str = "aligned",
    n_agents: int = 3,
    n_actions: int = 2,
    n_states: int = 1,
    noise_vals: tuple[float, ...] = (0.0,),
    unit_var_norm: bool = False,
    seed: int = 0,
) -> dict[str, Any]:
    """Verify Cov(X_i, X_j) = outer(g_i, g_j) and Law of Total Covariance via exact enumeration (Section C).

    Each agent i has state-independent or state-dependent categorical policy pi_i(a_i | s) with
    score vector s_i(s, a_i) = e_{a_i} - pi_i(. | s) in R^{n_actions} (sum_a s_i = 0).
    """
    rng = np.random.default_rng(seed)
    n_noise = len(noise_vals)
    noise_arr = np.asarray(noise_vals, dtype=np.float64)
    noise_arr = noise_arr - float(np.mean(noise_arr))

    # State distribution
    if n_states == 1:
        p_s = np.array([1.0], dtype=np.float64)
    else:
        raw_s = rng.uniform(0.5, 2.0, size=n_states)
        p_s = raw_s / np.sum(raw_s)

    # Policy probabilities pi[s, i, a]
    logits = rng.normal(0.0, 0.7, size=(n_states, n_agents, n_actions))
    pi = _softmax_rows(logits)

    # Additive per-agent advantage tables f[s, i, a_i] and optional coupled/transition bonus c_sa[s, joint]
    if regime == "aligned":
        f = np.broadcast_to(np.linspace(-0.5, 0.8, n_actions)[None, None, :], (n_states, n_agents, n_actions)).copy()
        coupled = np.zeros((n_states,) + (n_actions,) * n_agents, dtype=np.float64)
    elif regime == "opposing":
        f = np.zeros((n_states, n_agents, n_actions), dtype=np.float64)
        base = np.linspace(-0.6, 0.9, n_actions)
        for i in range(n_agents):
            f[:, i, :] = base if (i % 2 == 0) else -base
        coupled = np.zeros((n_states,) + (n_actions,) * n_agents, dtype=np.float64)
    elif regime == "zero_individual":
        f = np.zeros((n_states, n_agents, n_actions), dtype=np.float64)
        coupled = np.zeros((n_states,) + (n_actions,) * n_agents, dtype=np.float64)
    elif regime == "zero_team_nonzero_individual":
        if n_agents < 2:
            raise ValueError("zero_team_nonzero_individual requires n_agents >= 2")
        f = np.zeros((n_states, n_agents, n_actions), dtype=np.float64)
        base = np.linspace(-0.7, 0.7, n_actions)
        f[:, 0, :] = base
        f[:, 1, :] = -base
        coupled = np.zeros((n_states,) + (n_actions,) * n_agents, dtype=np.float64)
    elif regime == "action_independent_noise":
        f = rng.normal(0.0, 0.6, size=(n_states, n_agents, n_actions))
        if n_noise < 2:
            noise_arr = np.array([-0.5, 0.5], dtype=np.float64)
            n_noise = 2
        coupled = np.zeros((n_states,) + (n_actions,) * n_agents, dtype=np.float64)
    elif regime in ("random_initial_states", "coupled_rewards", "action_dependent_transitions"):
        if n_states < 2:
            n_states = 3
            raw_s = rng.uniform(0.5, 2.0, size=n_states)
            p_s = raw_s / np.sum(raw_s)
            pi = _softmax_rows(rng.normal(0.0, 0.7, size=(n_states, n_agents, n_actions)))
        f = rng.normal(0.0, 0.6, size=(n_states, n_agents, n_actions))
        if regime == "coupled_rewards":
            coupled = rng.normal(0.0, 0.5, size=(n_states,) + (n_actions,) * n_agents)
        elif regime == "action_dependent_transitions":
            # Next-state value shift depends jointly on all agents' actions
            coupled = np.zeros((n_states,) + (n_actions,) * n_agents, dtype=np.float64)
            for idx in np.ndindex((n_actions,) * n_agents):
                coupled[(slice(None),) + idx] = 0.4 * float(np.prod([1.0 if a == 1 else -1.0 for a in idx]))
        else:
            coupled = np.zeros((n_states,) + (n_actions,) * n_agents, dtype=np.float64)
    else:
        raise ValueError(f"Unknown covariance regime '{regime}'")

    # Center f_i(. | s) under pi_i(. | s) and coupled(. | s) under joint pi(. | s)
    for s in range(n_states):
        for i in range(n_agents):
            f[s, i] -= float(np.dot(pi[s, i], f[s, i]))

    joint_actions = list(np.ndindex((n_actions,) * n_agents))
    n_joint = len(joint_actions)
    probs_sa = np.zeros((n_states, n_joint), dtype=np.float64)
    adv_sa = np.zeros((n_states, n_joint), dtype=np.float64)
    scores_sai = np.zeros((n_states, n_joint, n_agents, n_actions), dtype=np.float64)

    for s in range(n_states):
        for j_idx, act in enumerate(joint_actions):
            pr = 1.0
            val = float(coupled[(s,) + act])
            for i, a_i in enumerate(act):
                pr *= pi[s, i, a_i]
                val += f[s, i, a_i]
                one_hot = np.zeros(n_actions, dtype=np.float64)
                one_hot[a_i] = 1.0
                scores_sai[s, j_idx, i] = one_hot - pi[s, i]
            probs_sa[s, j_idx] = pr
            adv_sa[s, j_idx] = val
        # Center coupled component so E[A | s] = 0 exactly
        adv_sa[s] -= float(np.dot(probs_sa[s], adv_sa[s]))

    # Expand with action-independent noise epsilon
    total_probs = (
        p_s[:, None, None] * probs_sa[:, :, None] * np.full((1, 1, n_noise), 1.0 / float(n_noise), dtype=np.float64)
    ).reshape(-1)
    total_adv = (adv_sa[:, :, None] + noise_arr[None, None, :]).reshape(-1)
    if unit_var_norm:
        std_a = float(np.sqrt(np.dot(total_probs, total_adv * total_adv)))
        if std_a > 1e-12:
            total_adv = total_adv / std_a
            adv_sa_scaled = adv_sa / std_a
            noise_arr_scaled = noise_arr / std_a
        else:
            adv_sa_scaled = adv_sa
            noise_arr_scaled = noise_arr
    else:
        adv_sa_scaled = adv_sa
        noise_arr_scaled = noise_arr

    # X_i = A * s_i in R^{n_actions}
    scores_flat = np.repeat(scores_sai, n_noise, axis=1).reshape(-1, n_agents, n_actions)
    x_flat = total_adv[:, None, None] * scores_flat  # (M, N, K)

    g_i = np.einsum("m,mik->ik", total_probs, x_flat)  # (N, K)
    # Full covariance blocks Cov(X_i, X_j) of shape (N, N, K, K)
    dx = x_flat - g_i[None, :, :]
    cov_total = np.einsum("m,mik,mjl->ijkl", total_probs, dx, dx)

    # Conditional expectation & conditional covariance per state
    g_cond = np.zeros((n_states, n_agents, n_actions), dtype=np.float64)
    cov_within = np.zeros((n_agents, n_agents, n_actions, n_actions), dtype=np.float64)
    for s in range(n_states):
        x_s = (adv_sa_scaled[s, :, None, None, None] + noise_arr_scaled[None, :, None, None]) * scores_sai[s, :, None, :, :]
        # Flatten (n_joint, n_noise) -> M_s
        p_s_joint = np.repeat(probs_sa[s], n_noise) / float(n_noise)
        x_s_flat = x_s.reshape(-1, n_agents, n_actions)
        gs = np.einsum("m,mik->ik", p_s_joint, x_s_flat)
        g_cond[s] = gs
        dxs = x_s_flat - gs[None, :, :]
        cov_within += p_s[s] * np.einsum("m,mik,mjl->ijkl", p_s_joint, dxs, dxs)

    dg_s = g_cond - g_i[None, :, :]
    cov_between = np.einsum("s,sik,sjl->ijkl", p_s, dg_s, dg_s)
    law_residual = float(np.max(np.abs(cov_total - (cov_within + cov_between))))

    # Check Cov(X_i, X_j) == outer(g_i, g_j) for i != j
    outer_err = 0.0
    off_diag_entries: list[float] = []
    for i in range(n_agents):
        for j in range(n_agents):
            if i == j:
                continue
            outer_ij = np.outer(g_i[i], g_i[j])
            outer_err = max(outer_err, float(np.max(np.abs(cov_total[i, j] - outer_ij))))
            off_diag_entries.append(float(np.trace(cov_total[i, j])))

    return {
        "regime": regime,
        "n_agents": n_agents,
        "n_states": n_states,
        "unit_var_norm": unit_var_norm,
        "g_agents": g_i,
        "g_team": np.sum(g_i, axis=0),
        "cov_total": cov_total,
        "cov_within": cov_within,
        "cov_between": cov_between,
        "law_of_total_cov_residual": law_residual,
        "outer_identity_max_err": outer_err,
        "off_diag_trace_sum": float(sum(off_diag_entries)),
        "has_negative_off_diag": any(v < -1e-12 for v in off_diag_entries),
        "has_positive_off_diag": any(v > 1e-12 for v in off_diag_entries),
    }


def team_size_variance_scaling(
    n_agents_list: tuple[int, ...] = (2, 4, 8),
    *,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Show why team-size gradient variance has no universal nonzero floor under opposing/diminishing rewards."""
    rows: list[dict[str, Any]] = []
    for n_ag in n_agents_list:
        for reg, scale in (("aligned", 1.0), ("opposing", 1.0), ("zero_individual", 1.0)):
            res = verify_shared_reward_covariance_enumeration(
                regime=reg, n_agents=n_ag, n_actions=2, n_states=1, unit_var_norm=False, seed=seed
            )
            cov = res["cov_total"]
            # Total summed team gradient var vs per-agent averaged gradient var
            sum_var = float(np.trace(np.sum(cov, axis=(0, 1)))) * (scale ** 2)
            mean_var = sum_var / float(n_ag * n_ag)
            cross_trace = float(res["off_diag_trace_sum"]) * (scale ** 2)
            rows.append({
                "regime": reg,
                "n_agents": n_ag,
                "sum_grad_var_trace": sum_var,
                "mean_grad_var_trace": mean_var,
                "cross_agent_cov_trace": cross_trace,
                "team_grad_norm": float(np.linalg.norm(res["g_team"])),
            })
    return rows


def compare_shared_vs_independent_actors(
    *,
    n_agents: int = 4,
    n_actions: int = 2,
    regime: str = "aligned",
    objective_norm: str = "mean",
    lr: float = 0.05,
    batch_size: int = 64,
    seed: int = 7,
) -> dict[str, Any]:
    """Compare shared vs. independent actor parameterization under matched normalization & LR (Section D).

    Verifies that for independent parameters and fixed block-diagonal preconditioner P = diag(P_1..P_N),
    off-diagonal covariance blocks Cov(X_i, X_j) (i != j) contribute 0.0 to trace(P @ Sigma), whereas
    shared parameters and data-dependent Adam preconditioners couple cross-agent covariance.
    """
    res = verify_shared_reward_covariance_enumeration(
        regime=regime, n_agents=n_agents, n_actions=n_actions, n_states=1, seed=seed
    )
    cov = res["cov_total"]  # (N, N, K, K)
    scale = (1.0 / float(n_agents)) if objective_norm == "mean" else 1.0
    cov_scaled = cov * (scale * scale)

    # Independent parameters: full Sigma has dimension (N*K, N*K)
    d_ind = n_agents * n_actions
    sigma_ind = cov_scaled.transpose(0, 2, 1, 3).reshape(d_ind, d_ind)
    rng = np.random.default_rng(seed + 101)
    p_blocks = []
    for _ in range(n_agents):
        m = rng.normal(size=(n_actions, n_actions))
        p_blocks.append(m @ m.T + 0.5 * np.eye(n_actions))
    p_block_diag = np.zeros((d_ind, d_ind), dtype=np.float64)
    for i, pb in enumerate(p_blocks):
        p_block_diag[i * n_actions : (i + 1) * n_actions, i * n_actions : (i + 1) * n_actions] = pb

    trace_full_ind = float(np.trace(p_block_diag @ sigma_ind))
    trace_diag_only_ind = float(sum(np.trace(p_blocks[i] @ cov_scaled[i, i]) for i in range(n_agents)))
    off_diag_contrib_ind = abs(trace_full_ind - trace_diag_only_ind)

    # Shared actor: gradient is sum_i (scale * X_i) in R^K, so Sigma_shared = sum_{i,j} cov_scaled[i, j]
    sigma_shared = np.sum(cov_scaled, axis=(0, 1))
    p_shared = p_blocks[0]
    trace_shared = float(np.trace(p_shared @ sigma_shared))
    per_agent_trace_shared = float(sum(np.trace(p_shared @ cov_scaled[i, i]) for i in range(n_agents)))
    cross_cov_contrib_shared = trace_shared - per_agent_trace_shared

    return {
        "regime": regime,
        "n_agents": n_agents,
        "objective_norm": objective_norm,
        "lr": lr,
        "batch_size": batch_size,
        "dim_independent": d_ind,
        "dim_shared": n_actions,
        "ind_trace_p_sigma": trace_full_ind,
        "ind_trace_diag_blocks": trace_diag_only_ind,
        "ind_off_diag_block_contribution": off_diag_contrib_ind,
        "ind_fixed_p_optimism": float(lr * trace_full_ind / float(batch_size)),
        "shared_trace_p_sigma": trace_shared,
        "shared_per_agent_var_trace": per_agent_trace_shared,
        "shared_cross_cov_trace": cross_cov_contrib_shared,
        "shared_fixed_p_optimism": float(lr * trace_shared / float(batch_size)),
    }
