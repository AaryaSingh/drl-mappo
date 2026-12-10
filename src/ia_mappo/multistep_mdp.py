"""Exact multi-step finite-state cooperative MDP and decomposition (PR #4.1 Experiment A)."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import combinations
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .analysis.data import write_csv


@dataclass(frozen=True)
class CooperativeMDP:
    """Finite-state, finite-horizon cooperative MDP with binary actions a in {0, 1}^N."""

    n_agents: int
    n_states: int
    horizon: int
    gamma: float
    rho0: np.ndarray          # (S,)
    rewards: np.ndarray       # (S, K) where K = 2^N
    transitions: np.ndarray   # (S, K, S')
    action_bits: np.ndarray   # (K, N) in {0, 1}
    transition_dependence: float
    reward_coupling: float
    triple_coupling: float

    @property
    def n_joint_actions(self) -> int:
        return int(self.action_bits.shape[0])


@dataclass(frozen=True)
class ExactPolicyEvaluation:
    """Exact DP value functions, advantages, and discounted state occupancy."""

    v: np.ndarray   # (H + 1, S)
    q: np.ndarray   # (H, S, K)
    adv: np.ndarray # (H, S, K)
    d: np.ndarray   # (H, S) where d[t, s] = gamma^t P^pi(s_t = s)
    j: float
    z_norm: float   # sum_{t,s} d[t, s] = sum_{t=0}^{H-1} gamma^t


def enumerate_binary_actions(n_agents: int) -> np.ndarray:
    """Return all 2^N joint binary actions as an int array of shape (2^N, N)."""
    k = 1 << n_agents
    idx = np.arange(k, dtype=np.int64)[:, None]
    shifts = np.arange(n_agents - 1, -1, -1, dtype=np.int64)[None, :]
    return ((idx >> shifts) & 1).astype(np.int64)


def make_cooperative_mdp(
    n_agents: int,
    n_states: int,
    horizon: int,
    gamma: float,
    transition_dependence: float,
    reward_coupling: float,
    triple_coupling: float,
    rng: np.random.Generator,
    transition_mode: str = "random_softmax",
) -> CooperativeMDP:
    """Construct a parametric cooperative MDP separating reward coupling and transition shift."""
    if n_agents < 2 or n_agents > 8:
        raise ValueError("Exact DP supports 2 <= n_agents <= 8")
    if n_states < 2 or horizon < 1:
        raise ValueError("Require n_states >= 2 and horizon >= 1")
    if not (0.0 <= transition_dependence <= 1.0):
        raise ValueError("transition_dependence must lie in [0, 1]")
    if transition_mode not in ("random_softmax", "directional_chain"):
        raise ValueError(f"Unknown transition_mode: {transition_mode}")

    bits = enumerate_binary_actions(n_agents)
    spins = 2.0 * bits.astype(np.float64) - 1.0  # (K, N)
    n_joint = bits.shape[0]

    # Initial distribution rho0
    if transition_mode == "directional_chain":
        # Start predominantly in mid/low state s=0 or s=1 so climbing states over H steps drives return
        raw_rho = np.zeros(n_states, dtype=np.float64)
        raw_rho[0] = 0.7
        raw_rho[min(1, n_states - 1)] = 0.3
        state_vals = np.linspace(-1.5, 1.5, n_states, dtype=np.float64)
    else:
        raw_rho = rng.dirichlet(np.full(n_states, 2.0, dtype=np.float64))
        state_vals = np.linspace(-1.0, 1.0, n_states, dtype=np.float64) + rng.normal(0.0, 0.2, size=n_states)

    edges = [(i, i + 1) for i in range(n_agents - 1)]
    triples = [(i, i + 1, i + 2) for i in range(n_agents - 2)]
    rewards = np.zeros((n_states, n_joint), dtype=np.float64)
    r_action_scale = 0.4 if transition_mode == "directional_chain" else 1.0
    for s in range(n_states):
        r_s = np.full(n_joint, state_vals[s], dtype=np.float64)
        w1 = r_action_scale * rng.choice([-1.0, 1.0], size=n_agents) / math.sqrt(float(n_agents))
        r_s += spins @ w1
        if edges and reward_coupling > 0.0:
            w2 = rng.choice([-1.0, 1.0], size=len(edges)) * (reward_coupling / math.sqrt(float(len(edges))))
            for idx_e, (i, j) in enumerate(edges):
                r_s += w2[idx_e] * (spins[:, i] * spins[:, j])
        if triples and triple_coupling > 0.0:
            w3 = rng.choice([-1.0, 1.0], size=len(triples)) * (triple_coupling / math.sqrt(float(len(triples))))
            for idx_t, (i, j, k_a) in enumerate(triples):
                r_s += w3[idx_t] * (spins[:, i] * spins[:, j] * spins[:, k_a])
        rewards[s] = r_s

    if transition_mode == "directional_chain":
        # Random-walk baseline on chain
        p_base_rows = np.full((n_states, n_states), 0.05 / max(1, n_states - 1), dtype=np.float64)
        for s in range(n_states):
            p_base_rows[s, s] = 0.95
        p_base_rows /= np.sum(p_base_rows, axis=-1, keepdims=True)

        # Action-driven transition: state-specific target actions advance s -> min(S-1, s+1) cleanly
        target_spins = rng.choice([-1.0, 1.0], size=(n_states, n_agents))
        p_act = np.full((n_states, n_joint, n_states), 0.02 / max(1, n_states), dtype=np.float64)
        for s in range(n_states):
            # Fraction of agents matching target spin in state s pushes forward; mismatch pulls back
            agree = np.mean(spins * target_spins[s][None, :], axis=-1)  # in [-1, +1]
            p_fwd = 0.05 + 0.90 / (1.0 + np.exp(-3.0 * agree))
            s_next_up = min(n_states - 1, s + 1)
            s_next_dn = max(0, s - 1)
            for k_idx in range(n_joint):
                p_act[s, k_idx, :] = 0.02 / n_states
                p_act[s, k_idx, s_next_up] += 0.98 * float(p_fwd[k_idx])
                p_act[s, k_idx, s_next_dn] += 0.98 * (1.0 - float(p_fwd[k_idx]))
        p_act /= np.sum(p_act, axis=-1, keepdims=True)
    else:
        # Policy-independent baseline stochastic transitions P_base(s' | s)
        p_base_rows = rng.dirichlet(np.full(n_states, 1.5, dtype=np.float64), size=n_states)

        logits_s = rng.normal(0.0, 0.4, size=(n_states, n_states))
        single_steer = rng.normal(0.0, 1.0, size=(n_states, n_agents, n_states))
        pair_steer = (
            rng.normal(0.0, 0.8, size=(n_states, len(edges), n_states))
            if edges
            else np.zeros((n_states, 0, n_states))
        )

        p_act = np.empty((n_states, n_joint, n_states), dtype=np.float64)
        for s in range(n_states):
            act_logits = np.broadcast_to(logits_s[s][None, :], (n_joint, n_states)).copy()
            act_logits += spins @ single_steer[s]
            for idx_e, (i, j) in enumerate(edges):
                act_logits += np.outer(spins[:, i] * spins[:, j], pair_steer[s, idx_e])
            act_logits -= np.max(act_logits, axis=-1, keepdims=True)
            exps = np.exp(act_logits)
            p_act[s] = exps / np.sum(exps, axis=-1, keepdims=True)

    tau = float(transition_dependence)
    transitions = (1.0 - tau) * p_base_rows[:, None, :] + tau * p_act
    transitions /= np.sum(transitions, axis=-1, keepdims=True)

    return CooperativeMDP(
        n_agents=n_agents,
        n_states=n_states,
        horizon=horizon,
        gamma=float(gamma),
        rho0=raw_rho,
        rewards=rewards,
        transitions=transitions,
        action_bits=bits,
        transition_dependence=tau,
        reward_coupling=float(reward_coupling),
        triple_coupling=float(triple_coupling),
    )


def joint_action_probs(probs: np.ndarray, action_bits: np.ndarray) -> np.ndarray:
    """Compute factorized Bernoulli joint action distribution of shape `(S, K)` from `probs` `(S, N)`."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    b = action_bits[None, :, :]  # (1, K, N)
    p_exp = p[:, None, :]        # (S, 1, N)
    per_agent = np.where(b == 1, p_exp, 1.0 - p_exp)
    return np.prod(per_agent, axis=-1)


def evaluate_policy_exact(mdp: CooperativeMDP, probs: np.ndarray) -> ExactPolicyEvaluation:
    """Compute exact DP values, Q, advantages, and discounted state occupancy for `probs` `(S, N)`."""
    pi_joint = joint_action_probs(probs, mdp.action_bits)  # (S, K)
    h = mdp.horizon
    s_n = mdp.n_states
    k_n = mdp.n_joint_actions

    v = np.zeros((h + 1, s_n), dtype=np.float64)
    q = np.zeros((h, s_n, k_n), dtype=np.float64)
    for t in range(h - 1, -1, -1):
        cont = mdp.transitions @ v[t + 1]  # (S, K)
        q[t] = mdp.rewards + mdp.gamma * cont
        v[t] = np.sum(pi_joint * q[t], axis=-1)
    adv = q - v[:h, :, None]

    d = np.zeros((h, s_n), dtype=np.float64)
    d[0] = mdp.rho0.copy()
    p_ss = np.einsum("sk,skn->sn", pi_joint, mdp.transitions)  # (S, S')
    for t in range(h - 1):
        d[t + 1] = mdp.gamma * (d[t] @ p_ss)

    j_val = float(np.dot(mdp.rho0, v[0]))
    z_norm = float(np.sum(d))
    return ExactPolicyEvaluation(v=v, q=q, adv=adv, d=d, j=j_val, z_norm=z_norm)


def mdp_policy_kl(
    d_old: np.ndarray,
    p_old: np.ndarray,
    p_new: np.ndarray,
) -> float:
    """Compute occupancy-normalized forward team KL E_{s~d_old/Z}[sum_i KL(p_old(s,i) || p_new(s,i))]."""
    d_s = np.sum(d_old, axis=0)
    z = float(np.sum(d_s))
    d_norm = d_s / max(1e-18, z)
    po = np.clip(p_old, 1e-12, 1.0 - 1e-12)
    pn = np.clip(p_new, 1e-12, 1.0 - 1e-12)
    kl_si = po * np.log(po / pn) + (1.0 - po) * np.log((1.0 - po) / (1.0 - pn))
    kl_s = np.sum(kl_si, axis=-1)
    return float(np.dot(d_norm, kl_s))


def exact_policy_gradient(mdp: CooperativeMDP, eval_old: ExactPolicyEvaluation, p_old: np.ndarray) -> np.ndarray:
    """Exact cumulative return gradient dJ / dp_{s,i} matching finite differences."""
    d_s = np.sum(eval_old.d, axis=0)  # weighted sum over t; wait Q_t varies with t so sum explicitly over t!
    pi_joint = joint_action_probs(p_old, mdp.action_bits)  # (S, K)
    po = np.clip(p_old, 1e-12, 1.0 - 1e-12)
    grad = np.zeros_like(po)
    for i in range(mdp.n_agents):
        # d log pi(a|s) / d p_{s,i} = (a_i - p_{s,i}) / (p_{s,i}(1 - p_{s,i}))
        score_i = (mdp.action_bits[None, :, i] - po[:, i : i + 1]) / (po[:, i : i + 1] * (1.0 - po[:, i : i + 1]))
        # Average score_i * Q_t across joint actions
        for t in range(mdp.horizon):
            eq_i = np.sum(pi_joint * score_i * eval_old.q[t], axis=-1)
            grad[:, i] += eval_old.d[t] * eq_i
    return grad


def match_mdp_kl(
    d_old: np.ndarray,
    p_old: np.ndarray,
    logit_dir: np.ndarray,
    target_kl: float,
    *,
    tol: float = 1e-9,
) -> np.ndarray:
    """Bisection scaling along logit_new = logit(p_old) + alpha * logit_dir to hit exact target_kl."""
    if target_kl <= 0.0:
        return p_old.copy()
    po = np.clip(p_old, 1e-9, 1.0 - 1e-9)
    l_old = np.log(po / (1.0 - po))
    norm_d = float(np.linalg.norm(logit_dir))
    if norm_d <= 1e-15:
        return po
    step_dir = logit_dir / norm_d

    def _p_at(alpha: float) -> np.ndarray:
        lg = np.clip(l_old + alpha * step_dir, -16.0, 16.0)
        return 1.0 / (1.0 + np.exp(-lg))

    lo, hi = 0.0, 1.0
    for _ in range(40):
        if mdp_policy_kl(d_old, po, _p_at(hi)) >= target_kl:
            break
        hi *= 2.0
    if mdp_policy_kl(d_old, po, _p_at(hi)) < target_kl:
        return _p_at(hi)

    for _ in range(70):
        mid = 0.5 * (lo + hi)
        if mdp_policy_kl(d_old, po, _p_at(mid)) < target_kl:
            lo = mid
        else:
            hi = mid
        if hi - lo <= tol:
            break
    return _p_at(0.5 * (lo + hi))


def decompose_multistep_update(
    mdp: CooperativeMDP,
    p_old: np.ndarray,
    p_new: np.ndarray,
    eval_old: ExactPolicyEvaluation | None = None,
    eval_new: ExactPolicyEvaluation | None = None,
) -> dict[str, float]:
    """Compute exact multi-step identity Delta J = G1 + I2 + R3 + E_shift."""
    eo = evaluate_policy_exact(mdp, p_old) if eval_old is None else eval_old
    en = evaluate_policy_exact(mdp, p_new) if eval_new is None else eval_new

    po = np.clip(np.asarray(p_old, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    pn = np.clip(np.asarray(p_new, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    pi_o = joint_action_probs(po, mdp.action_bits)  # (S, K)
    pi_n = joint_action_probs(pn, mdp.action_bits)  # (S, K)

    # Centered per-agent ratio u_{s, a, i} = pi_new(a_i | s) / pi_old(a_i | s) - 1
    u1_opt = pn / po - 1.0
    u0_opt = (1.0 - pn) / (1.0 - po) - 1.0
    b = mdp.action_bits[None, :, :]  # (1, K, N)
    u = np.where(b == 1, u1_opt[:, None, :], u0_opt[:, None, :])  # (S, K, N)

    U1 = np.sum(u, axis=-1)  # (S, K)
    pref = np.cumsum(u, axis=-1)[..., :-1]
    U2 = np.sum(pref * u[..., 1:], axis=-1)  # (S, K)
    U_joint = pi_n / pi_o - 1.0
    U_r3 = U_joint - U1 - U2

    # Sum over (t, s, a) weighted by d_old[t, s] * pi_old[s, a] * A_old[t, s, a]
    # First sum advantage weighted by d_old over t -> D_oldA (S, K)
    d_A_old = np.einsum("ts,tsk->sk", eo.d, eo.adv)
    d_pi_A_old = pi_o * d_A_old

    g1 = float(np.sum(d_pi_A_old * U1))
    i2 = float(np.sum(d_pi_A_old * U2))
    r3 = float(np.sum(d_pi_A_old * U_r3))
    g2 = g1 + i2
    g_star = g1 + i2 + r3

    delta_d = en.d - eo.d  # (H, S)
    delta_d_A_old = np.einsum("ts,tsk->sk", delta_d, eo.adv)
    e_shift = float(np.sum(pi_n * delta_d_A_old))
    delta_j = float(en.j - eo.j)

    z = eo.z_norm
    kl = mdp_policy_kl(eo.d, po, pn)
    return {
        "team_kl": kl,
        "j_old": eo.j,
        "j_new": en.j,
        "delta_j": delta_j,
        "g1": g1,
        "i2": i2,
        "r3": r3,
        "g2": g2,
        "g_star": g_star,
        "e_shift": e_shift,
        "identity_residual": delta_j - (g_star + e_shift),
        "delta_j_norm": delta_j / z,
        "g1_norm": g1 / z,
        "i2_norm": i2 / z,
        "r3_norm": r3 / z,
        "g2_norm": g2 / z,
        "g_star_norm": g_star / z,
        "e_shift_norm": e_shift / z,
    }


def run_multistep_experiment_a(
    output_dir: Path,
    *,
    seed: int = 404,
    n_mdps_per_cell: int = 12,
    n_agents: int = 3,
    n_states: int = 4,
    gamma: float = 0.95,
    transition_modes: tuple[str, ...] = ("random_softmax", "directional_chain"),
    horizons: tuple[int, ...] = (1, 4, 8),
    taus: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0),
    couplings: tuple[float, ...] = (0.0, 0.25, 1.0),
    kls: tuple[float, ...] = (0.01, 0.05, 0.15, 0.40),
) -> dict[str, Any]:
    """Run exact multi-step Experiment A varying H, transition dependence tau, coupling, mode, and KL."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    rows: list[dict[str, Any]] = []
    for tmode in transition_modes:
        for h in horizons:
            for tau in taus:
                for cpl in couplings:
                    for m_idx in range(n_mdps_per_cell):
                        mdp = make_cooperative_mdp(
                            n_agents=n_agents,
                            n_states=n_states,
                            horizon=h,
                            gamma=gamma,
                            transition_dependence=tau,
                            reward_coupling=cpl,
                            triple_coupling=0.0,
                            rng=rng,
                            transition_mode=tmode,
                        )
                        p_old = rng.uniform(0.15, 0.85, size=(n_states, n_agents))
                        eval_old = evaluate_policy_exact(mdp, p_old)
                        grad_p = exact_policy_gradient(mdp, eval_old, p_old)
                        grad_logit = grad_p * p_old * (1.0 - p_old)
                        for dir_kind in ("exact_grad", "random"):
                            if dir_kind == "exact_grad":
                                raw_dir = grad_logit + 0.35 * np.std(grad_logit) * rng.normal(size=grad_logit.shape)
                            else:
                                raw_dir = rng.normal(size=grad_logit.shape)
                            for kl_tgt in kls:
                                p_new = match_mdp_kl(eval_old.d, p_old, raw_dir, kl_tgt)
                                dec = decompose_multistep_update(mdp, p_old, p_new, eval_old=eval_old)
                                rows.append({
                                    "transition_mode": tmode,
                                    "horizon": h,
                                    "tau": tau,
                                    "coupling": cpl,
                                    "mdp_id": f"{tmode}_h{h}_t{tau}_c{cpl}_m{m_idx}",
                                    "direction": dir_kind,
                                    "kl_target": kl_tgt,
                                    **dec,
                                })

    write_csv(output_dir / "multistep_trials.csv", rows)

    summary_rows: list[dict[str, Any]] = []
    for tmode in transition_modes:
        for h in horizons:
            for tau in taus:
                for cpl_lbl, cpl_filter in [("all", None)] + [(str(c), c) for c in couplings]:
                    sub = [
                        r for r in rows
                        if r["transition_mode"] == tmode
                        and r["horizon"] == h
                        and r["tau"] == tau
                        and (cpl_filter is None or r["coupling"] == cpl_filter)
                    ]
                    if not sub:
                        continue
                    g1 = np.array([r["g1_norm"] for r in sub], dtype=np.float64)
                    i2 = np.array([r["i2_norm"] for r in sub], dtype=np.float64)
                    g2 = np.array([r["g2_norm"] for r in sub], dtype=np.float64)
                    r3 = np.array([r["r3_norm"] for r in sub], dtype=np.float64)
                    g_star = np.array([r["g_star_norm"] for r in sub], dtype=np.float64)
                    eshift = np.array([r["e_shift_norm"] for r in sub], dtype=np.float64)
                    dj = np.array([r["delta_j_norm"] for r in sub], dtype=np.float64)

                    rmse_g1_gstar = float(np.sqrt(np.mean((g1 - g_star) ** 2)))
                    rmse_g2_gstar = float(np.sqrt(np.mean((g2 - g_star) ** 2)))
                    rmse_g1_dj = float(np.sqrt(np.mean((g1 - dj) ** 2)))
                    rmse_g2_dj = float(np.sqrt(np.mean((g2 - dj) ** 2)))
                    rmse_gstar_dj = float(np.sqrt(np.mean((g_star - dj) ** 2)))

                    def _corr(a: np.ndarray, b: np.ndarray) -> float | None:
                        if np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
                            return None
                        return float(np.corrcoef(a, b)[0, 1])

                    summary_rows.append({
                        "transition_mode": tmode,
                        "horizon": h,
                        "tau": tau,
                        "coupling": cpl_lbl,
                        "n_trials": len(sub),
                        "mean_abs_i2": float(np.mean(np.abs(i2))),
                        "mean_abs_r3": float(np.mean(np.abs(r3))),
                        "mean_abs_e_shift": float(np.mean(np.abs(eshift))),
                        "shift_to_i2_rms_ratio": float(np.sqrt(np.mean(eshift ** 2)) / max(1e-12, float(np.sqrt(np.mean(i2 ** 2))))),
                        "rmse_g1_vs_gstar": rmse_g1_gstar,
                        "rmse_g2_vs_gstar": rmse_g2_gstar,
                        "d_rmse_gstar": rmse_g2_gstar - rmse_g1_gstar,
                        "rmse_g1_vs_deltaj": rmse_g1_dj,
                        "rmse_g2_vs_deltaj": rmse_g2_dj,
                        "d_rmse_deltaj": rmse_g2_dj - rmse_g1_dj,
                        "rmse_gstar_vs_deltaj": rmse_gstar_dj,
                        "corr_i2_vs_eshift": _corr(i2, eshift),
                        "corr_i2_vs_residual": _corr(i2, dj - g1),
                        "max_identity_residual": float(np.max(np.abs([r["identity_residual"] for r in sub]))),
                    })

    write_csv(output_dir / "multistep_summary.csv", summary_rows)

    md_lines = [
        "# Experiment A: Exact Multi-Step Cooperative MDP Decomposition",
        "",
        f"- Trials: **{len(rows)}** exact DP evaluations (`modes={transition_modes}`, `H in {horizons}`, `tau in {taus}`, `coupling in {couplings}`, `KL in {kls}`).",
        f"- Max identity residual `max |Delta J - (G1 + I2 + R3 + E_shift)|`: `{max(abs(r['identity_residual']) for r in rows):.3e}`.",
        "",
        "## Aggregate by Mode, Horizon, and Transition Dependence (`tau`)",
        "",
        "| Mode | H | tau | Cpl | n | `|I2|` | `|E_shift|` | Shift/I2 | `d_RMSE` vs `G*` | `d_RMSE` vs `Delta J` | `corr(I2, E_shift)` | `corr(I2, dJ-G1)` |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summary_rows:
        if s["coupling"] not in ("all", "0.0"):
            continue
        c_ie = f"{s['corr_i2_vs_eshift']:+.3f}" if s["corr_i2_vs_eshift"] is not None else "—"
        c_ir = f"{s['corr_i2_vs_residual']:+.3f}" if s["corr_i2_vs_residual"] is not None else "—"
        md_lines.append(
            f"| `{s['transition_mode']}` | {s['horizon']} | {s['tau']:.2f} | `{s['coupling']}` | {s['n_trials']} | {s['mean_abs_i2']:.5f} | "
            f"{s['mean_abs_e_shift']:.5f} | {s['shift_to_i2_rms_ratio']:.2f}x | {s['d_rmse_gstar']:+.5f} | "
            f"{s['d_rmse_deltaj']:+.5f} | {c_ie} | {c_ir} |"
        )
    (output_dir / "multistep_report.md").write_text("\n".join(md_lines) + "\n")
    return {"n_trials": len(rows), "summary": summary_rows, "report_path": str(output_dir / "multistep_report.md")}


def main() -> None:
    p = argparse.ArgumentParser(description="Run Experiment A exact multi-step cooperative MDP analysis.")
    p.add_argument("--output", type=Path, default=Path("results/pr41_multistep_mdp"))
    p.add_argument("--seed", type=int, default=404)
    p.add_argument("--mdps", type=int, default=12)
    args = p.parse_args()
    res = run_multistep_experiment_a(args.output, seed=args.seed, n_mdps_per_cell=args.mdps)
    print(f"Wrote exact multi-step MDP analysis ({res['n_trials']} trials) to {res['report_path']}")


if __name__ == "__main__":
    main()
