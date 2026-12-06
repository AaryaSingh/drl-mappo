"""Cross-time second-order surrogate term T2: exact check and finite-sample test (PR #4.2 Experiment E).

Experiment A (`multistep_mdp.py`) showed that the cross-agent pair term I2 corrects only part of the
second-order error of the first-order surrogate G1 against the actual return change `Delta J`: the
state-visitation shift `E_shift` is the same order. Its leading part is a pair term across *timesteps*:

    T2 = E_old[ sum_t gamma^t * A_old(t, s_t, a_t) * U1_t * sum_{k<t} U1_k ],   U1_t = sum_i u_{i,t}

so that `Delta J = G1 + I2 + T2 + O(delta^3)`. T2 uses the same old-policy rollouts as G1/I2 and a
prefix sum along time. Because that prefix sum is a random walk whose variance grows with `t`, a
lookback-decayed variant `sum_{k<t} beta^(t-k) U1_k` is also evaluated (`beta = 1` recovers T2); it
trades truncation bias for variance in the same way GAE's lambda does.

Three entry points:

* `exact`     -- exact DP comparison of G1, G1+I2, G1+T2, G1+I2+T2 against `Delta J` across seeds.
* `run`       -- finite-sample sweep for one seed: old-policy trajectories are sampled in the exact MDP,
                 candidates are independent of the batch, and every estimator is scored against the
                 exact `Delta J`. Intended as one task of a job array (seed = array index).
* `aggregate` -- pool per-seed outputs with bootstrap CIs clustered by MDP.

Pre-specified question (fixed before the sweep was run): in the primary slice -- additive rewards
(`coupling == 0`), Monte Carlo advantages, `KL = 0.03`, `H >= 16`, transition modes pooled -- does any
T2-containing estimator (`T2_ESTIMATORS`, full or lookback-decayed, shrunk or not) reduce RMSE against `Delta J` relative to
G1, with the 95% cluster-bootstrap CI upper bound below zero, at `B <= 256` trajectories in every
`(size, H)` cell, without raising the balanced sign error? If not, report the smallest batch size at
which it does. Two refinements were added after a single-seed local timing run and before the
multi-seed sweep was analysed: the estimator must also beat `cov_i2` (shrunk I2 with no T2), since
shrinkage alone moves RMSE by about a percent, and a practical threshold of a 10% reduction is
reported alongside the CI-only one. Candidates here are independent of the batch, so this isolates sampling variance and
does not address same-batch optimisation bias.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any
import warnings

import numpy as np

from .multistep_mdp import (
    CooperativeMDP,
    ExactPolicyEvaluation,
    decompose_multistep_update,
    evaluate_policy_exact,
    exact_policy_gradient,
    joint_action_probs,
    make_cooperative_mdp,
    match_mdp_kl,
)
from .shrinkage import vectorized_lambda_cov_pp

# Lookback decays for the cross-time term; the suffix names the per-trajectory statistic and estimators.
T2_DECAYS: tuple[tuple[str, float], ...] = (("", 1.0), ("_d90", 0.9), ("_d50", 0.5))
ESTIMATORS: tuple[str, ...] = (
    "g1", "g2", "g1t", "g2t", "cov_i2", "cov_s2", "cov_sep", "pdis",
    "g2t_d90", "cov_s2_d90", "g2t_d50", "cov_s2_d50",
)
T2_ESTIMATORS: tuple[str, ...] = ("g1t", "g2t", "cov_s2", "cov_sep", "g2t_d90", "cov_s2_d90", "g2t_d50", "cov_s2_d50")
LAMBDA_NAMES: tuple[str, ...] = ("lam_i2", "lam_s2", "lam_t2", "lam_s2_d90", "lam_s2_d50")
ADV_KINDS: tuple[str, ...] = ("exact", "mc")
HARM_TOL = 1e-9


# ---------------------------------------------------------------------------
# Exact quantities
# ---------------------------------------------------------------------------


def ratio_tables(mdp: CooperativeMDP, p_old: np.ndarray, p_new: np.ndarray) -> dict[str, np.ndarray]:
    """Per-(state, joint action) ratio statistics: `U1 = sum_i u_i`, `U2 = sum_{i<j} u_i u_j`, joint `rho`."""
    po = np.clip(np.asarray(p_old, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    pn = np.clip(np.asarray(p_new, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    bits = mdp.action_bits[None, :, :]
    u = np.where(bits == 1, (pn / po - 1.0)[:, None, :], ((1.0 - pn) / (1.0 - po) - 1.0)[:, None, :])
    prefix = np.cumsum(u, axis=-1)[..., :-1]
    return {
        "pi_old": joint_action_probs(po, mdp.action_bits),
        "u1": np.sum(u, axis=-1),
        "u2": np.sum(prefix * u[..., 1:], axis=-1),
        "rho": np.prod(1.0 + u, axis=-1),
    }


def exact_temporal_pair_term(
    mdp: CooperativeMDP,
    p_old: np.ndarray,
    p_new: np.ndarray,
    eval_old: ExactPolicyEvaluation | None = None,
    decay: float = 1.0,
) -> float:
    """Exact unnormalised T2 = sum_{t,s} dd1[t,s] sum_a pi_old(a|s) U1(s,a) A_old[t,s,a].

    `dd1` is the first-order perturbation of the discounted old occupancy:
    `dd1[t+1] = gamma * decay * (dd1[t] @ P_old + d_old[t] @ dP1)` with `dP1 = sum_a pi_old U1 P(.|s,a)`.
    `decay < 1` down-weights a perturbation made `t - k` steps earlier by `decay^(t-k)`, which is the
    expectation of the lookback-decayed trajectory statistic.
    """
    eo = evaluate_policy_exact(mdp, p_old) if eval_old is None else eval_old
    tab = ratio_tables(mdp, p_old, p_new)
    weighted = tab["pi_old"] * tab["u1"]
    p_old_ss = np.einsum("sk,skn->sn", tab["pi_old"], mdp.transitions)
    dp1 = np.einsum("sk,skn->sn", weighted, mdp.transitions)
    dd = np.zeros_like(eo.d)
    for t in range(mdp.horizon - 1):
        dd[t + 1] = mdp.gamma * float(decay) * (dd[t] @ p_old_ss + eo.d[t] @ dp1)
    return float(np.sum(np.einsum("ts,tsk->sk", dd, eo.adv) * weighted))


def second_order_decomposition(
    mdp: CooperativeMDP,
    p_old: np.ndarray,
    p_new: np.ndarray,
    eval_old: ExactPolicyEvaluation | None = None,
) -> dict[str, float]:
    """Experiment A decomposition extended with T2 and the full second-order surrogate (occupancy-normalised)."""
    eo = evaluate_policy_exact(mdp, p_old) if eval_old is None else eval_old
    dec = decompose_multistep_update(mdp, p_old, p_new, eval_old=eo)
    out = dict(dec)
    for suffix, decay in T2_DECAYS:
        t2 = exact_temporal_pair_term(mdp, p_old, p_new, eval_old=eo, decay=decay)
        out[f"t2{suffix}"] = t2
        out[f"t2{suffix}_norm"] = t2 / eo.z_norm
    out["g2t_norm"] = dec["g2_norm"] + out["t2_norm"]
    return out


def _make_candidates(
    mdp: CooperativeMDP,
    p_old: np.ndarray,
    eval_old: ExactPolicyEvaluation,
    kls: tuple[float, ...],
    rng: np.random.Generator,
) -> list[tuple[str, float, np.ndarray]]:
    """Matched-KL candidates along a noisy exact-gradient ray and a random ray (as in Experiment A)."""
    grad_logit = exact_policy_gradient(mdp, eval_old, p_old) * p_old * (1.0 - p_old)
    out: list[tuple[str, float, np.ndarray]] = []
    for kind in ("exact_grad", "random"):
        if kind == "exact_grad":
            raw_dir = grad_logit + 0.35 * np.std(grad_logit) * rng.normal(size=grad_logit.shape)
        else:
            raw_dir = rng.normal(size=grad_logit.shape)
        for kl in kls:
            out.append((kind, float(kl), match_mdp_kl(eval_old.d, p_old, raw_dir, kl)))
    return out


# ---------------------------------------------------------------------------
# Sampling and per-trajectory statistics
# ---------------------------------------------------------------------------


def sample_old_trajectories(
    mdp: CooperativeMDP,
    p_old: np.ndarray,
    n_traj: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample `n_traj` old-policy trajectories; returns integer `(n_traj, H)` states and joint actions."""
    pi_old = joint_action_probs(p_old, mdp.action_bits)
    cdf_a = np.cumsum(pi_old, axis=-1)
    cdf_a[:, -1] = 1.0
    cdf_s = np.cumsum(mdp.transitions, axis=-1)
    cdf_s[..., -1] = 1.0
    cdf_0 = np.cumsum(mdp.rho0 / np.sum(mdp.rho0))
    cdf_0[-1] = 1.0

    states = np.empty((n_traj, mdp.horizon), dtype=np.int64)
    actions = np.empty((n_traj, mdp.horizon), dtype=np.int64)
    s = np.sum(rng.random(n_traj)[:, None] > cdf_0[None, :], axis=1)
    for t in range(mdp.horizon):
        states[:, t] = s
        a = np.sum(rng.random(n_traj)[:, None] > cdf_a[s], axis=1)
        actions[:, t] = a
        s = np.sum(rng.random(n_traj)[:, None] > cdf_s[s, a], axis=1)
    return states, actions


def trajectory_advantages(
    mdp: CooperativeMDP,
    eval_old: ExactPolicyEvaluation,
    states: np.ndarray,
    actions: np.ndarray,
    adv_kind: str,
) -> np.ndarray:
    """`(n_traj, H)` advantages: exact `A_old`, or MC return-to-go minus the exact old value baseline."""
    t_idx = np.arange(mdp.horizon)[None, :]
    if adv_kind == "exact":
        return eval_old.adv[t_idx, states, actions]
    if adv_kind == "mc":
        rewards = mdp.rewards[states, actions]
        togo = np.empty_like(rewards)
        acc = np.zeros(rewards.shape[0], dtype=np.float64)
        for t in range(mdp.horizon - 1, -1, -1):
            acc = rewards[:, t] + mdp.gamma * acc
            togo[:, t] = acc
        return togo - eval_old.v[t_idx, states]
    raise ValueError(f"Unknown adv_kind: {adv_kind}")


def per_trajectory_statistics(
    mdp: CooperativeMDP,
    eval_old: ExactPolicyEvaluation,
    tables: dict[str, np.ndarray],
    states: np.ndarray,
    actions: np.ndarray,
    advantages: np.ndarray,
) -> dict[str, np.ndarray]:
    """Occupancy-normalised per-trajectory summands whose means estimate G1, I2, T2 and `Delta J` (PDIS)."""
    disc = np.power(mdp.gamma, np.arange(mdp.horizon, dtype=np.float64)) / eval_old.z_norm
    w = advantages * disc[None, :]
    u1 = tables["u1"][states, actions]
    u2 = tables["u2"][states, actions]
    rho = tables["rho"][states, actions]
    cum = np.cumprod(rho, axis=1)
    w_before = np.concatenate([np.ones((rho.shape[0], 1), dtype=np.float64), cum[:, :-1]], axis=1)
    wu1 = w * u1
    out = {
        "g1": np.sum(wu1, axis=1),
        "i2": np.sum(w * u2, axis=1),
        "pdis": np.sum(w * w_before * (rho - 1.0), axis=1),
    }
    for suffix, decay in T2_DECAYS:
        out[f"t2{suffix}"] = np.sum(wu1 * decayed_lookback(u1, decay), axis=1)
    return out


def decayed_lookback(u1: np.ndarray, decay: float) -> np.ndarray:
    """`before[:, t] = sum_{k<t} decay^(t-k) * u1[:, k]`; `decay == 1` is the plain prefix sum."""
    if decay == 1.0:
        return np.cumsum(u1, axis=1) - u1
    before = np.zeros_like(u1)
    for t in range(1, u1.shape[1]):
        before[:, t] = decay * (before[:, t - 1] + u1[:, t - 1])
    return before


def batch_estimates(
    stats: dict[str, np.ndarray],
    batch_size: int,
    max_chunks: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Split trajectories into disjoint batches and form every estimator per batch.

    Returns `(estimates, lambdas)` of shapes `(len(ESTIMATORS), n_chunks)` and
    `(len(LAMBDA_NAMES), n_chunks)`. The lambdas are covariance-aware positive-part weights for I2
    alone, for the combined second-order term `I2 + T2`, for T2 alone, and for `I2 + T2_decayed`.
    """
    if batch_size < 2:
        raise ValueError("batch_size must be >= 2 to estimate variances")
    n_chunks = min(int(stats["g1"].size // batch_size), int(max_chunks))
    if n_chunks < 1:
        raise ValueError(f"Not enough trajectories ({stats['g1'].size}) for batch_size={batch_size}")
    denom = float(batch_size - 1) * float(batch_size)

    def _moments(key: str) -> tuple[np.ndarray, np.ndarray]:
        x = stats[key][: n_chunks * batch_size].reshape(n_chunks, batch_size)
        mean = np.mean(x, axis=1)
        return mean, x - mean[:, None]

    def _cov(dx: np.ndarray, dy: np.ndarray) -> np.ndarray:
        return np.sum(dx * dy, axis=1) / denom

    ma, da = _moments("g1")
    mb, db = _moments("i2")
    mp, _ = _moments("pdis")
    v_b, c_ab = _cov(db, db), _cov(da, db)
    lam_i = vectorized_lambda_cov_pp(mb, v_b, c_ab)

    est: dict[str, np.ndarray] = {"g1": ma, "g2": ma + mb, "cov_i2": ma + lam_i * mb, "pdis": mp}
    lam: dict[str, np.ndarray] = {"lam_i2": lam_i}
    for suffix, _decay in T2_DECAYS:
        mc, dc = _moments(f"t2{suffix}")
        v_c, c_ac, c_bc = _cov(dc, dc), _cov(da, dc), _cov(db, dc)
        lam_s = vectorized_lambda_cov_pp(mb + mc, np.maximum(0.0, v_b + v_c + 2.0 * c_bc), c_ab + c_ac)
        est[f"g2t{suffix}"] = ma + mb + mc
        est[f"cov_s2{suffix}"] = ma + lam_s * (mb + mc)
        lam[f"lam_s2{suffix}"] = lam_s
        if suffix == "":
            lam_t = vectorized_lambda_cov_pp(mc, v_c, c_ac)
            est["g1t"] = ma + mc
            est["cov_sep"] = ma + lam_i * mb + lam_t * mc
            lam["lam_t2"] = lam_t
    return np.stack([est[name] for name in ESTIMATORS]), np.stack([lam[name] for name in LAMBDA_NAMES])


# ---------------------------------------------------------------------------
# Exact multi-seed comparison
# ---------------------------------------------------------------------------


def run_exact_temporal_check(
    output_dir: Path,
    *,
    seeds: tuple[int, ...] = tuple(range(8)),
    n_mdps_per_cell: int = 12,
    n_agents: int = 3,
    n_states: int = 4,
    gamma: float = 0.95,
    horizons: tuple[int, ...] = (4, 8),
    taus: tuple[float, ...] = (0.25, 0.5, 1.0),
    couplings: tuple[float, ...] = (0.0, 0.25, 1.0),
    kls: tuple[float, ...] = (0.01, 0.05, 0.15, 0.40),
) -> dict[str, Any]:
    """Exact DP comparison of first- and second-order surrogates against `Delta J`, replicated over seeds."""
    output_dir.mkdir(parents=True, exist_ok=True)
    models = {
        "g1": lambda d: d["g1_norm"],
        "g2": lambda d: d["g2_norm"],
        "g1t": lambda d: d["g1_norm"] + d["t2_norm"],
        "g2t": lambda d: d["g2t_norm"],
    }
    per_seed: dict[tuple[str, str, str], dict[int, list[dict[str, float]]]] = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        for mode in ("random_softmax", "directional_chain"):
            for h in horizons:
                for tau in taus:
                    for cpl in couplings:
                        for _ in range(n_mdps_per_cell):
                            mdp = make_cooperative_mdp(
                                n_agents, n_states, h, gamma, tau, cpl, 0.0, rng, transition_mode=mode
                            )
                            p_old = rng.uniform(0.15, 0.85, size=(n_states, n_agents))
                            eo = evaluate_policy_exact(mdp, p_old)
                            for _kind, kl, p_new in _make_candidates(mdp, p_old, eo, kls, rng):
                                dec = second_order_decomposition(mdp, p_old, p_new, eval_old=eo)
                                rew = "additive" if cpl == 0.0 else "coupled"
                                for key in ((mode, rew, f"{kl:g}"), (mode, rew, "all")):
                                    per_seed.setdefault(key, {}).setdefault(seed, []).append(dec)

    rows: list[dict[str, Any]] = []
    for key in sorted(per_seed):
        rmse = {m: [] for m in models}
        corr_t2_shift: list[float] = []
        max_resid = 0.0
        for decs in per_seed[key].values():
            dj = np.array([d["delta_j_norm"] for d in decs])
            for m, fn in models.items():
                rmse[m].append(float(np.sqrt(np.mean((np.array([fn(d) for d in decs]) - dj) ** 2))))
            t2 = np.array([d["t2_norm"] for d in decs])
            es = np.array([d["e_shift_norm"] for d in decs])
            corr_t2_shift.append(float(np.corrcoef(t2, es)[0, 1]))
            max_resid = max(max_resid, max(abs(d["identity_residual"]) for d in decs))
        r = {m: np.asarray(v) for m, v in rmse.items()}
        row: dict[str, Any] = {
            "transition_mode": key[0],
            "reward": key[1],
            "kl_target": key[2],
            "n_seeds": len(per_seed[key]),
            "max_identity_residual": max_resid,
            "mean_corr_t2_vs_e_shift": float(np.mean(corr_t2_shift)),
        }
        for m in models:
            row[f"rmse_{m}"] = float(np.mean(r[m]))
        for m in ("g2", "g1t", "g2t"):
            row[f"rel_{m}_vs_g1"] = float(np.mean(r[m]) / np.mean(r["g1"]) - 1.0)
        row["seeds_g2t_below_g2"] = int(np.sum(r["g2t"] < r["g2"]))
        row["seeds_g2t_below_g1"] = int(np.sum(r["g2t"] < r["g1"]))
        rows.append(row)

    _write_csv(output_dir / "exact_temporal_summary.csv", rows)
    lines = [
        "# Experiment E (exact): cross-time second-order term T2",
        "",
        f"- Seeds: `{list(seeds)}`; `{n_mdps_per_cell}` MDPs per cell; `N={n_agents}`, `S={n_states}`, "
        f"`H in {horizons}`, `tau in {taus}`, `coupling in {couplings}`, `KL in {kls}`.",
        "- RMSE is against the exact return change `Delta J` (occupancy-normalised); no sampling noise.",
        "",
        "| Mode | Rewards | KL | RMSE G1 | G1+I2 vs G1 | G1+T2 vs G1 | G1+I2+T2 vs G1 | Seeds G2T < G2 | corr(T2, E_shift) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r_ in rows:
        lines.append(
            f"| `{r_['transition_mode']}` | {r_['reward']} | {r_['kl_target']} | {r_['rmse_g1']:.5f} | "
            f"{100 * r_['rel_g2_vs_g1']:+.1f}% | {100 * r_['rel_g1t_vs_g1']:+.1f}% | {100 * r_['rel_g2t_vs_g1']:+.1f}% | "
            f"{r_['seeds_g2t_below_g2']}/{r_['n_seeds']} | {r_['mean_corr_t2_vs_e_shift']:+.3f} |"
        )
    (output_dir / "exact_temporal_report.md").write_text("\n".join(lines) + "\n")
    return {"rows": rows, "report_path": str(output_dir / "exact_temporal_report.md")}


# ---------------------------------------------------------------------------
# Finite-sample sweep (one seed)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TemporalSweepConfig:
    """Grid for the finite-sample T2 sweep. `horizons` holds `(H, gamma)` pairs; `sizes` holds `(N, S)`."""

    sizes: tuple[tuple[int, int], ...] = ((3, 4), (5, 16))
    transition_modes: tuple[str, ...] = ("random_softmax", "directional_chain")
    horizons: tuple[tuple[int, float], ...] = ((4, 0.95), (8, 0.95), (16, 0.95), (32, 0.95), (64, 0.99))
    taus: tuple[float, ...] = (0.25, 0.5, 1.0)
    couplings: tuple[float, ...] = (0.0, 0.25, 1.0)
    kls: tuple[float, ...] = (0.01, 0.03, 0.10)
    batch_sizes: tuple[int, ...] = (16, 64, 256, 1024, 4096)
    n_mdps_per_cell: int = 6
    n_reps: int = 8
    max_chunks_per_rep: int = 64


PRESETS: dict[str, TemporalSweepConfig] = {
    "full": TemporalSweepConfig(),
    "smoke": TemporalSweepConfig(
        sizes=((3, 4),),
        horizons=((4, 0.95), (16, 0.95)),
        taus=(0.5,),
        couplings=(0.0, 1.0),
        kls=(0.03,),
        batch_sizes=(16, 256),
        n_mdps_per_cell=2,
        n_reps=2,
    ),
}


def run_temporal_finite_sample(
    output_dir: Path,
    *,
    seed: int,
    config: TemporalSweepConfig = PRESETS["full"],
    code_version: str = "",
) -> dict[str, Any]:
    """Run the finite-sample sweep for one seed and write `trials.npz`, `trials.csv` and `config.json`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    b_max = int(max(config.batch_sizes))
    n_est = len(ESTIMATORS)
    rows: list[dict[str, Any]] = []
    cell_index = 0
    for n_agents, n_states in config.sizes:
        for mode in config.transition_modes:
            for h, gamma in config.horizons:
                for tau in config.taus:
                    for cpl in config.couplings:
                        for m_idx in range(config.n_mdps_per_cell):
                            rng = np.random.default_rng(np.random.SeedSequence([int(seed), cell_index, m_idx]))
                            mdp = make_cooperative_mdp(
                                n_agents, n_states, h, gamma, tau, cpl, 0.0, rng, transition_mode=mode
                            )
                            p_old = rng.uniform(0.15, 0.85, size=(n_states, n_agents))
                            eo = evaluate_policy_exact(mdp, p_old)
                            cands = _make_candidates(mdp, p_old, eo, config.kls, rng)
                            decs = [second_order_decomposition(mdp, p_old, pn, eval_old=eo) for _, _, pn in cands]
                            tabs = [ratio_tables(mdp, p_old, pn) for _, _, pn in cands]

                            shape = (len(cands), len(ADV_KINDS), len(config.batch_sizes))
                            sum_err = np.zeros(shape + (n_est,))
                            sum_sq = np.zeros(shape + (n_est,))
                            n_acc = np.zeros(shape + (n_est,))
                            sum_lam = np.zeros(shape + (len(LAMBDA_NAMES),))
                            count = np.zeros(shape)
                            for _rep in range(config.n_reps):
                                states, actions = sample_old_trajectories(mdp, p_old, b_max, rng)
                                advs = [trajectory_advantages(mdp, eo, states, actions, k) for k in ADV_KINDS]
                                for ci, dec in enumerate(decs):
                                    target = dec["delta_j_norm"]
                                    for ai, adv in enumerate(advs):
                                        stats = per_trajectory_statistics(mdp, eo, tabs[ci], states, actions, adv)
                                        for bi, bsz in enumerate(config.batch_sizes):
                                            est, lam = batch_estimates(stats, bsz, config.max_chunks_per_rep)
                                            err = est - target
                                            sum_err[ci, ai, bi] += np.sum(err, axis=1)
                                            sum_sq[ci, ai, bi] += np.sum(err * err, axis=1)
                                            n_acc[ci, ai, bi] += np.sum(est > 0.0, axis=1)
                                            sum_lam[ci, ai, bi] += np.sum(lam, axis=1)
                                            count[ci, ai, bi] += est.shape[1]

                            mdp_id = f"s{seed}_n{n_agents}s{n_states}_{mode}_h{h}_t{tau}_c{cpl}_m{m_idx}"
                            for ci, ((kind, kl, _pn), dec) in enumerate(zip(cands, decs)):
                                for ai, adv_kind in enumerate(ADV_KINDS):
                                    for bi, bsz in enumerate(config.batch_sizes):
                                        n = float(count[ci, ai, bi])
                                        row: dict[str, Any] = {
                                            "seed": int(seed),
                                            "n_agents": n_agents,
                                            "n_states": n_states,
                                            "transition_mode": mode,
                                            "horizon": h,
                                            "gamma": gamma,
                                            "tau": tau,
                                            "coupling": cpl,
                                            "mdp_id": mdp_id,
                                            "direction": kind,
                                            "kl_target": kl,
                                            "team_kl": dec["team_kl"],
                                            "adv_kind": adv_kind,
                                            "batch_size": bsz,
                                            "n_estimates": int(n),
                                            "delta_j": dec["delta_j_norm"],
                                            "g1_exact": dec["g1_norm"],
                                            "i2_exact": dec["i2_norm"],
                                            "t2_exact": dec["t2_norm"],
                                            "t2_d90_exact": dec["t2_d90_norm"],
                                            "t2_d50_exact": dec["t2_d50_norm"],
                                            "e_shift_exact": dec["e_shift_norm"],
                                        }
                                        for ei, name in enumerate(ESTIMATORS):
                                            row[f"mse_{name}"] = float(sum_sq[ci, ai, bi, ei] / n)
                                            row[f"bias_{name}"] = float(sum_err[ci, ai, bi, ei] / n)
                                            row[f"acc_{name}"] = float(n_acc[ci, ai, bi, ei] / n)
                                        for li, lname in enumerate(LAMBDA_NAMES):
                                            row[lname] = float(sum_lam[ci, ai, bi, li] / n)
                                        rows.append(row)
                        cell_index += 1

    columns = {k: np.asarray([r[k] for r in rows]) for k in rows[0]}
    np.savez_compressed(output_dir / "trials.npz", **columns)
    _write_csv(output_dir / "trials.csv", rows)
    meta = {
        "experiment": "pr42_temporal_finite_sample",
        "seed": int(seed),
        "config": {k: getattr(config, k) for k in config.__dataclass_fields__},
        "estimators": list(ESTIMATORS),
        "adv_kinds": list(ADV_KINDS),
        "n_rows": len(rows),
        "runtime_s": time.perf_counter() - t_start,
        "code_version": code_version,
    }
    (output_dir / "config.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


# ---------------------------------------------------------------------------
# Aggregation across seeds
# ---------------------------------------------------------------------------


def load_validated_seed_trials(
    input_dir: Path,
    *,
    expected_seeds: int | None = None,
    allow_mixed_meta: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load `seed_*/trials.npz` and verify seed completeness, preset config, and code_version."""
    paths = sorted(input_dir.glob("seed_*/trials.npz"))
    if not paths:
        raise FileNotFoundError(f"No seed_*/trials.npz under {input_dir}")

    seed_dirs = [p.parent for p in paths]
    if expected_seeds is not None:
        exp_names = {f"seed_{s}" for s in range(int(expected_seeds))}
        got_names = {d.name for d in seed_dirs}
        missing = sorted(exp_names - got_names)
        extra = sorted(got_names - exp_names)
        if missing or extra:
            raise ValueError(
                f"Seed completeness check failed under {input_dir}: expected {expected_seeds} seeds "
                f"(missing={missing[:5]}, extra={extra[:5]})"
            )

    configs: list[str] = []
    code_versions: list[str] = []
    for sd in seed_dirs:
        cfg_path = sd / "config.json"
        if cfg_path.is_file():
            meta = json.loads(cfg_path.read_text())
            configs.append(json.dumps(meta.get("config", {}), sort_keys=True))
            code_versions.append(str(meta.get("code_version", "")))

    if not allow_mixed_meta:
        if len(set(configs)) > 1:
            raise ValueError(f"Inconsistent seed configs under {input_dir} (pass allow_mixed_meta=True to override)")
        if len(set(code_versions)) > 1:
            raise ValueError(
                f"Inconsistent code_version values under {input_dir}: {sorted(set(code_versions))} "
                "(pass allow_mixed_meta=True to override)"
            )

    parts = [dict(np.load(p, allow_pickle=False)) for p in paths]
    cols = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    meta_info = {
        "n_seeds": len(paths),
        "seed_dirs": [d.name for d in seed_dirs],
        "code_versions": sorted(set(code_versions)),
        "config": json.loads(configs[0]) if configs else None,
    }
    return cols, meta_info


def _codes(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    uniq, inv = np.unique(values, return_inverse=True)
    return uniq, inv.astype(np.int64)


def summarize_temporal_runs(
    input_dir: Path,
    output_dir: Path,
    *,
    n_boot: int = 500,
    seed: int = 0,
    expected_seeds: int | None = None,
    allow_mixed_meta: bool = False,
) -> dict[str, Any]:
    """Pool per-seed trials into slice-level RMSE and sign-error tables with MDP-clustered bootstrap CIs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cols, agg_meta = load_validated_seed_trials(
        input_dir, expected_seeds=expected_seeds, allow_mixed_meta=allow_mixed_meta
    )
    n_seed_dirs = int(agg_meta["n_seeds"])
    n_rows = cols["seed"].size
    rng = np.random.default_rng(seed)

    reward = np.where(cols["coupling"] == 0.0, "additive", "coupled")
    size = np.char.add(np.char.add(cols["n_agents"].astype(str), "x"), cols["n_states"].astype(str))
    _, cluster = _codes(cols["mdp_id"])
    mse = np.stack([cols[f"mse_{e}"] for e in ESTIMATORS], axis=1)
    acc = np.stack([cols[f"acc_{e}"] for e in ESTIMATORS], axis=1)
    dj = cols["delta_j"]
    harmful = dj < -HARM_TOL
    beneficial = dj > HARM_TOL
    g2_exact = cols["g1_exact"] + cols["i2_exact"]
    exact_models = np.stack([
        cols["g1_exact"],
        g2_exact,
        cols["g1_exact"] + cols["t2_exact"],
        g2_exact + cols["t2_exact"],
        g2_exact + cols["t2_d90_exact"],
        g2_exact + cols["t2_d50_exact"],
    ], axis=1)
    exact_sq = (exact_models - dj[:, None]) ** 2

    key_cols = [size, cols["transition_mode"], reward, cols["horizon"], cols["kl_target"], cols["adv_kind"], cols["batch_size"]]
    key_names = ["size", "transition_mode", "reward", "horizon", "kl_target", "adv_kind", "batch_size"]
    uniq_list, code_list = zip(*[_codes(c) for c in key_cols])

    def _slice_rows(pool_mode: bool) -> list[dict[str, Any]]:
        combo = np.zeros(n_rows, dtype=np.int64)
        for i, (uniq, code) in enumerate(zip(uniq_list, code_list)):
            if pool_mode and key_names[i] == "transition_mode":
                continue
            combo = combo * int(uniq.size) + code
        order = np.argsort(combo, kind="stable")
        bounds = np.flatnonzero(np.diff(combo[order])) + 1
        out_rows: list[dict[str, Any]] = []
        boot_cache: dict[int, np.ndarray] = {}
        g1_i = ESTIMATORS.index("g1")
        for idx in np.split(order, bounds):
            cl_u, cl_inv = np.unique(cluster[idx], return_inverse=True)
            n_cl = int(cl_u.size)
            n_c = np.bincount(cl_inv, minlength=n_cl).astype(np.float64)
            sse = np.stack([np.bincount(cl_inv, weights=mse[idx, e], minlength=n_cl) for e in range(len(ESTIMATORS))], axis=1)
            h_c = np.bincount(cl_inv, weights=harmful[idx].astype(np.float64), minlength=n_cl)
            b_c = np.bincount(cl_inv, weights=beneficial[idx].astype(np.float64), minlength=n_cl)
            fa = np.stack([np.bincount(cl_inv, weights=acc[idx, e] * harmful[idx], minlength=n_cl) for e in range(len(ESTIMATORS))], axis=1)
            fr = np.stack([np.bincount(cl_inv, weights=(1.0 - acc[idx, e]) * beneficial[idx], minlength=n_cl) for e in range(len(ESTIMATORS))], axis=1)

            if n_cl not in boot_cache:
                boot_cache[n_cl] = rng.multinomial(n_cl, np.full(n_cl, 1.0 / n_cl), size=n_boot).astype(np.float64)
            w = np.vstack([np.ones((1, n_cl)), boot_cache[n_cl]])
            rmse_b = np.sqrt((w @ sse) / (w @ n_c)[:, None])
            rel_b = rmse_b / rmse_b[:, [g1_i]] - 1.0
            relc_b = rmse_b / rmse_b[:, [ESTIMATORS.index("cov_i2")]] - 1.0
            with np.errstate(divide="ignore", invalid="ignore"):
                far_b = (w @ fa) / (w @ h_c)[:, None]
                frr_b = (w @ fr) / (w @ b_c)[:, None]
            bal_b = 0.5 * (far_b + frr_b)
            dbal_b = bal_b - bal_b[:, [g1_i]]

            first = idx[0]
            row: dict[str, Any] = {
                "size": str(size[first]),
                "transition_mode": "all" if pool_mode else str(cols["transition_mode"][first]),
                "reward": str(reward[first]),
                "horizon": int(cols["horizon"][first]),
                "kl_target": float(cols["kl_target"][first]),
                "adv_kind": str(cols["adv_kind"][first]),
                "batch_size": int(cols["batch_size"][first]),
                "n_clusters": n_cl,
                "n_candidates": int(idx.size),
                "n_harmful": int(harmful[idx].sum()),
                "n_beneficial": int(beneficial[idx].sum()),
                "mean_abs_delta_j": float(np.mean(np.abs(dj[idx]))),
            }
            ex = np.sqrt(np.mean(exact_sq[idx], axis=0))
            for j, name in enumerate(("g1", "g2", "g1t", "g2t", "g2t_d90", "g2t_d50")):
                row[f"exact_rmse_{name}"] = float(ex[j])
            for e, name in enumerate(ESTIMATORS):
                row[f"rmse_{name}"] = float(rmse_b[0, e])
                row[f"rel_{name}"] = float(rel_b[0, e])
                row[f"rel_{name}_lo"] = float(np.nanpercentile(rel_b[1:, e], 2.5))
                row[f"rel_{name}_hi"] = float(np.nanpercentile(rel_b[1:, e], 97.5))
                row[f"relc_{name}"] = float(relc_b[0, e])
                row[f"relc_{name}_lo"] = float(np.nanpercentile(relc_b[1:, e], 2.5))
                row[f"relc_{name}_hi"] = float(np.nanpercentile(relc_b[1:, e], 97.5))
                row[f"far_{name}"] = float(far_b[0, e])
                row[f"frr_{name}"] = float(frr_b[0, e])
                row[f"dbal_{name}"] = float(dbal_b[0, e])
                row[f"dbal_{name}_lo"] = float(np.nanpercentile(dbal_b[1:, e], 2.5))
                row[f"dbal_{name}_hi"] = float(np.nanpercentile(dbal_b[1:, e], 97.5))
            for lname in LAMBDA_NAMES:
                row[f"mean_{lname}"] = float(np.mean(cols[lname][idx]))
            out_rows.append(row)
        return out_rows

    with warnings.catch_warnings():
        # Slices with no harmful (or no beneficial) candidates have undefined sign-error rates (kept as NaN)
        warnings.simplefilter("ignore", category=RuntimeWarning)
        by_mode = _slice_rows(pool_mode=False)
        pooled = _slice_rows(pool_mode=True)
    _write_csv(output_dir / "temporal_summary_by_mode.csv", by_mode)
    _write_csv(output_dir / "temporal_summary_pooled.csv", pooled)

    report = render_temporal_report(pooled, n_seed_dirs=n_seed_dirs, n_rows=int(n_rows), n_boot=n_boot)
    (output_dir / "temporal_report.md").write_text(report)
    (output_dir / "aggregate_meta.json").write_text(json.dumps({**agg_meta, "n_rows": int(n_rows), "n_boot": n_boot}, indent=2) + "\n")
    return {
        "n_seeds": n_seed_dirs,
        "n_rows": int(n_rows),
        "pooled": pooled,
        "agg_meta": agg_meta,
        "report_path": str(output_dir / "temporal_report.md"),
    }


PRACTICAL_RMSE_REDUCTION = 0.10


def _primary_verdict(pooled: list[dict[str, Any]], primary_kl: float) -> list[str]:
    """Evaluate the pre-specified question on the primary slice and list the crossover batch sizes.

    An estimator counts only if it beats both T2-free baselines on the same batches: G1 and
    `cov_i2` (shrunk I2). Two thresholds are reported: both CIs exclude zero, and additionally a
    point RMSE reduction of at least `PRACTICAL_RMSE_REDUCTION` against both baselines.
    """
    prim = [
        r for r in pooled
        if r["reward"] == "additive" and r["adv_kind"] == "mc" and abs(r["kl_target"] - primary_kl) < 1e-12 and r["horizon"] >= 16
    ]
    cells = sorted({(r["size"], r["horizon"]) for r in prim})

    def _crossover(size: str, h: int, min_reduction: float) -> tuple[int, str, float, float] | None:
        cell = sorted((r for r in prim if r["size"] == size and r["horizon"] == h), key=lambda r: r["batch_size"])
        for r in cell:
            ok = [
                (max(r[f"rel_{e}"], r[f"relc_{e}"]), e) for e in T2_ESTIMATORS
                if np.isfinite(r[f"rel_{e}_hi"]) and r[f"rel_{e}_hi"] < 0.0
                and np.isfinite(r[f"relc_{e}_hi"]) and r[f"relc_{e}_hi"] < 0.0
                and max(r[f"rel_{e}"], r[f"relc_{e}"]) <= -min_reduction
                and not (r[f"dbal_{e}_lo"] > 0.0)
            ]
            if ok:
                _, e = min(ok)
                return (r["batch_size"], e, r[f"rel_{e}"], r[f"relc_{e}"])
        return None

    def _fmt(found: tuple[int, str, float, float] | None) -> str:
        if found is None:
            return "none"
        return f"B={found[0]} (`{found[1]}`: {100 * found[2]:+.1f}% vs G1, {100 * found[3]:+.1f}% vs `cov_i2`)"

    lines = [
        f"| Size | H | Smallest B: both CIs exclude zero | Smallest B: also at least {100 * PRACTICAL_RMSE_REDUCTION:.0f}% lower RMSE than both |",
        "|---|---:|---|---|",
    ]
    stat_pass = bool(cells)
    prac_pass = bool(cells)
    for size, h in cells:
        stat = _crossover(size, h, 0.0)
        prac = _crossover(size, h, PRACTICAL_RMSE_REDUCTION)
        stat_pass = stat_pass and stat is not None and stat[0] <= 256
        prac_pass = prac_pass and prac is not None and prac[0] <= 256
        lines.append(f"| {size} | {h} | {_fmt(stat)} | {_fmt(prac)} |")
    return [
        "**Does a T2 estimator beat both G1 and shrunk-I2 (`cov_i2`) at B <= 256 in every primary cell? "
        f"{'YES' if stat_pass else 'NO'}.**",
        "",
        f"**By at least {100 * PRACTICAL_RMSE_REDUCTION:.0f}% (practical threshold)? {'YES' if prac_pass else 'NO'}.**",
        "",
        f"The search runs over {len(T2_ESTIMATORS)} T2 estimators and all batch sizes without a multiplicity correction; "
        "treat a pass at the first threshold alone as screening evidence. Both advantage kinds use the exact old value "
        "function as baseline, so even the MC rows are a best case relative to a learned critic.",
        "",
        *lines,
    ]


def render_temporal_report(pooled: list[dict[str, Any]], *, n_seed_dirs: int, n_rows: int, n_boot: int) -> str:
    """Markdown report: pre-specified verdict, then RMSE-vs-G1 tables by horizon and batch size."""
    kls = sorted({r["kl_target"] for r in pooled})
    primary_kl = 0.03 if any(abs(k - 0.03) < 1e-12 for k in kls) else kls[len(kls) // 2]
    lines = [
        "# Experiment E: finite-sample test of the cross-time second-order term T2",
        "",
        f"- Seeds pooled: **{n_seed_dirs}**; candidate rows: **{n_rows}**; bootstrap: {n_boot} resamples clustered by MDP.",
        "- Every estimate is scored against the exact `Delta J`. Candidates are independent of the batch.",
        "- Cells show RMSE change relative to G1 on the same batches; `*` marks a 95% CI that excludes zero.",
        "- `cov_i2` shrinks I2 only (the current plan); `cov_s2` shrinks `I2 + T2` jointly; `cov_sep` shrinks each separately.",
        "- `_d90` / `_d50` use a lookback decay of 0.9 / 0.5 inside T2; their exact-limit columns show the truncation bias.",
        "",
        "## 1. Pre-specified question",
        "",
        f"Primary slice: additive rewards, MC advantages, `KL = {primary_kl:g}`, `H >= 16`, transition modes pooled.",
        "",
        *_primary_verdict(pooled, primary_kl),
        "",
        "## 2. RMSE change versus G1",
        "",
    ]

    def _cell(r: dict[str, Any], e: str) -> str:
        star = "*" if (r[f"rel_{e}_hi"] < 0.0 or r[f"rel_{e}_lo"] > 0.0) else ""
        return f"{100 * r[f'rel_{e}']:+.0f}%{star}"

    shown = ("g2", "cov_i2", "g2t", "cov_s2", "cov_sep", "g2t_d90", "cov_s2_d90", "g2t_d50", "cov_s2_d50", "pdis")
    for adv in ("mc", "exact"):
        for reward in ("additive", "coupled"):
            for size in sorted({r["size"] for r in pooled}):
                sub = [
                    r for r in pooled
                    if r["adv_kind"] == adv and r["reward"] == reward and r["size"] == size and abs(r["kl_target"] - primary_kl) < 1e-12
                ]
                if not sub:
                    continue
                label = "MC advantages" if adv == "mc" else "exact advantages (optimistic)"
                lines.extend([
                    f"### {reward} rewards, {label}, size `{size}`, `KL = {primary_kl:g}`",
                    "",
                    "| H | B | RMSE G1 | exact limit: `g2` / `g2t` / `g2t_d90` / `g2t_d50` | " + " | ".join(f"`{e}`" for e in shown)
                    + " | bal. sign err G1 | `cov_s2` change | `cov_s2_d50` change |",
                    "|---:|---:|---:|---:|" + "---:|" * len(shown) + "---:|---:|---:|",
                ])
                for r in sorted(sub, key=lambda r: (r["horizon"], r["batch_size"])):
                    ex = " / ".join(
                        f"{100 * (r[f'exact_rmse_{m_}'] / r['exact_rmse_g1'] - 1.0):+.0f}%" if r["exact_rmse_g1"] > 0 else "—"
                        for m_ in ("g2", "g2t", "g2t_d90", "g2t_d50")
                    )
                    bal_g1 = 0.5 * (r["far_g1"] + r["frr_g1"])
                    lines.append(
                        f"| {r['horizon']} | {r['batch_size']} | {r['rmse_g1']:.5f} | {ex} | "
                        + " | ".join(_cell(r, e) for e in shown)
                        + f" | {100 * bal_g1:.1f}% | {100 * r['dbal_cov_s2']:+.1f} pt | {100 * r['dbal_cov_s2_d50']:+.1f} pt |"
                    )
                lines.append("")

    lines.extend([
        "## 3. Step-size sensitivity (additive rewards, MC advantages, `cov_s2` RMSE change versus G1)",
        "",
        "| Size | H | B | " + " | ".join(f"KL={k:g}" for k in kls) + " |",
        "|---|---:|---:|" + "---:|" * len(kls),
    ])
    sens = [r for r in pooled if r["adv_kind"] == "mc" and r["reward"] == "additive"]
    for size, h, b in sorted({(r["size"], r["horizon"], r["batch_size"]) for r in sens}):
        cells = []
        for k in kls:
            m = [r for r in sens if r["size"] == size and r["horizon"] == h and r["batch_size"] == b and abs(r["kl_target"] - k) < 1e-12]
            cells.append(_cell(m[0], "cov_s2") if m else "—")
        lines.append(f"| {size} | {h} | {b} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    import csv

    if not rows:
        return
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for r in rows:
            writer.writerow({k: (f"{v:.8g}" if isinstance(v, float) else v) for k, v in r.items()})


def main() -> None:
    p = argparse.ArgumentParser(description="Cross-time second-order term T2: exact check and finite-sample sweep.")
    sub = p.add_subparsers(dest="command", required=True)

    p_exact = sub.add_parser("exact", help="Exact multi-seed comparison of second-order surrogates vs Delta J.")
    p_exact.add_argument("--output", type=Path, default=Path("results/pr42_temporal_exact"))
    p_exact.add_argument("--seeds", type=int, default=8)
    p_exact.add_argument("--mdps", type=int, default=12)

    p_run = sub.add_parser("run", help="Finite-sample sweep for one seed (one job-array task).")
    p_run.add_argument("--output", type=Path, required=True, help="Run directory; writes into <output>/seed_<seed>.")
    p_run.add_argument("--seed", type=int, required=True)
    p_run.add_argument("--preset", choices=sorted(PRESETS), default="full")
    p_run.add_argument("--code-version", type=str, default="")

    p_agg = sub.add_parser("aggregate", help="Pool seed_* outputs into summary tables and a report.")
    p_agg.add_argument("--input", type=Path, required=True)
    p_agg.add_argument("--output", type=Path, default=None)
    p_agg.add_argument("--bootstrap", type=int, default=500)
    p_agg.add_argument("--seed", type=int, default=0)
    p_agg.add_argument("--expected-seeds", type=int, default=None)
    p_agg.add_argument("--allow-mixed-meta", action="store_true")

    args = p.parse_args()
    if args.command == "exact":
        res = run_exact_temporal_check(args.output, seeds=tuple(range(args.seeds)), n_mdps_per_cell=args.mdps)
        print(f"Wrote exact T2 comparison to {res['report_path']}")
    elif args.command == "run":
        out = args.output / f"seed_{args.seed}"
        meta = run_temporal_finite_sample(out, seed=args.seed, config=PRESETS[args.preset], code_version=args.code_version)
        print(f"Wrote {meta['n_rows']} rows to {out} in {meta['runtime_s']:.1f}s")
    else:
        out = args.output if args.output is not None else args.input / "analysis"
        res = summarize_temporal_runs(
            args.input,
            out,
            n_boot=args.bootstrap,
            seed=args.seed,
            expected_seeds=args.expected_seeds,
            allow_mixed_meta=args.allow_mixed_meta,
        )
        print(f"Pooled {res['n_seeds']} seeds ({res['n_rows']} rows) into {res['report_path']}")


if __name__ == "__main__":
    main()
