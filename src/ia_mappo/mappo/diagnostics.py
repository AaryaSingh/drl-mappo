"""Passive joint-transition alignment and surrogate diagnostics for JaxMARL MAPPO."""
from __future__ import annotations

from functools import lru_cache
import math
import time
import tracemalloc
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from ..crossfit import crossfit_shrinkage
from ..moments import PairedRunningStats, batch_moments, joint_is_diagnostics
from ..shrinkage import predict_practical_shrinkage


def unflatten_actor_axis(arr: np.ndarray, num_agents: int, num_envs: int) -> np.ndarray:
    """Convert `(T, NUM_ACTORS, ...)` (`agent * E + env`) to aligned `(T, NUM_ENVS, NUM_AGENTS, ...)`."""
    a = np.asarray(arr)
    if a.ndim < 2 or a.shape[1] != num_agents * num_envs:
        raise ValueError(f"Expected axis 1 == {num_agents * num_envs}, got shape {a.shape}")
    reshaped = a.reshape((a.shape[0], num_agents, num_envs) + a.shape[2:])
    return np.swapaxes(reshaped, 1, 2)


@lru_cache(maxsize=16)
def _compiled_actor_sequence_fn(apply_fn: Any, use_avail_actions: bool):
    """Cache compiled unshuffled actor sequence evaluator across epochs/updates."""

    @jax.jit
    def _forward(params, ih, obs, done, action, avail):
        ac_in = (obs, done, avail) if use_avail_actions else (obs, done)
        _, pi = apply_fn(params, ih, ac_in)
        return pi.logits, pi.log_prob(action)

    return _forward


def _eval_actor_sequence_logits(
    actor_network: Any,
    actor_params: Any,
    init_hstate: jax.Array,
    traj_batch: Any,
    use_avail_actions: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Re-evaluate actor policy over unshuffled sequence, preserving GRU carry & done resets."""
    fn = _compiled_actor_sequence_fn(actor_network.apply, bool(use_avail_actions))
    logits, logp = fn(
        actor_params,
        init_hstate,
        traj_batch.obs,
        traj_batch.done,
        traj_batch.action,
        traj_batch.avail_actions,
    )
    return np.asarray(logits, dtype=np.float64), np.asarray(logp, dtype=np.float64)


def compute_shared_team_gae(
    rewards_ten: np.ndarray,
    values_ten: np.ndarray,
    last_val_en: np.ndarray,
    global_done_te: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute canonical `(T, E)` team GAE from agent-averaged rewards & centralized values."""
    r_team = np.mean(rewards_ten, axis=-1)
    v_team = np.mean(values_ten, axis=-1)
    lv_team = np.mean(last_val_en, axis=-1)
    d_te = global_done_te.astype(np.float64)

    t_steps, n_envs = r_team.shape
    adv = np.zeros((t_steps, n_envs), dtype=np.float64)
    gae = np.zeros((n_envs,), dtype=np.float64)
    next_v = lv_team.astype(np.float64)
    for t in range(t_steps - 1, -1, -1):
        nonterm = 1.0 - d_te[t]
        delta = r_team[t] + gamma * next_v * nonterm - v_team[t]
        gae = delta + gamma * gae_lambda * nonterm * gae
        adv[t] = gae
        next_v = v_team[t]
    adv_std = float(np.std(adv))
    adv_norm = (adv - float(np.mean(adv))) / (adv_std + 1e-8)
    return adv, adv_norm


def categorical_kl_and_chi2(
    logits_old: np.ndarray,
    logits_new: np.ndarray,
    active: np.ndarray,
) -> dict[str, Any]:
    """Compute per-agent/team forward KL(old || new) and categorical chi^2 sum over active agents."""
    lo = np.asarray(logits_old, dtype=np.float64)
    ln = np.asarray(logits_new, dtype=np.float64)
    act = np.asarray(active, dtype=bool)
    lo_m = lo - np.max(lo, axis=-1, keepdims=True)
    ln_m = ln - np.max(ln, axis=-1, keepdims=True)
    log_p = lo_m - np.log(np.sum(np.exp(lo_m), axis=-1, keepdims=True))
    log_q = ln_m - np.log(np.sum(np.exp(ln_m), axis=-1, keepdims=True))
    p = np.exp(log_p)
    q = np.exp(log_q)

    # Zero-probability (unavailable) actions contribute 0 to KL = sum p * (log p - log q)
    valid_p = p > 1e-12
    kl_terms = np.where(valid_p, p * (log_p - np.where(valid_p, log_q, 0.0)), 0.0)
    agent_kl = np.maximum(0.0, np.sum(kl_terms, axis=-1)) * act

    # Chi-squared divergence sum_{i} sum_{a: p>0} p(a)^2 / q(a) - 1
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ratio_sq = np.where(valid_p, (p * p) / np.maximum(q, 1e-30), 0.0)
        agent_chi2 = np.maximum(0.0, np.sum(ratio_sq, axis=-1) - 1.0) * act
        # Detect support violations q == 0 where p > 1e-12
        support_bad = np.any(valid_p & (q <= 1e-12), axis=-1) & act
    agent_chi2_safe = np.where(support_bad | ~np.isfinite(agent_chi2), np.nan, agent_chi2)

    team_kl = np.sum(agent_kl, axis=-1)
    n_act_per_te = np.maximum(np.sum(act, axis=-1), 1)
    mean_agent_kl_te = team_kl / n_act_per_te
    max_agent_kl_te = np.max(agent_kl, axis=-1)
    act_kl_std = np.sqrt(np.maximum(0.0, np.sum(((agent_kl - mean_agent_kl_te[..., None]) ** 2) * act, axis=-1) / n_act_per_te))
    kl_cv_te = np.zeros_like(mean_agent_kl_te)
    np.divide(act_kl_std, mean_agent_kl_te, out=kl_cv_te, where=mean_agent_kl_te > 1e-15)

    chi2_team = np.sum(agent_chi2_safe, axis=-1)
    chi2_fin = chi2_team[np.isfinite(chi2_team)]
    return {
        "team_kl_mean": float(np.mean(team_kl)),
        "mean_agent_kl": float(np.mean(mean_agent_kl_te)),
        "max_agent_kl": float(np.mean(max_agent_kl_te)),
        "agent_kl_cv": float(np.mean(kl_cv_te)),
        "chi2_sum_mean": float(np.mean(chi2_fin)) if chi2_fin.size > 0 else float("nan"),
        "chi2_valid_frac": float(np.mean(np.isfinite(chi2_team))),
    }


def _safe_ratio_decomposition(
    old_logp: np.ndarray,
    new_logp: np.ndarray,
    advantage: np.ndarray,
    active: np.ndarray,
    clip_eps: float,
) -> dict[str, Any]:
    """Compute overflow-safe G1, I2, G2, PPO clipping, and full Joint IS diagnostics."""
    log_r = np.zeros_like(old_logp, dtype=np.float64)
    np.subtract(new_logp, old_logp, out=log_r, where=active)
    with np.errstate(over="ignore", invalid="ignore"):
        r_agent = np.exp(log_r)
        u = np.expm1(log_r)
    if not (np.isfinite(u).all() and np.isfinite(r_agent).all()):
        return {"valid_first_second": False}

    prefix = np.cumsum(u, axis=-1)[..., :-1]
    g1_te = advantage * np.sum(u, axis=-1)
    pair_te = advantage * np.sum(prefix * u[..., 1:], axis=-1)
    jis = joint_is_diagnostics(np.where(active, old_logp, 0.0), np.where(active, new_logp, 0.0), advantage)

    act_f = active.astype(np.float64)
    n_act = max(1.0, float(np.sum(act_f)))
    clip_frac = float(np.sum((np.abs(r_agent - 1.0) > clip_eps) * act_f) / n_act)
    return {
        "valid_first_second": True,
        "g1_te": g1_te,
        "pair_te": pair_te,
        "clip_frac": clip_frac,
        "max_abs_log_ratio": float(np.max(np.abs(log_r))),
        "max_agent_ratio": float(np.max(r_agent)),
        "jis": jis,
    }


def _summarize_shrinkage_on_arrays(g1_arr: np.ndarray, pair_arr: np.ndarray, prefix: str) -> dict[str, float]:
    """Compute fixed, naive, pp, cov_pp, and cf_half/cf_full shrinkage estimates cleanly."""
    if g1_arr.size < 4:
        mom = batch_moments(g1_arr, pair_arr)
        out: dict[str, float] = {
            f"{prefix}g1": mom.g1_hat,
            f"{prefix}pair": mom.i2_hat,
            f"{prefix}g2": mom.g1_hat + mom.i2_hat,
            f"{prefix}v1": mom.v1,
            f"{prefix}v2": mom.v2,
            f"{prefix}c12": mom.c12,
            f"{prefix}sigma1_sq": mom.sigma1_sq_hat,
            f"{prefix}sigma2_sq": mom.sigma2_sq_hat,
            f"{prefix}sigma12": mom.sigma12_hat,
            f"{prefix}g1_se": math.sqrt(mom.sigma1_sq_hat),
            f"{prefix}g2_se": math.sqrt(max(0.0, mom.sigma1_sq_hat + mom.sigma2_sq_hat + 2.0 * mom.sigma12_hat)),
        }
        for meth in ("naive", "pp", "cov_pp"):
            est = predict_practical_shrinkage(mom.g1_hat, mom.i2_hat, mom.sigma1_sq_hat, mom.sigma2_sq_hat, mom.sigma12_hat, method=meth)
            out[f"{prefix}lam_{meth}"] = est.lam
            out[f"{prefix}g_{meth}"] = est.gain_hat
            out[f"{prefix}se_{meth}"] = est.se_hat
        for cf_m in ("cf_half", "cf_full"):
            out[f"{prefix}lam_{cf_m}_cov"] = float("nan")
            out[f"{prefix}g_{cf_m}_cov"] = float("nan")
            out[f"{prefix}se_{cf_m}_cov"] = float("nan")
        return out

    acc = PairedRunningStats()
    acc.update(g1_arr, pair_arr)
    mom = acc.finalize()
    out = {
        f"{prefix}g1": mom.g1_hat,
        f"{prefix}pair": mom.i2_hat,
        f"{prefix}g2": mom.g1_hat + mom.i2_hat,
        f"{prefix}v1": mom.v1,
        f"{prefix}v2": mom.v2,
        f"{prefix}c12": mom.c12,
        f"{prefix}sigma1_sq": mom.sigma1_sq_hat,
        f"{prefix}sigma2_sq": mom.sigma2_sq_hat,
        f"{prefix}sigma12": mom.sigma12_hat,
        f"{prefix}g1_se": math.sqrt(mom.sigma1_sq_hat),
        f"{prefix}g2_se": math.sqrt(max(0.0, mom.sigma1_sq_hat + mom.sigma2_sq_hat + 2.0 * mom.sigma12_hat)),
    }
    for fixed_l, lbl in ((0.25, "fixed_025"), (0.50, "fixed_050"), (0.75, "fixed_075")):
        fe = predict_practical_shrinkage(
            mom.g1_hat, mom.i2_hat, mom.sigma1_sq_hat, mom.sigma2_sq_hat, mom.sigma12_hat, method="fixed", fixed_val=fixed_l
        )
        out[f"{prefix}g_{lbl}"] = fe.gain_hat
        out[f"{prefix}se_{lbl}"] = fe.se_hat
    for meth in ("naive", "pp", "cov_pp"):
        est = predict_practical_shrinkage(
            mom.g1_hat, mom.i2_hat, mom.sigma1_sq_hat, mom.sigma2_sq_hat, mom.sigma12_hat, method=meth
        )
        out[f"{prefix}lam_{meth}"] = est.lam
        out[f"{prefix}g_{meth}"] = est.gain_hat
        out[f"{prefix}se_{meth}"] = est.se_hat
    for cf_m in ("cf_half", "cf_full"):
        cf = crossfit_shrinkage(g1_arr, pair_arr, mode=cf_m, cov_aware=True)
        out[f"{prefix}lam_{cf_m}_cov"] = cf.lam_eff
        out[f"{prefix}g_{cf_m}_cov"] = cf.gain_hat
        out[f"{prefix}se_{cf_m}_cov"] = cf.se_plug_in
    return out


def compute_candidate_passive_diagnostics(
    *,
    actor_network: Any,
    base_actor_params: Any,
    cand_actor_params: Any,
    ac_init_hstate: jax.Array,
    traj_batch: Any,
    team_adv_raw: np.ndarray,
    team_adv_norm: np.ndarray,
    use_avail_actions: bool,
    num_agents: int,
    num_envs: int,
    clip_eps: float,
    measure_overhead: bool = False,
) -> dict[str, Any]:
    """Compute passive joint-policy diagnostics on intact `(T, E, N)` rollout tensors."""
    if measure_overhead:
        tracemalloc.start()
    t0 = time.perf_counter()

    old_logits_ta, old_logp_ta = _eval_actor_sequence_logits(
        actor_network, base_actor_params, ac_init_hstate, traj_batch, use_avail_actions
    )
    new_logits_ta, new_logp_ta = _eval_actor_sequence_logits(
        actor_network, cand_actor_params, ac_init_hstate, traj_batch, use_avail_actions
    )

    old_logp = unflatten_actor_axis(old_logp_ta, num_agents, num_envs)
    new_logp = unflatten_actor_axis(new_logp_ta, num_agents, num_envs)
    old_logits = unflatten_actor_axis(old_logits_ta, num_agents, num_envs)
    new_logits = unflatten_actor_axis(new_logits_ta, num_agents, num_envs)
    active = unflatten_actor_axis(np.asarray(traj_batch.active), num_agents, num_envs).astype(bool)

    kl_info = categorical_kl_and_chi2(old_logits, new_logits, active)

    out: dict[str, Any] = {
        **kl_info,
        "num_agents": int(num_agents),
        "num_envs": int(num_envs),
        "horizon_t": int(old_logp.shape[0]),
        "n_transitions": int(old_logp.shape[0] * num_envs),
        "active_agent_frac": float(np.mean(active)),
        "old_logp_replay_max_diff": float(np.max(np.abs(old_logp_ta - np.asarray(traj_batch.log_prob, dtype=np.float64)))),
    }

    for adv_label, adv_arr in [("raw_", team_adv_raw), ("norm_", team_adv_norm)]:
        decomp = _safe_ratio_decomposition(old_logp, new_logp, adv_arr, active, clip_eps=clip_eps)
        if not decomp["valid_first_second"]:
            raise FloatingPointError(f"Non-finite first/second-order ratio under {adv_label}")
        if adv_label == "raw_":
            jis = decomp["jis"]
            out["clip_frac_unshuffled"] = decomp["clip_frac"]
            out["max_abs_log_ratio"] = decomp["max_abs_log_ratio"]
            out["max_agent_ratio"] = decomp["max_agent_ratio"]
            out["joint_is_valid"] = bool(jis["joint_is_valid"])
            out["max_joint_ratio"] = float(jis["max_joint_ratio"])
            out["extreme_weight_frac"] = float(jis["extreme_weight_frac"])
            out["ess_fraction"] = float(jis["ess_fraction"])

        out[f"{adv_label}joint_is"] = float(decomp["jis"]["joint_is_mean"])
        out[f"{adv_label}joint_is_se"] = float(decomp["jis"]["joint_is_se"])

        g1_te = decomp["g1_te"]
        pair_te = decomp["pair_te"]
        # 1. Naive transition-level aggregation across T * E
        out.update(_summarize_shrinkage_on_arrays(g1_te.ravel(), pair_te.ravel(), prefix=f"{adv_label}trans_"))
        # 2. Trajectory/env-cluster aggregation across E parallel environments (autocorrelation-robust)
        g1_env = np.mean(g1_te, axis=0)
        pair_env = np.mean(pair_te, axis=0)
        out.update(_summarize_shrinkage_on_arrays(g1_env, pair_env, prefix=f"{adv_label}env_"))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    out["diag_runtime_ms"] = float(elapsed_ms)
    if measure_overhead:
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        out["diag_peak_kb"] = float(peak_bytes / 1024.0)
    else:
        out["diag_peak_kb"] = float("nan")
    return out
