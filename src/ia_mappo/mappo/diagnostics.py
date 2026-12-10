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

from ..crossfit import crossfit_from_split_moments, crossfit_shrinkage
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


def compute_shared_team_mc_advantages(
    rewards_ten: np.ndarray,
    values_ten: np.ndarray,
    last_val_en: np.ndarray,
    global_done_te: np.ndarray,
    gamma: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute baseline-centered empirical MC return advantages (GAE lambda=1.0).

    Because V_old(s_t) is state-only and E_{a~old}[U(a)|s_t] = 0, subtracting V_old(s_t)
    introduces zero bias on completed episodes while reducing variance. Also returns the
    fraction of (t, e) transitions belonging to episodes that terminated within the rollout.
    """
    adv_mc, adv_mc_norm = compute_shared_team_gae(
        rewards_ten=rewards_ten,
        values_ten=values_ten,
        last_val_en=last_val_en,
        global_done_te=global_done_te,
        gamma=gamma,
        gae_lambda=1.0,
    )
    d_te = np.asarray(global_done_te, dtype=bool)
    t_steps, n_envs = d_te.shape
    completed = np.zeros((t_steps, n_envs), dtype=bool)
    for e in range(n_envs):
        done_idx = np.flatnonzero(d_te[:, e])
        if done_idx.size > 0:
            completed[: int(done_idx[-1]) + 1, e] = True
    completed_frac = float(np.mean(completed)) if completed.size > 0 else 0.0
    return adv_mc, adv_mc_norm, completed_frac


def episode_segment_pseudo_values(
    g1_te: np.ndarray,
    pair_te: np.ndarray,
    global_done_te: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Build cluster-robust ratio pseudo-observations across episode segments.

    Segments are split per environment at `global_done_te[t, e] == True` (plus any trailing
    segment). For segment c with transition sums (S_x,c, S_y,c) and length L_c (mean length
    L_bar = T*E / C), define:
        x_tilde_c = x_bar + (S_x,c - L_c * x_bar) / L_bar
        y_tilde_c = y_bar + (S_y,c - L_c * y_bar) / L_bar
    so sample means equal the exact transition means, ddof=1 variance/covariance divided by C
    matches the cluster-robust ratio estimator, equal-length episodes reduce to exact episode
    means, all-False done reduces to env-level grouping, and all-True done reduces to
    transition-level IID grouping.
    """
    g1 = np.asarray(g1_te, dtype=np.float64)
    pair = np.asarray(pair_te, dtype=np.float64)
    dones = np.asarray(global_done_te, dtype=bool)
    if g1.shape != pair.shape or g1.shape != dones.shape or g1.ndim != 2:
        raise ValueError(f"Expected identical 2D (T, E) arrays, got {g1.shape}, {pair.shape}, {dones.shape}")

    t_steps, n_envs = g1.shape
    sx_list: list[float] = []
    sy_list: list[float] = []
    len_list: list[int] = []
    for e in range(n_envs):
        start = 0
        for t in range(t_steps):
            if dones[t, e]:
                end = t + 1
                sx_list.append(float(np.sum(g1[start:end, e])))
                sy_list.append(float(np.sum(pair[start:end, e])))
                len_list.append(end - start)
                start = end
        if start < t_steps:
            sx_list.append(float(np.sum(g1[start:t_steps, e])))
            sy_list.append(float(np.sum(pair[start:t_steps, e])))
            len_list.append(t_steps - start)

    n_seg = len(len_list)
    sx = np.asarray(sx_list, dtype=np.float64)
    sy = np.asarray(sy_list, dtype=np.float64)
    lens = np.asarray(len_list, dtype=np.float64)
    l_bar = float(t_steps * n_envs) / float(n_seg)
    x_bar = float(np.mean(g1))
    y_bar = float(np.mean(pair))
    x_tilde = x_bar + (sx - lens * x_bar) / l_bar
    y_tilde = y_bar + (sy - lens * y_bar) / l_bar
    return x_tilde, y_tilde, n_seg


def episode_segment_crossfit_folds(
    g1_te: np.ndarray,
    pair_te: np.ndarray,
    global_done_te: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split independent environments first, then compute fold-isolated episode pseudo-values."""
    g1 = np.asarray(g1_te, dtype=np.float64)
    pair = np.asarray(pair_te, dtype=np.float64)
    dones = np.asarray(global_done_te, dtype=bool)
    n_envs = g1.shape[1]
    e_split = n_envs // 2
    if e_split < 1 or (n_envs - e_split) < 1:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty, empty
    x_a, y_a, _ = episode_segment_pseudo_values(g1[:, :e_split], pair[:, :e_split], dones[:, :e_split])
    x_b, y_b, _ = episode_segment_pseudo_values(g1[:, e_split:], pair[:, e_split:], dones[:, e_split:])
    return x_a, y_a, x_b, y_b


def categorical_kl_and_chi2(
    logits_old: np.ndarray,
    logits_new: np.ndarray,
    active: np.ndarray,
) -> dict[str, Any]:
    """Compute per-agent/team forward KL(old || new) and E_old[u_i^2] = chi^2(new || old)."""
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
    valid_q = q > 1e-12
    kl_terms = np.where(valid_p, p * (log_p - np.where(valid_p, log_q, 0.0)), 0.0)
    agent_kl = np.maximum(0.0, np.sum(kl_terms, axis=-1)) * act

    # Importance-ratio variance: E_old[u_i^2] = chi^2(new || old) = sum_{a: p>0} q(a)^2 / p(a) - 1
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ratio_sq = np.where(valid_p, (q * q) / np.where(valid_p, p, 1.0), 0.0)
        agent_chi2 = np.maximum(0.0, np.sum(ratio_sq, axis=-1) - 1.0) * act
        # Importance weights q/p lose support when q > 0 where p == 0
        support_bad = np.any(valid_q & (p <= 1e-12), axis=-1) & act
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


def _summarize_shrinkage_on_arrays(
    g1_arr: np.ndarray,
    pair_arr: np.ndarray,
    prefix: str,
    *,
    fold_arrays: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> dict[str, float]:
    """Compute fixed, naive, pp, cov_pp, asym_cov_pp, and fold-isolated cf_half/cf_full estimates."""
    if g1_arr.size < 4:
        mom = batch_moments(g1_arr, pair_arr)
    else:
        acc = PairedRunningStats()
        acc.update(g1_arr, pair_arr)
        mom = acc.finalize()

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
    for fixed_l, lbl in ((0.25, "fixed_025"), (0.50, "fixed_050"), (0.75, "fixed_075")):
        fe = predict_practical_shrinkage(
            mom.g1_hat, mom.i2_hat, mom.sigma1_sq_hat, mom.sigma2_sq_hat, mom.sigma12_hat, method="fixed", fixed_val=fixed_l
        )
        out[f"{prefix}g_{lbl}"] = fe.gain_hat
        out[f"{prefix}se_{lbl}"] = fe.se_hat
    cov_lam = 0.0
    for meth in ("naive", "pp", "cov_pp"):
        est = predict_practical_shrinkage(
            mom.g1_hat, mom.i2_hat, mom.sigma1_sq_hat, mom.sigma2_sq_hat, mom.sigma12_hat, method=meth
        )
        out[f"{prefix}lam_{meth}"] = est.lam
        out[f"{prefix}g_{meth}"] = est.gain_hat
        out[f"{prefix}se_{meth}"] = est.se_hat
        if meth == "cov_pp":
            cov_lam = est.lam
    # Asymmetric conservative shrinkage: shrink noisy synergy (I2 >= 0) without attenuating negative interaction (I2 < 0)
    lam_asym = 1.0 if mom.i2_hat < 0.0 else cov_lam
    asym_est = predict_practical_shrinkage(
        mom.g1_hat, mom.i2_hat, mom.sigma1_sq_hat, mom.sigma2_sq_hat, mom.sigma12_hat, method="fixed", fixed_val=lam_asym
    )
    out[f"{prefix}lam_asym_cov_pp"] = asym_est.lam
    out[f"{prefix}g_asym_cov_pp"] = asym_est.gain_hat
    out[f"{prefix}se_asym_cov_pp"] = asym_est.se_hat

    for cf_m in ("cf_half", "cf_full"):
        if fold_arrays is not None:
            fa_g1, fa_pair, fb_g1, fb_pair = fold_arrays
            if fa_g1.size >= 2 and fb_g1.size >= 2:
                mom_a = batch_moments(fa_g1, fa_pair)
                mom_b = batch_moments(fb_g1, fb_pair)
                cf = crossfit_from_split_moments(mom_a, mom_b, mom_all=mom, mode=cf_m, cov_aware=True)
                out[f"{prefix}lam_{cf_m}_cov"] = cf.lam_eff
                out[f"{prefix}g_{cf_m}_cov"] = cf.gain_hat
                out[f"{prefix}se_{cf_m}_cov"] = cf.se_plug_in
                continue
        elif g1_arr.size >= 4:
            cf = crossfit_shrinkage(g1_arr, pair_arr, mode=cf_m, cov_aware=True)
            out[f"{prefix}lam_{cf_m}_cov"] = cf.lam_eff
            out[f"{prefix}g_{cf_m}_cov"] = cf.gain_hat
            out[f"{prefix}se_{cf_m}_cov"] = cf.se_plug_in
            continue
        out[f"{prefix}lam_{cf_m}_cov"] = float("nan")
        out[f"{prefix}g_{cf_m}_cov"] = float("nan")
        out[f"{prefix}se_{cf_m}_cov"] = float("nan")
    return out


def compute_candidate_passive_diagnostics(
    *,
    actor_network: Any,
    base_actor_params: Any,
    cand_actor_params: Any,
    ac_init_hstate: jax.Array,
    traj_batch: Any,
    team_adv_raw: np.ndarray | None = None,
    team_adv_norm: np.ndarray | None = None,
    named_advantages: dict[str, np.ndarray] | None = None,
    global_done_te: np.ndarray | None = None,
    old_logits_logp_cache: tuple[np.ndarray, np.ndarray] | None = None,
    key_prefix: str = "",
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

    if old_logits_logp_cache is not None:
        old_logits_ta, old_logp_ta = old_logits_logp_cache
    else:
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
    if global_done_te is None:
        gd_te = unflatten_actor_axis(np.asarray(traj_batch.global_done), num_agents, num_envs)[:, :, 0].astype(bool)
    else:
        gd_te = np.asarray(global_done_te, dtype=bool)

    kl_info = categorical_kl_and_chi2(old_logits, new_logits, active)

    out: dict[str, Any] = {f"{key_prefix}{k}": v for k, v in kl_info.items()}
    out.update({
        f"{key_prefix}num_agents": int(num_agents),
        f"{key_prefix}num_envs": int(num_envs),
        f"{key_prefix}horizon_t": int(old_logp.shape[0]),
        f"{key_prefix}n_transitions": int(old_logp.shape[0] * num_envs),
        f"{key_prefix}active_agent_frac": float(np.mean(active)),
        f"{key_prefix}old_logp_replay_max_diff": float(
            np.max(np.abs(old_logp_ta - np.asarray(traj_batch.log_prob, dtype=np.float64)))
        ),
    })

    if named_advantages is not None:
        adv_items = list(named_advantages.items())
    else:
        if team_adv_raw is None or team_adv_norm is None:
            raise ValueError("Provide either named_advantages or both team_adv_raw and team_adv_norm")
        adv_items = [("raw_", team_adv_raw), ("norm_", team_adv_norm)]

    for idx_adv, (adv_label, adv_arr) in enumerate(adv_items):
        full_label = f"{key_prefix}{adv_label}"
        decomp = _safe_ratio_decomposition(old_logp, new_logp, adv_arr, active, clip_eps=clip_eps)
        if not decomp["valid_first_second"]:
            raise FloatingPointError(f"Non-finite first/second-order ratio under {full_label}")
        if idx_adv == 0:
            jis = decomp["jis"]
            out[f"{key_prefix}clip_frac_unshuffled"] = decomp["clip_frac"]
            out[f"{key_prefix}max_abs_log_ratio"] = decomp["max_abs_log_ratio"]
            out[f"{key_prefix}max_agent_ratio"] = decomp["max_agent_ratio"]
            out[f"{key_prefix}joint_is_valid"] = bool(jis["joint_is_valid"])
            out[f"{key_prefix}max_joint_ratio"] = float(jis["max_joint_ratio"])
            out[f"{key_prefix}extreme_weight_frac"] = float(jis["extreme_weight_frac"])
            out[f"{key_prefix}ess_fraction"] = float(jis["ess_fraction"])

        out[f"{full_label}joint_is"] = float(decomp["jis"]["joint_is_mean"])
        out[f"{full_label}joint_is_se"] = float(decomp["jis"]["joint_is_se"])

        g1_te = decomp["g1_te"]
        pair_te = decomp["pair_te"]
        e_split = g1_te.shape[1] // 2
        trans_folds = (
            (
                g1_te[:, :e_split].ravel(),
                pair_te[:, :e_split].ravel(),
                g1_te[:, e_split:].ravel(),
                pair_te[:, e_split:].ravel(),
            )
            if e_split >= 1 and (g1_te.shape[1] - e_split) >= 1
            else None
        )
        # 1. Naive transition-level aggregation (cross-fit split by independent env halves)
        out.update(
            _summarize_shrinkage_on_arrays(
                g1_te.ravel(), pair_te.ravel(), prefix=f"{full_label}trans_", fold_arrays=trans_folds
            )
        )
        # 2. Parallel-environment cluster aggregation across E envs
        g1_env = np.mean(g1_te, axis=0)
        pair_env = np.mean(pair_te, axis=0)
        out.update(_summarize_shrinkage_on_arrays(g1_env, pair_env, prefix=f"{full_label}env_"))
        # 3. Episode-segment cluster-robust ratio aggregation across completed/truncated episodes
        #    with strictly environment-isolated cross-fitting folds (no global mean leakage across folds)
        g1_ep, pair_ep, n_seg = episode_segment_pseudo_values(g1_te, pair_te, gd_te)
        ep_folds = episode_segment_crossfit_folds(g1_te, pair_te, gd_te)
        if idx_adv == 0:
            out[f"{key_prefix}n_episode_segments"] = int(n_seg)
        out.update(_summarize_shrinkage_on_arrays(g1_ep, pair_ep, prefix=f"{full_label}ep_", fold_arrays=ep_folds))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    out[f"{key_prefix}diag_runtime_ms"] = float(elapsed_ms)
    if measure_overhead:
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        out[f"{key_prefix}diag_peak_kb"] = float(peak_bytes / 1024.0)
    else:
        out[f"{key_prefix}diag_peak_kb"] = float("nan")
    return out


def _masked_moments(
    old_logp: np.ndarray,
    new_logp: np.ndarray,
    logits_old: np.ndarray,
    logits_new: np.ndarray,
    team_adv_raw: np.ndarray,
    active: np.ndarray,
    step_mask: np.ndarray,
    clip_eps: float,
) -> dict[str, float]:
    """Compute surrogate diagnostics restricted to a boolean `(T, E)` step mask."""
    if not np.any(step_mask):
        return {
            "n_steps_used": 0,
            "team_kl_mean": float("nan"),
            "g1": float("nan"),
            "i2": float("nan"),
            "g2": float("nan"),
            "cov_pp": float("nan"),
        }
    act_masked = active & step_mask[..., None]
    kl = categorical_kl_and_chi2(logits_old, logits_new, act_masked)
    dec = _safe_ratio_decomposition(old_logp, new_logp, team_adv_raw, act_masked, clip_eps=clip_eps)
    w = step_mask.astype(np.float64)
    denom = float(np.sum(w))
    g1_vals = dec["g1_te"][step_mask]
    pair_vals = dec["pair_te"][step_mask]
    scale_kl = float(step_mask.size) / max(1.0, denom)
    if g1_vals.size >= 4:
        sm = _summarize_shrinkage_on_arrays(g1_vals, pair_vals, prefix="")
        g1_v, i2_v, g2_v, cov_pp_v = sm["g1"], sm["pair"], sm["g2"], sm["g_cov_pp"]
    else:
        mom = batch_moments(g1_vals, pair_vals)
        g1_v, i2_v = mom.g1_hat, mom.i2_hat
        g2_v = g1_v + i2_v
        cov_pp_v = g2_v
    return {
        "n_steps_used": int(denom),
        "team_kl_mean": float(kl["team_kl_mean"] * scale_kl),
        "g1": float(g1_v),
        "i2": float(i2_v),
        "g2": float(g2_v),
        "cov_pp": float(cov_pp_v),
    }


def compute_recurrent_conditioning_audit(
    *,
    actor_network: Any,
    base_actor_params: Any,
    cand_actor_params: Any,
    ac_init_hstate: jax.Array,
    traj_batch: Any,
    team_adv_raw: np.ndarray,
    use_avail_actions: bool,
    num_agents: int,
    num_envs: int,
    clip_eps: float,
    burnin_steps: int = 8,
) -> dict[str, dict[str, float]]:
    """Compare stored-carry, zero-carry, burn-in, and post-reset full-episode recurrent evaluations."""
    zero_h = jax.numpy.zeros_like(ac_init_hstate)

    old_l_st, old_lp_st = _eval_actor_sequence_logits(
        actor_network, base_actor_params, ac_init_hstate, traj_batch, use_avail_actions
    )
    new_l_st, new_lp_st = _eval_actor_sequence_logits(
        actor_network, cand_actor_params, ac_init_hstate, traj_batch, use_avail_actions
    )
    old_l_z, old_lp_z = _eval_actor_sequence_logits(
        actor_network, base_actor_params, zero_h, traj_batch, use_avail_actions
    )
    new_l_z, new_lp_z = _eval_actor_sequence_logits(
        actor_network, cand_actor_params, zero_h, traj_batch, use_avail_actions
    )

    old_lp_st4 = unflatten_actor_axis(old_lp_st, num_agents, num_envs)
    new_lp_st4 = unflatten_actor_axis(new_lp_st, num_agents, num_envs)
    old_l_st4 = unflatten_actor_axis(old_l_st, num_agents, num_envs)
    new_l_st4 = unflatten_actor_axis(new_l_st, num_agents, num_envs)

    old_lp_z4 = unflatten_actor_axis(old_lp_z, num_agents, num_envs)
    new_lp_z4 = unflatten_actor_axis(new_lp_z, num_agents, num_envs)
    old_l_z4 = unflatten_actor_axis(old_l_z, num_agents, num_envs)
    new_l_z4 = unflatten_actor_axis(new_l_z, num_agents, num_envs)

    active = unflatten_actor_axis(np.asarray(traj_batch.active), num_agents, num_envs).astype(bool)
    done_reset = unflatten_actor_axis(np.asarray(traj_batch.done), num_agents, num_envs).astype(bool)[:, :, 0]
    t_steps = old_lp_st4.shape[0]
    all_mask = np.ones((t_steps, num_envs), dtype=bool)

    burnin_k = min(max(0, int(burnin_steps)), max(0, t_steps - 1))
    burnin_mask = np.zeros((t_steps, num_envs), dtype=bool)
    burnin_mask[burnin_k:, :] = True
    seen_reset = np.cumsum(done_reset.astype(np.int32), axis=0) > 0

    stored_m = _masked_moments(
        old_lp_st4, new_lp_st4, old_l_st4, new_l_st4, team_adv_raw, active, all_mask, clip_eps
    )
    zero_m = _masked_moments(
        old_lp_z4, new_lp_z4, old_l_z4, new_l_z4, team_adv_raw, active, all_mask, clip_eps
    )
    burnin_st_m = _masked_moments(
        old_lp_st4, new_lp_st4, old_l_st4, new_l_st4, team_adv_raw, active, burnin_mask, clip_eps
    )
    post_reset_m = _masked_moments(
        old_lp_st4, new_lp_st4, old_l_st4, new_l_st4, team_adv_raw, active, seen_reset, clip_eps
    )

    cand_diff_st_vs_z = float(np.max(np.abs(new_lp_st4 - new_lp_z4)))
    old_diff_st_vs_z = float(np.max(np.abs(old_lp_st4 - old_lp_z4)))
    cand_diff_post_reset = (
        float(np.max(np.abs(new_lp_st4[seen_reset] - new_lp_z4[seen_reset]))) if np.any(seen_reset) else float("nan")
    )

    stored_m["max_cand_logp_diff_vs_zero"] = cand_diff_st_vs_z
    stored_m["max_old_logp_diff_vs_zero"] = old_diff_st_vs_z
    post_reset_m["max_cand_logp_diff_stored_vs_zero_post_reset"] = cand_diff_post_reset

    return {
        "stored_carry": stored_m,
        "zero_carry": zero_m,
        "burnin": burnin_st_m,
        "post_reset_full_episode": post_reset_m,
    }
