"""Hanabi complete-episode, mixed-checkpoint, cross-play, and OBL partner evaluation."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .baseline import ScannedRNN
from .eval import split_eval_keys, summarize_episode_completion


def _mean_and_se(vals: np.ndarray) -> tuple[float, float]:
    fin = vals[np.isfinite(vals)]
    if fin.size == 0:
        return float("nan"), float("nan")
    m = float(np.mean(fin))
    se = float(np.std(fin, ddof=1) / math.sqrt(float(fin.size))) if fin.size >= 2 else 0.0
    return m, se


def make_hanabi_pair_evaluator(
    env: Any,
    actor_net_0: Any,
    actor_net_1: Any,
    gru_dim_0: int,
    gru_dim_1: int,
    n_eval_envs: int,
    eval_steps: int = 128,
    deterministic: bool = False,
):
    """Build a JIT-compiled paired CRN evaluator for two Hanabi policies `(p0, p1)`."""
    if env.num_agents != 2:
        raise ValueError(f"Expected 2-player Hanabi, got num_agents={env.num_agents}")
    play_lo = int(env.hand_size)
    play_hi = int(2 * env.hand_size)

    @jax.jit
    def _init_pair(reset_key: jax.Array):
        reset_keys = jax.random.split(reset_key, n_eval_envs)
        obsv, env_state = jax.vmap(env.reset, in_axes=(0,))(reset_keys)
        h0 = ScannedRNN.initialize_carry(n_eval_envs, int(gru_dim_0))
        h1 = ScannedRNN.initialize_carry(n_eval_envs, int(gru_dim_1))
        last_done_0 = jnp.zeros((n_eval_envs,), dtype=bool)
        last_done_1 = jnp.zeros((n_eval_envs,), dtype=bool)
        return (env_state, obsv, last_done_0, last_done_1, h0, h1)

    @jax.jit
    def _chunk_pair(params_0: Any, params_1: Any, carry: Any, env_step_seed: jax.Array, act_seed: jax.Array):
        def _step_fn(c, keys_step):
            es, last_obs, d0, d1, c0, c1 = c
            k_act, k_env = keys_step
            k_a0, k_a1 = jax.random.split(k_act, 2)

            av = jax.vmap(env.get_avail_actions)(es.env_state)
            obs0 = last_obs["agent_0"][None, :, :]
            obs1 = last_obs["agent_1"][None, :, :]
            av0 = av["agent_0"][None, :, :]
            av1 = av["agent_1"][None, :, :]

            c0_next, pi0 = actor_net_0.apply(params_0, c0, (obs0, d0[None, :], av0))
            c1_next, pi1 = actor_net_1.apply(params_1, c1, (obs1, d1[None, :], av1))
            if deterministic:
                act0 = jnp.argmax(pi0.logits, axis=-1).squeeze(0)
                act1 = jnp.argmax(pi1.logits, axis=-1).squeeze(0)
            else:
                act0 = pi0.sample(seed=k_a0).squeeze(0)
                act1 = pi1.sample(seed=k_a1).squeeze(0)

            active0 = jnp.sum(av["agent_0"] > 0.0, axis=-1) > 1
            active1 = jnp.sum(av["agent_1"] > 0.0, axis=-1) > 1
            # Inspect pre-step life_tokens BEFORE MultiAgentEnv auto-reset on done["__all__"]
            pre_one_life = jnp.sum(es.env_state.life_tokens, axis=-1) == 1
            act_active = jnp.where(active0, act0, act1)
            was_play = (act_active >= play_lo) & (act_active < play_hi)

            k_envs = jax.random.split(k_env, n_eval_envs)
            next_obs, next_es, reward, done, _info = jax.vmap(env.step, in_axes=(0, 0, 0))(
                k_envs, es, {"agent_0": act0, "agent_1": act1}
            )
            rew_team = 0.5 * (reward["agent_0"] + reward["agent_1"])
            done_env = done["__all__"].astype(jnp.bool_)
            # Exact bomb detection: 1 life left pre-step, acting player played, failed (rew <= 0), terminal
            bombed_step = done_env & pre_one_life & was_play & (rew_team <= 0.0)

            return (
                next_es,
                next_obs,
                done["agent_0"].astype(jnp.bool_),
                done["agent_1"].astype(jnp.bool_),
                c0_next,
                c1_next,
            ), (rew_team, done_env, bombed_step, act0, act1, active0, active1)

        act_keys = jax.random.split(act_seed, eval_steps)
        step_keys = jax.random.split(env_step_seed, eval_steps)
        return jax.lax.scan(_step_fn, carry, (act_keys, step_keys))

    def _rollout_pair(
        params_0: Any,
        params_1: Any,
        reset_key: jax.Array,
        env_step_seed: jax.Array,
        act_seed: jax.Array,
    ):
        carry = _init_pair(reset_key)
        _, outs = _chunk_pair(params_0, params_1, carry, env_step_seed, act_seed)
        return outs

    def _rollout_pair_complete(
        params_0: Any,
        params_1: Any,
        reset_key: jax.Array,
        env_step_seed: jax.Array,
        act_seed: jax.Array,
        max_steps: int | None = None,
    ):
        cap = max(int(eval_steps) * 4, 256) if max_steps is None else max(1, int(max_steps))
        carry = _init_pair(reset_key)
        chunks: list[tuple[np.ndarray, ...]] = []
        completed = np.zeros((n_eval_envs,), dtype=bool)
        steps_run = 0
        k_env_cur, k_act_cur = env_step_seed, act_seed
        while steps_run < cap and not np.all(completed):
            if steps_run == 0:
                ke_use, ka_use = env_step_seed, act_seed
            else:
                k_env_cur, ke_use = jax.random.split(k_env_cur)
                k_act_cur, ka_use = jax.random.split(k_act_cur)
            carry, outs = _chunk_pair(params_0, params_1, carry, ke_use, ka_use)
            valid_t = min(int(eval_steps), cap - steps_run)
            outs_np = tuple(np.asarray(x)[:valid_t] for x in outs)
            chunks.append(outs_np)
            completed |= np.any(outs_np[1], axis=0)
            steps_run += valid_t
        return tuple(np.concatenate([c[i] for c in chunks], axis=0) for i in range(len(chunks[0])))

    _rollout_pair.rollout_complete = _rollout_pair_complete  # type: ignore[attr-defined]
    return _rollout_pair


def make_hanabi_selfplay_evaluator(
    env: Any,
    actor_net: Any,
    gru_dim: int,
    n_eval_envs: int,
    eval_steps: int = 128,
    deterministic: bool = False,
):
    """Build a JIT-compiled N-player Hanabi self-play evaluator supporting 2..5 players."""
    n_ag = int(env.num_agents)
    n_actors = n_ag * n_eval_envs
    play_lo = int(env.hand_size)
    play_hi = int(2 * env.hand_size)
    hint_lo = int(2 * env.hand_size)
    hint_hi = int(hint_lo + env.num_colors * (n_ag - 1))

    @jax.jit
    def _init_sp(reset_key: jax.Array):
        reset_keys = jax.random.split(reset_key, n_eval_envs)
        obsv, env_state = jax.vmap(env.reset, in_axes=(0,))(reset_keys)
        h0 = ScannedRNN.initialize_carry(n_actors, int(gru_dim))
        last_done = jnp.zeros((n_actors,), dtype=bool)
        return (env_state, obsv, last_done, h0)

    @jax.jit
    def _chunk_sp(actor_params: Any, carry: Any, env_step_seed: jax.Array, act_seed: jax.Array):
        def _step(c, keys_step):
            es, last_obs, ld, h = c
            ka, ke = keys_step
            av = jax.vmap(env.get_avail_actions)(es.env_state)
            obs_b = jnp.stack([last_obs[a] for a in env.agents]).reshape((n_actors, -1))
            av_b = jnp.stack([av[a] for a in env.agents]).reshape((n_actors, -1))
            h_next, pi = actor_net.apply(actor_params, h, (obs_b[None], ld[None], av_b[None]))
            act_b = jnp.argmax(pi.logits, axis=-1).squeeze(0) if deterministic else pi.sample(seed=ka).squeeze(0)
            active_b = jnp.sum(av_b > 0.0, axis=-1) > 1
            env_act = {a: act_b.reshape((n_ag, n_eval_envs))[i] for i, a in enumerate(env.agents)}

            pre_one_life = jnp.sum(es.env_state.life_tokens, axis=-1) == 1
            act_ne = act_b.reshape((n_ag, n_eval_envs))
            active_ne = active_b.reshape((n_ag, n_eval_envs))
            active_act_e = jnp.sum(jnp.where(active_ne, act_ne, 0), axis=0)
            was_play = (active_act_e >= play_lo) & (active_act_e < play_hi)

            k_envs = jax.random.split(ke, n_eval_envs)
            next_obs, next_es, reward, done, _ = jax.vmap(env.step, in_axes=(0, 0, 0))(k_envs, es, env_act)
            rew_team = jnp.mean(jnp.stack([reward[a] for a in env.agents], axis=-1), axis=-1)
            done_env = done["__all__"].astype(jnp.bool_)
            bombed = done_env & pre_one_life & was_play & (rew_team <= 0.0)
            done_b = jnp.stack([done[a] for a in env.agents]).reshape((n_actors,)).astype(jnp.bool_)

            is_disc = jnp.any(active_ne & (act_ne < play_lo), axis=0)
            is_play = jnp.any(active_ne & (act_ne >= play_lo) & (act_ne < play_hi), axis=0)
            is_hc = jnp.any(active_ne & (act_ne >= hint_lo) & (act_ne < hint_hi), axis=0)
            is_hr = jnp.any(active_ne & (act_ne >= hint_hi) & (act_ne < int(env.num_moves - 1)), axis=0)
            return (next_es, next_obs, done_b, h_next), (rew_team, done_env, bombed, is_disc, is_play, is_hc, is_hr)

        aks = jax.random.split(act_seed, eval_steps)
        eks = jax.random.split(env_step_seed, eval_steps)
        return jax.lax.scan(_step, carry, (aks, eks))

    def _rollout(actor_params: Any, reset_key: jax.Array, env_step_seed: jax.Array, act_seed: jax.Array):
        carry = _init_sp(reset_key)
        _, outs = _chunk_sp(actor_params, carry, env_step_seed, act_seed)
        return outs

    def _rollout_complete(
        actor_params: Any,
        reset_key: jax.Array,
        env_step_seed: jax.Array,
        act_seed: jax.Array,
        max_steps: int | None = None,
    ):
        cap = max(int(eval_steps) * 4, 256) if max_steps is None else max(1, int(max_steps))
        carry = _init_sp(reset_key)
        chunks: list[tuple[np.ndarray, ...]] = []
        completed = np.zeros((n_eval_envs,), dtype=bool)
        steps_run = 0
        k_env_cur, k_act_cur = env_step_seed, act_seed
        while steps_run < cap and not np.all(completed):
            if steps_run == 0:
                ke_use, ka_use = env_step_seed, act_seed
            else:
                k_env_cur, ke_use = jax.random.split(k_env_cur)
                k_act_cur, ka_use = jax.random.split(k_act_cur)
            carry, outs = _chunk_sp(actor_params, carry, ke_use, ka_use)
            valid_t = min(int(eval_steps), cap - steps_run)
            outs_np = tuple(np.asarray(x)[:valid_t] for x in outs)
            chunks.append(outs_np)
            completed |= np.any(outs_np[1], axis=0)
            steps_run += valid_t
        return tuple(np.concatenate([c[i] for c in chunks], axis=0) for i in range(len(chunks[0])))

    _rollout.rollout_complete = _rollout_complete  # type: ignore[attr-defined]
    return _rollout


def summarize_hanabi_rollout(
    outs: tuple[Any, ...],
    *,
    gamma: float = 0.99,
    require_complete_episodes: bool = True,
) -> dict[str, float]:
    """Summarize complete-episode score, perfect games, life exhaustion, and action frequencies."""
    rew_te, done_te, out_lives_te, act0_te, act1_te, active0_te, active1_te = [
        np.asarray(x) for x in outs
    ]
    t_steps, n_envs = rew_te.shape

    ep_scores = np.full((n_envs,), np.nan, dtype=np.float64)
    ep_disc = np.full((n_envs,), np.nan, dtype=np.float64)
    ep_lens = np.full((n_envs,), np.nan, dtype=np.float64)
    ep_bombed = np.full((n_envs,), np.nan, dtype=np.float64)
    completed = np.zeros((n_envs,), dtype=bool)

    n_discard = 0
    n_play = 0
    n_hint_c = 0
    n_hint_r = 0
    n_active_total = 0

    for e in range(n_envs):
        d_idx = np.flatnonzero(done_te[:, e])
        if d_idx.size == 0:
            continue
        end_t = int(d_idx[0])
        completed[e] = True
        r_slice = rew_te[: end_t + 1, e]
        ep_scores[e] = float(np.sum(r_slice))
        ep_disc[e] = float(np.sum(r_slice * np.power(gamma, np.arange(end_t + 1, dtype=np.float64))))
        ep_lens[e] = float(end_t + 1)
        ep_bombed[e] = float(bool(out_lives_te[end_t, e]))

        for t in range(end_t + 1):
            for act_t, active_t in ((act0_te[t, e], active0_te[t, e]), (act1_te[t, e], active1_te[t, e])):
                if not bool(active_t):
                    continue
                n_active_total += 1
                a = int(act_t)
                if 0 <= a < 5:
                    n_discard += 1
                elif 5 <= a < 10:
                    n_play += 1
                elif 10 <= a < 15:
                    n_hint_c += 1
                elif 15 <= a < 20:
                    n_hint_r += 1

    comp_meta = summarize_episode_completion(ep_lens, completed, prefix="")
    comp_frac = comp_meta["complete_frac"]
    if require_complete_episodes and not np.all(completed):
        raise ValueError(
            f"Incomplete Hanabi episodes ({comp_meta['n_completed']}/{n_envs}, frac={comp_frac:.3f}); "
            f"increase eval_steps/max_steps > {t_steps}"
        )

    subset_score_mean, subset_score_se = _mean_and_se(ep_scores)
    subset_disc_mean, subset_disc_se = _mean_and_se(ep_disc)
    subset_perfect = float(np.nanmean(ep_scores >= 24.99)) if np.any(completed) else float("nan")
    subset_bombed = float(np.nanmean(ep_bombed)) if np.any(completed) else float("nan")

    if np.all(completed) and n_envs > 0:
        score_mean, score_se = subset_score_mean, subset_score_se
        disc_mean, disc_se = subset_disc_mean, subset_disc_se
        perfect_rate, life_exh_rate = subset_perfect, subset_bombed
    else:
        score_mean = score_se = disc_mean = disc_se = perfect_rate = life_exh_rate = float("nan")

    denom = float(max(n_active_total, 1)) if np.all(completed) else float("nan")

    return {
        "n_eval_envs": float(n_envs),
        "n_completed": float(comp_meta["n_completed"]),
        "n_truncated": float(comp_meta["n_truncated"]),
        "complete_ep_frac": comp_frac,
        "truncated": bool(not np.all(completed)),
        "mean_score": score_mean,
        "score_se": score_se,
        "disc_return": disc_mean,
        "disc_se": disc_se,
        "completed_subset_mean_score": subset_score_mean,
        "mean_ep_len": float(comp_meta["ep_len_mean"]),
        "ep_len_min": float(comp_meta["ep_len_min"]),
        "ep_len_median": float(comp_meta["ep_len_median"]),
        "ep_len_p95": float(comp_meta["ep_len_p95"]),
        "ep_len_max": float(comp_meta["ep_len_max"]),
        "perfect_game_rate": perfect_rate,
        "life_exhaustion_rate": life_exh_rate,
        "discard_freq": float(n_discard / denom) if np.isfinite(denom) else float("nan"),
        "play_freq": float(n_play / denom) if np.isfinite(denom) else float("nan"),
        "hint_color_freq": float(n_hint_c / denom) if np.isfinite(denom) else float("nan"),
        "hint_rank_freq": float(n_hint_r / denom) if np.isfinite(denom) else float("nan"),
        "hint_freq": float((n_hint_c + n_hint_r) / denom) if np.isfinite(denom) else float("nan"),
    }


def summarize_hanabi_selfplay_rollout(
    outs: tuple[Any, ...],
    *,
    gamma: float = 0.99,
    require_complete_episodes: bool = True,
) -> dict[str, float]:
    """Summarize N-player Hanabi selfplay rollout enforcing 1 complete episode per env."""
    rew_te, done_te, bombed_te, d_te, p_te, hc_te, hr_te = [np.asarray(x) for x in outs]
    t_steps, n_envs = rew_te.shape
    ep_scores = np.full((n_envs,), np.nan, dtype=np.float64)
    ep_disc = np.full((n_envs,), np.nan, dtype=np.float64)
    ep_lens = np.full((n_envs,), np.nan, dtype=np.float64)
    ep_bombed = np.full((n_envs,), np.nan, dtype=np.float64)
    completed = np.zeros((n_envs,), dtype=bool)
    n_disc = n_play = n_hc = n_hr = n_steps_ep = 0

    for e in range(n_envs):
        d_idx = np.flatnonzero(done_te[:, e])
        if d_idx.size == 0:
            continue
        end_t = int(d_idx[0])
        completed[e] = True
        r_slice = rew_te[: end_t + 1, e]
        ep_scores[e] = float(np.sum(r_slice))
        ep_disc[e] = float(np.sum(r_slice * np.power(gamma, np.arange(end_t + 1, dtype=np.float64))))
        ep_lens[e] = float(end_t + 1)
        ep_bombed[e] = float(bool(bombed_te[end_t, e]))
        s_end = end_t + 1
        n_disc += int(np.sum(d_te[:s_end, e]))
        n_play += int(np.sum(p_te[:s_end, e]))
        n_hc += int(np.sum(hc_te[:s_end, e]))
        n_hr += int(np.sum(hr_te[:s_end, e]))
        n_steps_ep += int(np.sum(d_te[:s_end, e] | p_te[:s_end, e] | hc_te[:s_end, e] | hr_te[:s_end, e]))

    comp_meta = summarize_episode_completion(ep_lens, completed, prefix="")
    comp_frac = comp_meta["complete_frac"]
    if require_complete_episodes and not np.all(completed):
        raise ValueError(
            f"Incomplete N-player Hanabi episodes ({comp_meta['n_completed']}/{n_envs}, "
            f"frac={comp_frac:.3f}); increase eval_steps/max_steps > {t_steps}"
        )

    subset_score_mean, subset_score_se = _mean_and_se(ep_scores)
    subset_disc_mean, subset_disc_se = _mean_and_se(ep_disc)
    if np.all(completed) and n_envs > 0:
        score_mean, score_se = subset_score_mean, subset_score_se
        disc_mean, disc_se = subset_disc_mean, subset_disc_se
        perfect_rate = float(np.mean(ep_scores >= 24.99))
        life_exh_rate = float(np.mean(ep_bombed))
        denom = float(max(n_steps_ep, 1))
        d_freq = float(n_disc / denom)
        p_freq = float(n_play / denom)
        hc_freq = float(n_hc / denom)
        hr_freq = float(n_hr / denom)
        h_freq = float((n_hc + n_hr) / denom)
    else:
        score_mean = score_se = disc_mean = disc_se = perfect_rate = life_exh_rate = float("nan")
        d_freq = p_freq = hc_freq = hr_freq = h_freq = float("nan")

    return {
        "n_eval_envs": float(n_envs),
        "n_completed": float(comp_meta["n_completed"]),
        "n_truncated": float(comp_meta["n_truncated"]),
        "complete_ep_frac": comp_frac,
        "truncated": bool(not np.all(completed)),
        "mean_score": score_mean,
        "score_se": score_se,
        "disc_return": disc_mean,
        "disc_se": disc_se,
        "completed_subset_mean_score": subset_score_mean,
        "mean_ep_len": float(comp_meta["ep_len_mean"]),
        "ep_len_min": float(comp_meta["ep_len_min"]),
        "ep_len_median": float(comp_meta["ep_len_median"]),
        "ep_len_p95": float(comp_meta["ep_len_p95"]),
        "ep_len_max": float(comp_meta["ep_len_max"]),
        "perfect_game_rate": perfect_rate,
        "life_exhaustion_rate": life_exh_rate,
        "discard_freq": d_freq,
        "play_freq": p_freq,
        "hint_color_freq": hc_freq,
        "hint_rank_freq": hr_freq,
        "hint_freq": h_freq,
    }


def evaluate_hanabi_mixed_checkpoints(
    pair_eval_fn: Any,
    old_params: Any,
    cand_params: Any,
    eval_seed: int,
    *,
    gamma: float = 0.99,
    require_complete_episodes: bool = True,
    cached_j00: dict[str, float] | None = None,
) -> dict[str, float]:
    """Evaluate J00, J0k, Jk0, Jkk on paired deck seeds and compute compatibility contrast."""
    k_reset, k_env, k_act, _ = split_eval_keys(eval_seed, independent_action_streams=False)

    call_fn = getattr(pair_eval_fn, "rollout_complete", pair_eval_fn)
    m00 = (
        cached_j00
        if cached_j00 is not None
        else summarize_hanabi_rollout(
            call_fn(old_params, old_params, k_reset, k_env, k_act),
            gamma=gamma,
            require_complete_episodes=require_complete_episodes,
        )
    )
    m0k = summarize_hanabi_rollout(
        call_fn(old_params, cand_params, k_reset, k_env, k_act),
        gamma=gamma,
        require_complete_episodes=require_complete_episodes,
    )
    mk0 = summarize_hanabi_rollout(
        call_fn(cand_params, old_params, k_reset, k_env, k_act),
        gamma=gamma,
        require_complete_episodes=require_complete_episodes,
    )
    mkk = summarize_hanabi_rollout(
        call_fn(cand_params, cand_params, k_reset, k_env, k_act),
        gamma=gamma,
        require_complete_episodes=require_complete_episodes,
    )

    j00 = float(m00["mean_score"])
    j0k = float(m0k["mean_score"])
    jk0 = float(mk0["mean_score"])
    jkk = float(mkk["mean_score"])
    contrast = float(jkk - jk0 - j0k + j00)
    compat_gap = float(0.5 * contrast)

    return {
        "J00": j00,
        "J0k": j0k,
        "Jk0": jk0,
        "Jkk": jkk,
        "self_play_gain": float(jkk - j00),
        "mixed_score": float(0.5 * (j0k + jk0)),
        "interaction_contrast": contrast,
        "compatibility_gap": compat_gap,
        "perfect_game_rate": float(mkk["perfect_game_rate"]),
        "life_exhaustion_rate": float(mkk["life_exhaustion_rate"]),
        "discard_freq": float(mkk["discard_freq"]),
        "play_freq": float(mkk["play_freq"]),
        "hint_freq": float(mkk["hint_freq"]),
        "jkk_se": float(mkk["score_se"]),
    }


def evaluate_hanabi_crossplay(
    pair_eval_fn: Any,
    params_a: Any,
    params_b: Any,
    eval_seed: int,
    *,
    gamma: float = 0.99,
    require_complete_episodes: bool = True,
) -> dict[str, float]:
    """Evaluate symmetric cross-play `(A, B)` and `(B, A)` between two independent actors."""
    k_reset, k_env, k_act, _ = split_eval_keys(eval_seed, independent_action_streams=False)
    call_fn = getattr(pair_eval_fn, "rollout_complete", pair_eval_fn)
    mab = summarize_hanabi_rollout(
        call_fn(params_a, params_b, k_reset, k_env, k_act),
        gamma=gamma,
        require_complete_episodes=require_complete_episodes,
    )
    mba = summarize_hanabi_rollout(
        call_fn(params_b, params_a, k_reset, k_env, k_act),
        gamma=gamma,
        require_complete_episodes=require_complete_episodes,
    )
    return {
        "xp_ab_score": float(mab["mean_score"]),
        "xp_ba_score": float(mba["mean_score"]),
        "xp_mean_score": float(0.5 * (mab["mean_score"] + mba["mean_score"])),
        "xp_perfect_rate": float(0.5 * (mab["perfect_game_rate"] + mba["perfect_game_rate"])),
        "xp_life_exhaustion_rate": float(0.5 * (mab["life_exhaustion_rate"] + mba["life_exhaustion_rate"])),
        "xp_hint_freq": float(0.5 * (mab["hint_freq"] + mba["hint_freq"])),
        "xp_play_freq": float(0.5 * (mab["play_freq"] + mba["play_freq"])),
        "xp_discard_freq": float(0.5 * (mab["discard_freq"] + mba["discard_freq"])),
    }


def evaluate_hanabi_obl_crossplay(
    env: Any,
    actor_net: Any,
    actor_params: Any,
    gru_dim: int,
    eval_seed: int,
    *,
    obl_params: Any | None = None,
    obl_weights_path: Path | str | None = None,
    n_eval_envs: int = 32,
    eval_steps: int = 80,
    gamma: float = 0.99,
    require_complete_episodes: bool = True,
) -> dict[str, Any]:
    """Evaluate Hanabi actor against a pretrained JaxMARL `OBLAgentR2D2` partner in both seats."""
    from jaxmarl.environments.hanabi.pretrained.obl_r2d2_agent import OBLAgentR2D2
    from jaxmarl.wrappers.baselines import load_params

    if obl_params is None:
        if obl_weights_path is None:
            return {"obl_available": False, "obl_xp_mean_score": float("nan")}
        obl_params = load_params(str(obl_weights_path))

    obl_agent = OBLAgentR2D2()
    k_reset, k_env, k_act, _ = split_eval_keys(eval_seed, independent_action_streams=False)

    def _run_seat(actor_seat: int) -> dict[str, float]:
        @jax.jit
        def _rollout(p_act, p_obl, rk, ek, ak):
            rks = jax.random.split(rk, n_eval_envs)
            obsv, es = jax.vmap(env.reset, in_axes=(0,))(rks)
            h_act = ScannedRNN.initialize_carry(n_eval_envs, int(gru_dim))
            h_obl = obl_agent.initialize_carry(jax.random.PRNGKey(0), batch_dims=(n_eval_envs,))
            d_prev = jnp.zeros((n_eval_envs,), dtype=bool)

            def _step(carry, keys):
                state_c, obs_c, dp, ha, ho = carry
                ka, ke = keys
                av = jax.vmap(env.get_avail_actions)(state_c.env_state)
                a_key = "agent_0" if actor_seat == 0 else "agent_1"
                o_key = "agent_1" if actor_seat == 0 else "agent_0"

                ha_next, pi_a = actor_net.apply(
                    p_act, ha, (obs_c[a_key][None, :, :], dp[None, :], av[a_key][None, :, :])
                )
                act_a = pi_a.sample(seed=ka).squeeze(0)
                ho_next, act_o = obl_agent.greedy_act(p_obl, ho, (obs_c[o_key], av[o_key]))

                acts = {"agent_0": act_a, "agent_1": act_o} if actor_seat == 0 else {"agent_0": act_o, "agent_1": act_a}
                active0 = jnp.sum(av["agent_0"] > 0.0, axis=-1) > 1
                active1 = jnp.sum(av["agent_1"] > 0.0, axis=-1) > 1

                k_envs = jax.random.split(ke, n_eval_envs)
                n_obs, n_es, rew, done, _ = jax.vmap(env.step, in_axes=(0, 0, 0))(k_envs, state_c, acts)
                rew_team = 0.5 * (rew["agent_0"] + rew["agent_1"])
                done_env = done["__all__"].astype(jnp.bool_)
                out_lives = n_es.env_state.out_of_lives.astype(jnp.bool_)
                return (n_es, n_obs, done_env, ha_next, ho_next), (
                    rew_team, done_env, out_lives, acts["agent_0"], acts["agent_1"], active0, active1
                )

            aks = jax.random.split(ak, eval_steps)
            eks = jax.random.split(ek, eval_steps)
            _, outs = jax.lax.scan(_step, (es, obsv, d_prev, h_act, h_obl), (aks, eks))
            return outs

        outs = _rollout(actor_params, obl_params, k_reset, k_env, k_act)
        return summarize_hanabi_rollout(outs, gamma=gamma, require_complete_episodes=require_complete_episodes)

    s0 = _run_seat(0)
    s1 = _run_seat(1)
    return {
        "obl_available": True,
        "obl_xp_seat0_score": float(s0["mean_score"]),
        "obl_xp_seat1_score": float(s1["mean_score"]),
        "obl_xp_mean_score": float(0.5 * (s0["mean_score"] + s1["mean_score"])),
        "obl_xp_perfect_rate": float(0.5 * (s0["perfect_game_rate"] + s1["perfect_game_rate"])),
        "obl_xp_life_exhaustion_rate": float(0.5 * (s0["life_exhaustion_rate"] + s1["life_exhaustion_rate"])),
    }
