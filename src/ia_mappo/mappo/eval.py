"""Independent paired CRN evaluation of frozen MAPPO checkpoints (PR #4 / PR #4.1)."""
from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .baseline import ScannedRNN, Transition, batchify, unbatchify


def infer_env_max_steps(env: Any) -> int | None:
    """Return environment-defined max episode step limit when exposed on wrapper chain."""
    cur = env
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        for attr in ("max_steps", "max_num_steps"):
            val = getattr(cur, attr, None)
            if val is not None:
                try:
                    return int(val)
                except (TypeError, ValueError):
                    pass
        cur = getattr(cur, "_env", None)
    return None


def summarize_episode_completion(
    ep_lens: np.ndarray,
    completed: np.ndarray,
    *,
    env_max_steps: int | None = None,
    prefix: str = "",
) -> dict[str, Any]:
    """Compute episode count, completion, time-limit vs truncation counts, and length percentiles."""
    comp = np.asarray(completed, dtype=bool)
    lens = np.asarray(ep_lens, dtype=np.float64)
    n_envs = int(comp.size)
    n_comp = int(np.sum(comp))
    n_trunc = int(n_envs - n_comp)
    fin_lens = lens[comp] if n_comp > 0 else np.empty((0,), dtype=np.float64)
    if fin_lens.size > 0:
        l_mean = float(np.mean(fin_lens))
        l_std = float(np.std(fin_lens, ddof=1)) if fin_lens.size >= 2 else 0.0
        l_min = float(np.min(fin_lens))
        l_med = float(np.median(fin_lens))
        l_p95 = float(np.percentile(fin_lens, 95))
        l_max = float(np.max(fin_lens))
        n_tl = int(np.sum(fin_lens >= float(env_max_steps))) if env_max_steps is not None else -1
    else:
        l_mean = l_std = l_min = l_med = l_p95 = l_max = float("nan")
        n_tl = 0 if env_max_steps is not None else -1
    return {
        f"{prefix}n_envs": n_envs,
        f"{prefix}n_completed": n_comp,
        f"{prefix}n_truncated": n_trunc,
        f"{prefix}complete_frac": float(np.mean(comp)) if n_envs > 0 else 0.0,
        f"{prefix}n_env_time_limit": n_tl,
        f"{prefix}ep_len_mean": l_mean,
        f"{prefix}ep_len_std": l_std,
        f"{prefix}ep_len_min": l_min,
        f"{prefix}ep_len_median": l_med,
        f"{prefix}ep_len_p95": l_p95,
        f"{prefix}ep_len_max": l_max,
    }


def make_crn_evaluator(
    env: Any,
    actor_network: Any,
    use_avail_actions: bool,
    config: dict[str, Any],
    n_eval_envs: int,
    eval_steps: int,
    include_wins: bool = False,
):
    """Build a JIT-compiled CRN policy evaluator reusing shared environment reset & step RNG keys."""
    n_actors = env.num_agents * n_eval_envs
    gru_dim = int(config["GRU_HIDDEN_DIM"])

    @jax.jit
    def _rollout_policy(actor_params: Any, reset_key: jax.Array, env_step_seed: jax.Array, act_seed: jax.Array):
        reset_keys = jax.random.split(reset_key, n_eval_envs)
        obsv, env_state = jax.vmap(env.reset, in_axes=(0,))(reset_keys)
        ac_h = ScannedRNN.initialize_carry(n_actors, gru_dim)
        last_done = jnp.zeros((n_actors,), dtype=bool)

        def _step_fn(carry, keys_step):
            es, last_obs, l_done, hstate = carry
            k_act, k_env = keys_step
            obs_b = batchify(last_obs, env.agents, n_actors)
            if use_avail_actions and hasattr(env, "get_avail_actions"):
                av = jax.vmap(env.get_avail_actions)(es.env_state)
                av_b = batchify(av, env.agents, n_actors)
                ac_in = (obs_b[None, :], l_done[None, :], av_b[None, :])
            else:
                ac_in = (obs_b[None, :], l_done[None, :])
            hstate_next, pi = actor_network.apply(actor_params, hstate, ac_in)
            act = pi.sample(seed=k_act)
            env_act = {
                k: v.squeeze(-1)
                for k, v in unbatchify(act, env.agents, n_eval_envs, env.num_agents).items()
            }
            k_envs = jax.random.split(k_env, n_eval_envs)
            next_obs, next_es, reward, done, info = jax.vmap(env.step, in_axes=(0, 0, 0))(k_envs, es, env_act)
            done_b = batchify(done, env.agents, n_actors).squeeze()
            # Track raw team-mean per-step reward (T, n_eval_envs) independent of wrapper logging multipliers
            rew_agent_env = jnp.stack([reward[a] for a in env.agents], axis=-1)
            rew_team_env = jnp.mean(rew_agent_env, axis=-1)
            done_env = done["__all__"].astype(jnp.bool_)
            if include_wins:
                if isinstance(info, dict) and "returned_won_episode" in info:
                    won_raw = jnp.asarray(info["returned_won_episode"], dtype=jnp.float32)
                    won_env = jnp.mean(won_raw, axis=-1) if won_raw.ndim >= 2 else won_raw
                else:
                    won_env = jnp.full((n_eval_envs,), jnp.nan, dtype=jnp.float32)
                return (next_es, next_obs, done_b, hstate_next), (rew_team_env, done_env, won_env)
            return (next_es, next_obs, done_b, hstate_next), (rew_team_env, done_env)

        act_keys = jax.random.split(act_seed, eval_steps)
        step_keys = jax.random.split(env_step_seed, eval_steps)
        if include_wins:
            _, (rewards_te, dones_te, wins_te) = jax.lax.scan(
                _step_fn, (env_state, obsv, last_done, ac_h), (act_keys, step_keys)
            )
            return rewards_te, dones_te, wins_te
        _, (rewards_te, dones_te) = jax.lax.scan(_step_fn, (env_state, obsv, last_done, ac_h), (act_keys, step_keys))
        return rewards_te, dones_te

    return _rollout_policy


def make_heldout_old_rollout_fn(
    env: Any,
    actor_network: Any,
    critic_network: Any,
    use_avail_actions: bool,
    config: dict[str, Any],
    n_eval_envs: int,
    eval_steps: int,
    include_wins: bool = False,
):
    """Build a JIT-compiled held-out old-policy rollout collector for Stream B diagnostics.

    Uses the exact same network/environment rollout structure as `make_crn_evaluator`, while
    recording the unshuffled `Transition` batch, initial actor carry, and terminal critic values
    for held-out GAE and MC-return surrogate evaluation. Callers must pass Stream B RNG keys
    (derived from `diag_seed_base`), strictly independent from Stream C paired evaluation keys
    (`eval_seed_base`) so Stream B surrogate statistics and Stream C evaluation returns share zero
    rollout noise.
    """
    n_actors = env.num_agents * n_eval_envs
    gru_dim = int(config["GRU_HIDDEN_DIM"])
    action_dim = int(env.action_space(env.agents[0]).n)
    critic_is_central = str(config.get("CRITIC_TYPE", "centralized")) == "centralized"

    @jax.jit
    def _rollout_old_with_traj(
        actor_params: Any,
        critic_params: Any,
        reset_key: jax.Array,
        env_step_seed: jax.Array,
        act_seed: jax.Array,
    ):
        reset_keys = jax.random.split(reset_key, n_eval_envs)
        obsv, env_state = jax.vmap(env.reset, in_axes=(0,))(reset_keys)
        ac_h0 = ScannedRNN.initialize_carry(n_actors, gru_dim)
        cr_h0 = ScannedRNN.initialize_carry(n_actors, gru_dim)
        last_done = jnp.zeros((n_actors,), dtype=bool)

        def _step_fn(carry, keys_step):
            es, last_obs, l_done, ac_h, cr_h = carry
            k_act, k_env = keys_step
            obs_b = batchify(last_obs, env.agents, n_actors)
            if use_avail_actions and hasattr(env, "get_avail_actions"):
                av = jax.vmap(env.get_avail_actions)(es.env_state)
                av_b = jax.lax.stop_gradient(batchify(av, env.agents, n_actors))
                ac_in = (obs_b[None, :], l_done[None, :], av_b[None, :])
            else:
                av_b = jnp.ones((n_actors, action_dim), dtype=jnp.float32)
                ac_in = (obs_b[None, :], l_done[None, :])
            ac_h_next, pi = actor_network.apply(actor_params, ac_h, ac_in)
            act = pi.sample(seed=k_act)
            log_prob = pi.log_prob(act)
            env_act = {
                k: v.squeeze(-1)
                for k, v in unbatchify(act, env.agents, n_eval_envs, env.num_agents).items()
            }

            world_state = (
                last_obs["world_state"].swapaxes(0, 1).reshape((n_actors, -1))
                if critic_is_central
                else obs_b
            )
            cr_h_next, value = critic_network.apply(critic_params, cr_h, (world_state[None, :], l_done[None, :]))

            k_envs = jax.random.split(k_env, n_eval_envs)
            next_obs, next_es, reward, done, _info = jax.vmap(env.step, in_axes=(0, 0, 0))(k_envs, es, env_act)
            done_b = batchify(done, env.agents, n_actors).squeeze()
            active_b = (
                (jnp.sum(av_b > 0.0, axis=-1) > 1)
                if use_avail_actions
                else jnp.ones((n_actors,), dtype=bool)
            )
            rew_agent_env = jnp.stack([reward[a] for a in env.agents], axis=-1)
            rew_team_env = jnp.mean(rew_agent_env, axis=-1)
            done_env = done["__all__"].astype(jnp.bool_)

            tr = Transition(
                global_done=jnp.tile(done["__all__"], env.num_agents),
                done=l_done,
                action=act.squeeze(),
                value=value.squeeze(),
                reward=batchify(reward, env.agents, n_actors).squeeze(),
                log_prob=log_prob.squeeze(),
                obs=obs_b,
                world_state=world_state,
                avail_actions=av_b,
                active=active_b,
                info={},
            )
            if include_wins:
                if isinstance(_info, dict) and "returned_won_episode" in _info:
                    won_raw = jnp.asarray(_info["returned_won_episode"], dtype=jnp.float32)
                    won_env = jnp.mean(won_raw, axis=-1) if won_raw.ndim >= 2 else won_raw
                else:
                    won_env = jnp.full((n_eval_envs,), jnp.nan, dtype=jnp.float32)
                return (next_es, next_obs, done_b, ac_h_next, cr_h_next), (rew_team_env, done_env, won_env, tr)
            return (next_es, next_obs, done_b, ac_h_next, cr_h_next), (rew_team_env, done_env, tr)

        act_keys = jax.random.split(act_seed, eval_steps)
        step_keys = jax.random.split(env_step_seed, eval_steps)
        if include_wins:
            (final_es, final_obs, final_done, _final_ac_h, final_cr_h), (
                rewards_te,
                dones_te,
                wins_te,
                traj_batch,
            ) = jax.lax.scan(_step_fn, (env_state, obsv, last_done, ac_h0, cr_h0), (act_keys, step_keys))
        else:
            (final_es, final_obs, final_done, _final_ac_h, final_cr_h), (rewards_te, dones_te, traj_batch) = (
                jax.lax.scan(_step_fn, (env_state, obsv, last_done, ac_h0, cr_h0), (act_keys, step_keys))
            )
        del final_es
        last_ws = (
            final_obs["world_state"].swapaxes(0, 1).reshape((n_actors, -1))
            if critic_is_central
            else batchify(final_obs, env.agents, n_actors)
        )
        _, last_val = critic_network.apply(critic_params, final_cr_h, (last_ws[None, :], final_done[None, :]))
        if include_wins:
            return rewards_te, dones_te, wins_te, traj_batch, ac_h0, last_val.squeeze()
        return rewards_te, dones_te, traj_batch, ac_h0, last_val.squeeze()

    return _rollout_old_with_traj


def _first_complete_episode_arrays(
    r_mat: np.ndarray,
    d_mat: np.ndarray,
    w_mat: np.ndarray | None,
    gamma: float,
) -> dict[str, np.ndarray]:
    """Extract uncensored first complete episode return, disc return, len, and optional win per env.

    Unlike naive multi-episode averaging inside a fixed wall-step budget, gating strictly
    on the first terminal ``done`` in each environment prevents policies with different episode
    lengths from contributing unequal episode counts or asymmetrically censored trailing tails.
    """
    t_steps, n_envs = r_mat.shape
    completed = np.zeros(n_envs, dtype=bool)
    ep_undisc = np.full(n_envs, np.nan, dtype=np.float64)
    ep_disc = np.full(n_envs, np.nan, dtype=np.float64)
    ep_len = np.full(n_envs, float(t_steps), dtype=np.float64)
    ep_win = np.full(n_envs, np.nan, dtype=np.float64)

    for e in range(n_envs):
        done_idx = np.flatnonzero(d_mat[:, e])
        if done_idx.size == 0:
            continue
        t_end = int(done_idx[0])
        completed[e] = True
        r_slice = r_mat[: t_end + 1, e]
        discounts = np.power(gamma, np.arange(r_slice.size, dtype=np.float64))
        ep_undisc[e] = float(np.sum(r_slice))
        ep_disc[e] = float(np.dot(discounts, r_slice))
        ep_len[e] = float(t_end + 1)
        if w_mat is not None and np.isfinite(w_mat[t_end, e]):
            ep_win[e] = float(w_mat[t_end, e])

    return {
        "completed": completed,
        "ep_undisc": ep_undisc,
        "ep_disc": ep_disc,
        "ep_len": ep_len,
        "ep_win": ep_win,
    }


def _mean_and_se(diff: np.ndarray) -> tuple[float, float]:
    fin = diff[np.isfinite(diff)]
    if fin.size == 0:
        return float("nan"), float("nan")
    mean_v = float(np.mean(fin))
    se_v = float(np.std(fin, ddof=1) / math.sqrt(float(fin.size))) if fin.size >= 2 else 0.0
    return mean_v, se_v


def summarize_paired_returns(
    rewards_old: np.ndarray,
    dones_old: np.ndarray,
    rewards_cand: np.ndarray,
    dones_cand: np.ndarray,
    gamma: float,
    *,
    wins_old: np.ndarray | None = None,
    wins_cand: np.ndarray | None = None,
    require_complete_episodes: bool = False,
) -> dict[str, Any]:
    """Summarize paired CRN returns with strictly aligned fixed-horizon and first-complete-episode semantics."""
    r0 = np.asarray(rewards_old, dtype=np.float64)
    r1 = np.asarray(rewards_cand, dtype=np.float64)
    d0 = np.asarray(dones_old, dtype=bool)
    d1 = np.asarray(dones_cand, dtype=bool)
    w0 = None if wins_old is None else np.asarray(wins_old, dtype=np.float64)
    w1 = None if wins_cand is None else np.asarray(wins_cand, dtype=np.float64)

    if r0.shape != r1.shape or d0.shape != d1.shape or r0.shape != d0.shape:
        raise ValueError("Mismatched evaluation shapes between old and candidate rollouts")

    t_steps, n_envs = r0.shape
    se_denom = math.sqrt(float(n_envs)) if n_envs >= 2 else 1.0

    # 1. Fixed-horizon metrics (identical step window T across both policies; zero episode-dropping bias)
    step_old_env = np.mean(r0, axis=0)
    step_cand_env = np.mean(r1, axis=0)
    step_diff_env = step_cand_env - step_old_env

    fh_discounts = np.power(gamma, np.arange(t_steps, dtype=np.float64))[:, None]
    fh_disc_old_env = np.sum(r0 * fh_discounts, axis=0)
    fh_disc_cand_env = np.sum(r1 * fh_discounts, axis=0)
    fh_disc_diff_env = fh_disc_cand_env - fh_disc_old_env

    # 2. First-complete-episode paired metrics (consistent uncensored per-reset episodes)
    c0 = _first_complete_episode_arrays(r0, d0, w0, gamma=gamma)
    c1 = _first_complete_episode_arrays(r1, d1, w1, gamma=gamma)
    paired_complete = c0["completed"] & c1["completed"]

    complete_old_frac = float(np.mean(c0["completed"]))
    complete_cand_frac = float(np.mean(c1["completed"]))
    paired_complete_frac = float(np.mean(paired_complete))

    if require_complete_episodes and not np.all(paired_complete):
        raise ValueError(
            f"Incomplete paired episodes under require_complete_episodes=True: "
            f"old_frac={complete_old_frac:.3f}, cand_frac={complete_cand_frac:.3f}, "
            f"paired_frac={paired_complete_frac:.3f} (increase eval_steps > max_ep_len)"
        )

    if np.all(paired_complete):
        ep_old_mean = float(np.mean(c0["ep_undisc"]))
        ep_cand_mean = float(np.mean(c1["ep_undisc"]))
        ep_diff_mean, ep_diff_se = _mean_and_se(c1["ep_undisc"] - c0["ep_undisc"])

        disc_old_mean = float(np.mean(c0["ep_disc"]))
        disc_cand_mean = float(np.mean(c1["ep_disc"]))
        disc_diff_mean, disc_diff_se = _mean_and_se(c1["ep_disc"] - c0["ep_disc"])
        mean_ep_len = float(0.5 * (np.mean(c0["ep_len"]) + np.mean(c1["ep_len"])))
    else:
        # Never silently drop unfinished envs or substitute incomplete fixed-horizon returns into ep_* fields.
        ep_old_mean = ep_cand_mean = ep_diff_mean = ep_diff_se = float("nan")
        disc_old_mean = disc_cand_mean = disc_diff_mean = disc_diff_se = float("nan")
        both_lens = np.concatenate([c0["ep_len"][c0["completed"]], c1["ep_len"][c1["completed"]]])
        mean_ep_len = float(np.mean(both_lens)) if both_lens.size > 0 else float("nan")

    len_old_meta = summarize_episode_completion(c0["ep_len"], c0["completed"], prefix="old_")
    len_cand_meta = summarize_episode_completion(c1["ep_len"], c1["completed"], prefix="cand_")

    # Complete-only explicit fields remain NaN whenever any env failed to complete (zero silent partial mixing)
    strict_complete_ok = bool(np.all(paired_complete))
    if strict_complete_ok:
        comp_old = ep_old_mean
        comp_cand = ep_cand_mean
        comp_diff, comp_se = ep_diff_mean, ep_diff_se
        comp_disc_old = disc_old_mean
        comp_disc_cand = disc_cand_mean
        comp_disc_diff, comp_disc_se = disc_diff_mean, disc_diff_se
        win_valid = paired_complete & np.isfinite(c0["ep_win"]) & np.isfinite(c1["ep_win"])
        if np.all(win_valid):
            old_win = float(np.mean(c0["ep_win"]))
            cand_win = float(np.mean(c1["ep_win"]))
            diff_win, diff_win_se = _mean_and_se(c1["ep_win"] - c0["ep_win"])
        else:
            old_win = cand_win = diff_win = diff_win_se = float("nan")
    else:
        comp_old = comp_cand = comp_diff = comp_se = float("nan")
        comp_disc_old = comp_disc_cand = comp_disc_diff = comp_disc_se = float("nan")
        old_win = cand_win = diff_win = diff_win_se = float("nan")

    return {
        "n_eval_envs": int(n_envs),
        "eval_steps": int(t_steps),
        "n_completed_episodes": int(np.sum(paired_complete)),
        "complete_ep_frac_old": complete_old_frac,
        "complete_ep_frac_cand": complete_cand_frac,
        "paired_complete_ep_frac": paired_complete_frac,
        "complete_ep_all_done": strict_complete_ok,
        "mean_episode_len": mean_ep_len,
        "old_step_return": float(np.mean(step_old_env)),
        "cand_step_return": float(np.mean(step_cand_env)),
        "diff_step_return": float(np.mean(step_diff_env)),
        "diff_step_se": float(np.std(step_diff_env, ddof=1) / se_denom) if n_envs >= 2 else 0.0,
        "old_fixed_horizon_disc_return": float(np.mean(fh_disc_old_env)),
        "cand_fixed_horizon_disc_return": float(np.mean(fh_disc_cand_env)),
        "diff_fixed_horizon_disc_return": float(np.mean(fh_disc_diff_env)),
        "diff_fixed_horizon_disc_se": float(np.std(fh_disc_diff_env, ddof=1) / se_denom) if n_envs >= 2 else 0.0,
        "old_disc_ep_return": disc_old_mean,
        "cand_disc_ep_return": disc_cand_mean,
        "diff_disc_ep_return": disc_diff_mean,
        "diff_disc_ep_se": disc_diff_se,
        "old_ep_return": ep_old_mean,
        "cand_ep_return": ep_cand_mean,
        "diff_ep_return": ep_diff_mean,
        "diff_ep_se": ep_diff_se,
        "old_complete_ep_return": comp_old,
        "cand_complete_ep_return": comp_cand,
        "diff_complete_ep_return": comp_diff,
        "diff_complete_ep_se": comp_se,
        "old_complete_disc_ep_return": comp_disc_old,
        "cand_complete_disc_ep_return": comp_disc_cand,
        "diff_complete_disc_ep_return": comp_disc_diff,
        "diff_complete_disc_ep_se": comp_disc_se,
        "old_win_rate": old_win,
        "cand_win_rate": cand_win,
        "diff_win_rate": diff_win,
        "diff_win_se": diff_win_se,
        **len_old_meta,
        **len_cand_meta,
    }


def derive_stream_seeds(base_seed: int, run_idx: int, train_seed: int, update_step: int) -> tuple[int, int]:
    """Derive strictly independent Stream B (diagnostic rollout) and Stream C (paired CRN eval) seeds."""
    eval_seed_base = (
        int(base_seed) + 100_000 * (int(run_idx) + 1) + 1_000 * int(train_seed) + int(update_step)
    ) % 2_000_000_000
    diag_seed_base = (eval_seed_base + 50_000_000) % 2_000_000_000
    return diag_seed_base, eval_seed_base


def split_eval_keys(eval_seed: int, independent_action_streams: bool = False) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Deterministically split an eval seed into `(k_reset, k_env, k_act_old, k_act_cand)`."""
    root_key = jax.random.PRNGKey(eval_seed)
    k_reset, k_env, k_act_old, k_act_cand = jax.random.split(root_key, 4)
    if not independent_action_streams:
        k_act_cand = k_act_old
    return k_reset, k_env, k_act_old, k_act_cand


def evaluate_checkpoint_pair(
    eval_fn: Any,
    old_params: Any,
    cand_params: Any,
    eval_seed: int,
    gamma: float,
    independent_action_streams: bool = False,
    require_complete_episodes: bool = False,
) -> dict[str, Any]:
    """Evaluate `old_params` vs `cand_params` using common reset & environment step keys."""
    k_reset, k_env, k_act_old, k_act_cand = split_eval_keys(eval_seed, independent_action_streams)
    out_old = eval_fn(old_params, k_reset, k_env, k_act_old)
    out_cand = eval_fn(cand_params, k_reset, k_env, k_act_cand)
    if len(out_old) == 3:
        r_old, d_old, w_old = out_old
        w_old_np = np.asarray(w_old)
    else:
        r_old, d_old = out_old
        w_old_np = None
    if len(out_cand) == 3:
        r_cand, d_cand, w_cand = out_cand
        w_cand_np = np.asarray(w_cand)
    else:
        r_cand, d_cand = out_cand
        w_cand_np = None
    return summarize_paired_returns(
        np.asarray(r_old),
        np.asarray(d_old),
        np.asarray(r_cand),
        np.asarray(d_cand),
        gamma=gamma,
        wins_old=w_old_np,
        wins_cand=w_cand_np,
        require_complete_episodes=require_complete_episodes,
    )


def evaluate_candidate_against_cached_old(
    eval_fn: Any,
    rewards_old: np.ndarray,
    dones_old: np.ndarray,
    cand_params: Any,
    eval_seed: int,
    gamma: float,
    independent_action_streams: bool = False,
    wins_old: np.ndarray | None = None,
    require_complete_episodes: bool = False,
) -> dict[str, Any]:
    """Evaluate `cand_params` against pre-rolled-out `(rewards_old, dones_old)` on identical CRN keys."""
    k_reset, k_env, _k_act_old, k_act_cand = split_eval_keys(eval_seed, independent_action_streams)
    out_cand = eval_fn(cand_params, k_reset, k_env, k_act_cand)
    if len(out_cand) == 3:
        r_cand, d_cand, w_cand = out_cand
        w_cand_np = np.asarray(w_cand)
    else:
        r_cand, d_cand = out_cand
        w_cand_np = None
    return summarize_paired_returns(
        rewards_old,
        dones_old,
        np.asarray(r_cand),
        np.asarray(d_cand),
        gamma=gamma,
        wins_old=wins_old,
        wins_cand=w_cand_np,
        require_complete_episodes=require_complete_episodes,
    )
