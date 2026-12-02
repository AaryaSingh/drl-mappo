"""Independent paired CRN evaluation of frozen MAPPO checkpoints (PR #4)."""
from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .baseline import ScannedRNN, batchify, unbatchify


def make_crn_evaluator(
    env: Any,
    actor_network: Any,
    use_avail_actions: bool,
    config: dict[str, Any],
    n_eval_envs: int,
    eval_steps: int,
):
    """Build a JIT-compiled CRN policy evaluator reusing shared environment reset & step RNG keys."""
    n_actors = env.num_agents * n_eval_envs
    gru_dim = int(config["GRU_HIDDEN_DIM"])
    action_dim = int(env.action_space(env.agents[0]).n)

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
                k: v.squeeze()
                for k, v in unbatchify(act, env.agents, n_eval_envs, env.num_agents).items()
            }
            k_envs = jax.random.split(k_env, n_eval_envs)
            next_obs, next_es, reward, done, info = jax.vmap(env.step, in_axes=(0, 0, 0))(k_envs, es, env_act)
            done_b = batchify(done, env.agents, n_actors).squeeze()
            # Track raw team-mean per-step reward (T, n_eval_envs) independent of wrapper logging multipliers
            rew_agent_env = jnp.stack([reward[a] for a in env.agents], axis=-1)
            rew_team_env = jnp.mean(rew_agent_env, axis=-1)
            done_env = done["__all__"].astype(jnp.bool_)
            return (next_es, next_obs, done_b, hstate_next), (rew_team_env, done_env)

        act_keys = jax.random.split(act_seed, eval_steps)
        step_keys = jax.random.split(env_step_seed, eval_steps)
        _, (rewards_te, dones_te) = jax.lax.scan(_step_fn, (env_state, obsv, last_done, ac_h), (act_keys, step_keys))
        return rewards_te, dones_te

    return _rollout_policy


def summarize_paired_returns(
    rewards_old: np.ndarray,
    dones_old: np.ndarray,
    rewards_cand: np.ndarray,
    dones_cand: np.ndarray,
    gamma: float,
) -> dict[str, Any]:
    """Summarize paired CRN environment returns, discounted returns, and completed episodes."""
    r0 = np.asarray(rewards_old, dtype=np.float64)
    r1 = np.asarray(rewards_cand, dtype=np.float64)
    d0 = np.asarray(dones_old, dtype=bool)
    d1 = np.asarray(dones_cand, dtype=bool)

    t_steps, n_envs = r0.shape
    # Mean per-step reward per env -> independent cluster units (size n_envs)
    step_old_env = np.mean(r0, axis=0)
    step_cand_env = np.mean(r1, axis=0)
    step_diff_env = step_cand_env - step_old_env

    # Completed episode return (sum between done signals) inside each env cleanly averaged per env
    def _ep_stats(r_mat: np.ndarray, d_mat: np.ndarray) -> tuple[np.ndarray, float, int]:
        env_ep_means = np.empty(n_envs, dtype=np.float64)
        ep_lens: list[int] = []
        n_eps = 0
        for e in range(n_envs):
            ep_rets: list[float] = []
            cur_ret = 0.0
            cur_len = 0
            disc = 1.0
            for t in range(t_steps):
                cur_ret += disc * float(r_mat[t, e])
                cur_len += 1
                disc *= gamma
                if d_mat[t, e]:
                    ep_rets.append(cur_ret)
                    ep_lens.append(cur_len)
                    cur_ret = 0.0
                    cur_len = 0
                    disc = 1.0
            if not ep_rets and cur_len > 0:
                ep_rets.append(cur_ret)
                ep_lens.append(cur_len)
            n_eps += len(ep_rets)
            env_ep_means[e] = float(np.mean(ep_rets))
        mean_len = float(np.mean(ep_lens)) if ep_lens else float(t_steps)
        return env_ep_means, mean_len, n_eps

    ep_old_env, len_old, n_ep_old = _ep_stats(r0, d0)
    ep_cand_env, len_cand, n_ep_cand = _ep_stats(r1, d1)
    ep_diff_env = ep_cand_env - ep_old_env

    # Also compute undiscounted episode returns (directly summing reward until episode termination)
    def _undisc_ep_means(r_mat: np.ndarray, d_mat: np.ndarray) -> np.ndarray:
        out = np.empty(n_envs, dtype=np.float64)
        for e in range(n_envs):
            ep_rets: list[float] = []
            cur = 0.0
            cur_len = 0
            for t in range(t_steps):
                cur += float(r_mat[t, e])
                cur_len += 1
                if d_mat[t, e]:
                    ep_rets.append(cur)
                    cur = 0.0
                    cur_len = 0
            if not ep_rets and cur_len > 0:
                ep_rets.append(cur)
            out[e] = float(np.mean(ep_rets))
        return out

    u_old_env = _undisc_ep_means(r0, d0)
    u_cand_env = _undisc_ep_means(r1, d1)
    u_diff_env = u_cand_env - u_old_env

    se_denom = math.sqrt(float(n_envs)) if n_envs >= 2 else 1.0
    return {
        "n_eval_envs": int(n_envs),
        "eval_steps": int(t_steps),
        "n_completed_episodes": int(min(n_ep_old, n_ep_cand)),
        "mean_episode_len": float(0.5 * (len_old + len_cand)),
        "old_step_return": float(np.mean(step_old_env)),
        "cand_step_return": float(np.mean(step_cand_env)),
        "diff_step_return": float(np.mean(step_diff_env)),
        "diff_step_se": float(np.std(step_diff_env, ddof=1) / se_denom) if n_envs >= 2 else 0.0,
        "old_disc_ep_return": float(np.mean(ep_old_env)),
        "cand_disc_ep_return": float(np.mean(ep_cand_env)),
        "diff_disc_ep_return": float(np.mean(ep_diff_env)),
        "diff_disc_ep_se": float(np.std(ep_diff_env, ddof=1) / se_denom) if n_envs >= 2 else 0.0,
        "old_ep_return": float(np.mean(u_old_env)),
        "cand_ep_return": float(np.mean(u_cand_env)),
        "diff_ep_return": float(np.mean(u_diff_env)),
        "diff_ep_se": float(np.std(u_diff_env, ddof=1) / se_denom) if n_envs >= 2 else 0.0,
    }


def evaluate_checkpoint_pair(
    eval_fn: Any,
    old_params: Any,
    cand_params: Any,
    eval_seed: int,
    gamma: float,
    independent_action_streams: bool = False,
) -> dict[str, Any]:
    """Evaluate `old_params` vs `cand_params` using common reset & environment step keys."""
    root_key = jax.random.PRNGKey(eval_seed)
    k_reset, k_env, k_act_old, k_act_cand = jax.random.split(root_key, 4)
    if not independent_action_streams:
        k_act_cand = k_act_old
    r_old, d_old = eval_fn(old_params, k_reset, k_env, k_act_old)
    r_cand, d_cand = eval_fn(cand_params, k_reset, k_env, k_act_cand)
    return summarize_paired_returns(
        np.asarray(r_old), np.asarray(d_old), np.asarray(r_cand), np.asarray(d_cand), gamma=gamma
    )
