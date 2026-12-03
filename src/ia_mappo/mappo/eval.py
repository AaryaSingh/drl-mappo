"""Independent paired CRN evaluation of frozen MAPPO checkpoints (PR #4)."""
from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .baseline import ScannedRNN, Transition, batchify, unbatchify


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


def make_heldout_old_rollout_fn(
    env: Any,
    actor_network: Any,
    critic_network: Any,
    use_avail_actions: bool,
    config: dict[str, Any],
    n_eval_envs: int,
    eval_steps: int,
):
    """Build a JIT-compiled held-out old-policy rollout collector sharing exact CRN RNG streams.

    Produces rewards/dones bit-for-bit identical to `make_crn_evaluator` for the same keys while
    also recording the unshuffled `Transition` batch, initial actor carry, and terminal critic
    values so PR #4 can evaluate held-out GAE and MC-return surrogates with zero extra env steps.
    """
    n_actors = env.num_agents * n_eval_envs
    gru_dim = int(config["GRU_HIDDEN_DIM"])
    action_dim = int(env.action_space(env.agents[0]).n)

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
                k: v.squeeze()
                for k, v in unbatchify(act, env.agents, n_eval_envs, env.num_agents).items()
            }

            world_state = last_obs["world_state"].swapaxes(0, 1).reshape((n_actors, -1))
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
            return (next_es, next_obs, done_b, ac_h_next, cr_h_next), (rew_team_env, done_env, tr)

        act_keys = jax.random.split(act_seed, eval_steps)
        step_keys = jax.random.split(env_step_seed, eval_steps)
        (final_es, final_obs, final_done, _final_ac_h, final_cr_h), (rewards_te, dones_te, traj_batch) = jax.lax.scan(
            _step_fn, (env_state, obsv, last_done, ac_h0, cr_h0), (act_keys, step_keys)
        )
        del final_es
        last_ws = final_obs["world_state"].swapaxes(0, 1).reshape((n_actors, -1))
        _, last_val = critic_network.apply(critic_params, final_cr_h, (last_ws[None, :], final_done[None, :]))
        return rewards_te, dones_te, traj_batch, ac_h0, last_val.squeeze()

    return _rollout_old_with_traj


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
) -> dict[str, Any]:
    """Evaluate `old_params` vs `cand_params` using common reset & environment step keys."""
    k_reset, k_env, k_act_old, k_act_cand = split_eval_keys(eval_seed, independent_action_streams)
    r_old, d_old = eval_fn(old_params, k_reset, k_env, k_act_old)
    r_cand, d_cand = eval_fn(cand_params, k_reset, k_env, k_act_cand)
    return summarize_paired_returns(
        np.asarray(r_old), np.asarray(d_old), np.asarray(r_cand), np.asarray(d_cand), gamma=gamma
    )


def evaluate_candidate_against_cached_old(
    eval_fn: Any,
    rewards_old: np.ndarray,
    dones_old: np.ndarray,
    cand_params: Any,
    eval_seed: int,
    gamma: float,
    independent_action_streams: bool = False,
) -> dict[str, Any]:
    """Evaluate `cand_params` against pre-rolled-out `(rewards_old, dones_old)` on identical CRN keys."""
    k_reset, k_env, _k_act_old, k_act_cand = split_eval_keys(eval_seed, independent_action_streams)
    r_cand, d_cand = eval_fn(cand_params, k_reset, k_env, k_act_cand)
    return summarize_paired_returns(
        rewards_old, dones_old, np.asarray(r_cand), np.asarray(d_cand), gamma=gamma
    )
