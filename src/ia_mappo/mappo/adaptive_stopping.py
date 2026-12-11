"""Online adaptive epoch stopping for JaxMARL recurrent MAPPO (Stage 2).

Implements three update-epoch control modes on top of the exact `ActorRNN` / `CriticRNN` /
`ScannedRNN` / GAE / PPO clipping mechanics in `ia_mappo.mappo.baseline`:

* `fixed`: standard MAPPO (identical to `run_upstream_scan_baseline`).
* `kl_stop`: full-batch MAPPO up to `UPDATE_EPOCHS`, rolling back to the last epoch before mean
  `approx_kl` exceeds `TARGET_KL`.
* `split_peak_g1`: zero-extra-sample environment-level train/validation split (`VAL_FRAC`, default
  0.25). On each update, `n_val_envs` environments are randomly held out; PPO epochs run on the
  remaining `n_train_envs` environments, and after each epoch `e = 1..UPDATE_EPOCHS` the unclipped
  first-order surrogate `G1_val(e)` is evaluated on the held-out environments using frozen old-policy
  advantages. The actor rolls back to `argmax_{0 <= e <= UPDATE_EPOCHS} G1_val(e)` (with `G1_val(0) = 0`),
  while the critic trains on all environments so value estimation pays zero split tax.

All modes advance `actor_ts.step` identically per update so linear LR annealing is matched across
methods at equal environment steps.
"""
from __future__ import annotations

import copy
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState

from .baseline import (
    ActorRNN,
    CriticRNN,
    ScannedRNN,
    Transition,
    batchify,
    prepare_mappo_env,
    unbatchify,
)


def _split_actors_by_env(
    x: jax.Array,
    env_indices: jax.Array,
    num_agents: int,
    num_envs: int,
    actor_axis: int,
) -> jax.Array:
    """Select all agents belonging to `env_indices` along `actor_axis` (layout: `(num_agents, num_envs)`)."""
    shape = list(x.shape)
    new_shape = shape[:actor_axis] + [num_agents, num_envs] + shape[actor_axis + 1 :]
    reshaped = jnp.reshape(x, new_shape)
    gathered = jnp.take(reshaped, env_indices, axis=actor_axis + 1)
    out_shape = shape[:actor_axis] + [num_agents * int(env_indices.shape[0])] + shape[actor_axis + 1 :]
    return jnp.reshape(gathered, out_shape)


def _select_transition_envs(
    tb: Transition,
    env_indices: jax.Array,
    num_agents: int,
    num_envs: int,
) -> Transition:
    """Slice a `(T, NUM_ACTORS, ...)` Transition tree to the selected environments."""
    return jax.tree.map(
        lambda x: _split_actors_by_env(x, env_indices, num_agents, num_envs, actor_axis=1),
        tb,
    )


def run_mappo_adaptive(
    config: dict[str, Any],
    rng: jax.Array,
    *,
    raw_env: Any | None = None,
    chunk_updates: int | None = None,
    chunk_callback: Any | None = None,
) -> dict[str, Any]:
    """Run JaxMARL MAPPO with `STOP_MODE` in
    `{'fixed', 'kl_stop', 'split_peak_g1', 'kl_split_peak_g1', 'kl_split_peak_g1_noskip', 'kl_split_refit_g1_noskip'}`."""
    cfg_in = copy.deepcopy(config)
    stop_mode = str(cfg_in.get("STOP_MODE", "fixed"))
    valid_modes = (
        "fixed",
        "kl_stop",
        "split_peak_g1",
        "kl_split_peak_g1",
        "kl_split_peak_g1_noskip",
        "kl_split_refit_g1_noskip",
    )
    if stop_mode not in valid_modes:
        raise ValueError(f"Unknown STOP_MODE: {stop_mode}")
    target_kl = float(cfg_in.get("TARGET_KL", 0.03))
    val_frac = float(cfg_in.get("VAL_FRAC", 0.25))
    use_split = stop_mode in (
        "split_peak_g1",
        "kl_split_peak_g1",
        "kl_split_peak_g1_noskip",
        "kl_split_refit_g1_noskip",
    )

    env, cfg, use_avail = prepare_mappo_env(cfg_in, raw_env=raw_env)
    num_agents = int(env.num_agents)
    num_envs = int(cfg["NUM_ENVS"])
    num_actors = int(cfg["NUM_ACTORS"])
    num_minibatches = int(cfg["NUM_MINIBATCHES"])
    update_epochs = int(cfg["UPDATE_EPOCHS"])
    critic_epochs = int(cfg_in.get("CRITIC_EPOCHS", update_epochs))

    if use_split:
        n_val_envs = max(1, int(round(num_envs * val_frac)))
        n_train_envs = num_envs - n_val_envs
        if n_train_envs < 1:
            raise ValueError(f"VAL_FRAC={val_frac} leaves no training environments for NUM_ENVS={num_envs}")
        n_train_actors = num_agents * n_train_envs
        if n_train_actors % num_minibatches != 0:
            raise ValueError(
                f"{stop_mode} requires num_agents * n_train_envs ({n_train_actors}) "
                f"divisible by NUM_MINIBATCHES ({num_minibatches})"
            )
    else:
        n_val_envs = 0
        n_train_envs = num_envs
        n_train_actors = num_actors

    action_dim = int(env.action_space(env.agents[0]).n)
    _obs_shape = env.observation_space(env.agents[0]).shape
    obs_dim = int(_obs_shape[0]) if isinstance(_obs_shape, tuple) else int(_obs_shape)
    world_dim = env.world_state_size()
    actor_network = ActorRNN(action_dim, config=cfg)
    critic_network = CriticRNN(config=cfg)

    def actor_linear_schedule(count: jax.Array) -> jax.Array:
        frac = 1.0 - (count // (num_minibatches * update_epochs)) / cfg["NUM_UPDATES"]
        return cfg["LR"] * jnp.maximum(frac, 0.0)

    def critic_linear_schedule(count: jax.Array) -> jax.Array:
        frac = 1.0 - (count // (num_minibatches * critic_epochs)) / cfg["NUM_UPDATES"]
        return cfg["LR"] * jnp.maximum(frac, 0.0)

    def init_state(key: jax.Array):
        key, rng_actor, rng_critic, rng_env, rng_loop = jax.random.split(key, 5)
        if use_avail:
            ac_init_x: tuple[Any, ...] = (
                jnp.zeros((1, num_envs, obs_dim)),
                jnp.zeros((1, num_envs)),
                jnp.ones((1, num_envs, action_dim)),
            )
        else:
            ac_init_x = (
                jnp.zeros((1, num_envs, obs_dim)),
                jnp.zeros((1, num_envs)),
            )
        ac_init_h = ScannedRNN.initialize_carry(num_envs, cfg["GRU_HIDDEN_DIM"])
        actor_params = actor_network.init(rng_actor, ac_init_h, ac_init_x)

        cr_init_x = (
            jnp.zeros((1, num_envs, world_dim)),
            jnp.zeros((1, num_envs)),
        )
        cr_init_h = ScannedRNN.initialize_carry(num_envs, cfg["GRU_HIDDEN_DIM"])
        critic_params = critic_network.init(rng_critic, cr_init_h, cr_init_x)

        actor_lr = actor_linear_schedule if cfg.get("ANNEAL_LR", True) else cfg["LR"]
        critic_lr = critic_linear_schedule if cfg.get("ANNEAL_LR", True) else cfg["LR"]
        actor_tx = optax.chain(optax.clip_by_global_norm(cfg["MAX_GRAD_NORM"]), optax.adam(actor_lr, eps=1e-5))
        critic_tx = optax.chain(optax.clip_by_global_norm(cfg["MAX_GRAD_NORM"]), optax.adam(critic_lr, eps=1e-5))
        actor_ts = TrainState.create(apply_fn=actor_network.apply, params=actor_params, tx=actor_tx)
        critic_ts = TrainState.create(apply_fn=critic_network.apply, params=critic_params, tx=critic_tx)

        reset_rng = jax.random.split(rng_env, num_envs)
        obsv, env_state = jax.vmap(env.reset, in_axes=(0,))(reset_rng)
        ac_h0 = ScannedRNN.initialize_carry(num_actors, cfg["GRU_HIDDEN_DIM"])
        cr_h0 = ScannedRNN.initialize_carry(num_actors, cfg["GRU_HIDDEN_DIM"])
        last_done = jnp.zeros((num_actors,), dtype=bool)
        return ((actor_ts, critic_ts), env_state, obsv, last_done, (ac_h0, cr_h0), rng_loop)

    def _eval_g1_on_subset(
        actor_params: Any,
        ac_ih: jax.Array,
        tb_sub: Transition,
        adv_sub: jax.Array,
        n_sub_envs: int,
    ) -> tuple[jax.Array, jax.Array]:
        """Compute unclipped first-order surrogate `G1_hat` and `approx_kl` on a subset of environments."""
        ac_in: tuple[Any, ...] = (
            (tb_sub.obs, tb_sub.done, tb_sub.avail_actions)
            if use_avail
            else (tb_sub.obs, tb_sub.done)
        )
        _, pi = actor_network.apply(actor_params, ac_ih, ac_in)
        log_prob = pi.log_prob(tb_sub.action)
        logratio = log_prob - tb_sub.log_prob
        ratio = jnp.exp(logratio)
        u = jnp.where(tb_sub.active, ratio - 1.0, 0.0)
        kl_elem = jnp.where(tb_sub.active, (ratio - 1.0) - logratio, 0.0)

        # Reshape (T, num_agents * n_sub_envs) -> (T, num_agents, n_sub_envs)
        t_len = tb_sub.action.shape[0]
        u_env = jnp.reshape(u, (t_len, num_agents, n_sub_envs))
        adv_env = jnp.reshape(adv_sub, (t_len, num_agents, n_sub_envs))
        sum_u = jnp.sum(u_env, axis=1)
        adv_team = jnp.mean(adv_env, axis=1)
        g1_val = jnp.mean(adv_team * sum_u)

        active_count = jnp.maximum(jnp.sum(tb_sub.active), 1.0)
        approx_kl = jnp.sum(kl_elem) / active_count
        return g1_val, approx_kl

    def _actor_minibatch_update(actor_ts: TrainState, batch_info: tuple[Any, ...]):
        ac_ih, tb_mb, adv_mb = batch_info

        def _actor_loss_fn(actor_params):
            ac_in_mb: tuple[Any, ...] = (
                (tb_mb.obs, tb_mb.done, tb_mb.avail_actions)
                if use_avail
                else (tb_mb.obs, tb_mb.done)
            )
            _, pi = actor_network.apply(actor_params, ac_ih.squeeze(axis=0), ac_in_mb)
            log_prob = pi.log_prob(tb_mb.action)
            logratio = log_prob - tb_mb.log_prob
            ratio = jnp.exp(logratio)
            if cfg.get("MASK_INACTIVE_ACTOR_LOSS", False):
                act_f = tb_mb.active.astype(jnp.float32)
                act_sum = jnp.maximum(jnp.sum(act_f), 1.0)
                gae_mean = jnp.sum(adv_mb * act_f) / act_sum
                gae_var = jnp.sum(jnp.square(adv_mb - gae_mean) * act_f) / act_sum
                gae_norm = (adv_mb - gae_mean) / (jnp.sqrt(gae_var) + 1e-8)
                loss_a1 = ratio * gae_norm
                loss_a2 = jnp.clip(ratio, 1.0 - cfg["CLIP_EPS_EFF"], 1.0 + cfg["CLIP_EPS_EFF"]) * gae_norm
                loss_actor = -jnp.sum(jnp.minimum(loss_a1, loss_a2) * act_f) / act_sum
                entropy = jnp.sum(pi.entropy() * act_f) / act_sum
                approx_kl = jnp.sum(((ratio - 1.0) - logratio) * act_f) / act_sum
                clip_frac = jnp.sum((jnp.abs(ratio - 1.0) > cfg["CLIP_EPS_EFF"]).astype(jnp.float32) * act_f) / act_sum
            else:
                gae_norm = (adv_mb - adv_mb.mean()) / (adv_mb.std() + 1e-8)
                loss_a1 = ratio * gae_norm
                loss_a2 = jnp.clip(ratio, 1.0 - cfg["CLIP_EPS_EFF"], 1.0 + cfg["CLIP_EPS_EFF"]) * gae_norm
                loss_actor = -jnp.minimum(loss_a1, loss_a2).mean()
                entropy = pi.entropy().mean()
                approx_kl = ((ratio - 1.0) - logratio).mean()
                clip_frac = jnp.mean(jnp.abs(ratio - 1.0) > cfg["CLIP_EPS_EFF"])
            return loss_actor - cfg["ENT_COEF"] * entropy, (loss_actor, entropy, approx_kl, clip_frac)

        (_, a_aux), a_grads = jax.value_and_grad(_actor_loss_fn, has_aux=True)(actor_ts.params)
        actor_ts = actor_ts.apply_gradients(grads=a_grads)
        return actor_ts, {
            "actor_loss": a_aux[0],
            "entropy": a_aux[1],
            "approx_kl": a_aux[2],
            "clip_frac": a_aux[3],
        }

    def _critic_minibatch_update(critic_ts: TrainState, batch_info: tuple[Any, ...]):
        cr_ih, tb_mb, tgt_mb = batch_info

        def _critic_loss_fn(critic_params):
            _, value = critic_network.apply(
                critic_params, cr_ih.squeeze(axis=0), (tb_mb.world_state, tb_mb.done)
            )
            val_clipped = tb_mb.value + (value - tb_mb.value).clip(-cfg["CLIP_EPS_EFF"], cfg["CLIP_EPS_EFF"])
            v_loss_unclipped = jnp.square(value - tgt_mb)
            v_loss_clipped = jnp.square(val_clipped - tgt_mb)
            v_loss = 0.5 * jnp.maximum(v_loss_unclipped, v_loss_clipped).mean()
            return cfg["VF_COEF"] * v_loss, v_loss

        (_, v_loss), c_grads = jax.value_and_grad(_critic_loss_fn, has_aux=True)(critic_ts.params)
        critic_ts = critic_ts.apply_gradients(grads=c_grads)
        return critic_ts, v_loss

    def single_update(runner_state, _unused):
        initial_hstates = runner_state[-2]

        def _env_step(rstate, _u):
            train_states, env_state, last_obs, last_done, hstates, rng_cur = rstate
            rng_cur, rng_act, rng_step = jax.random.split(rng_cur, 3)

            obs_batch = batchify(last_obs, env.agents, num_actors)
            if use_avail and hasattr(env, "get_avail_actions"):
                avail_raw = jax.vmap(env.get_avail_actions)(env_state.env_state)
                avail_batch = jax.lax.stop_gradient(batchify(avail_raw, env.agents, num_actors))
                ac_in: tuple[Any, ...] = (
                    obs_batch[np.newaxis, :],
                    last_done[np.newaxis, :],
                    avail_batch[np.newaxis, :],
                )
            else:
                avail_batch = jnp.ones((num_actors, action_dim), dtype=jnp.float32)
                ac_in = (obs_batch[np.newaxis, :], last_done[np.newaxis, :])

            ac_hstate, pi = actor_network.apply(train_states[0].params, hstates[0], ac_in)
            action = pi.sample(seed=rng_act)
            log_prob = pi.log_prob(action)
            env_act = unbatchify(action, env.agents, num_envs, num_agents)
            env_act = {k: v.squeeze() for k, v in env_act.items()}

            world_state = last_obs["world_state"].swapaxes(0, 1).reshape((num_actors, -1))
            cr_in = (world_state[None, :], last_done[np.newaxis, :])
            cr_hstate, value = critic_network.apply(train_states[1].params, hstates[1], cr_in)

            rng_step_envs = jax.random.split(rng_step, num_envs)
            obsv, env_state, reward, done, info = jax.vmap(env.step, in_axes=(0, 0, 0))(rng_step_envs, env_state, env_act)
            info = jax.tree.map(lambda x: x.reshape((num_actors,)), info)
            done_batch = batchify(done, env.agents, num_actors).squeeze()
            active_batch = (
                (jnp.sum(avail_batch > 0.0, axis=-1) > 1)
                if use_avail
                else jnp.ones((num_actors,), dtype=bool)
            )
            transition = Transition(
                global_done=jnp.tile(done["__all__"], num_agents),
                done=last_done,
                action=action.squeeze(),
                value=value.squeeze(),
                reward=batchify(reward, env.agents, num_actors).squeeze(),
                log_prob=log_prob.squeeze(),
                obs=obs_batch,
                world_state=world_state,
                avail_actions=avail_batch,
                active=active_batch,
                info=info,
            )
            return (train_states, env_state, obsv, done_batch, (ac_hstate, cr_hstate), rng_cur), transition

        runner_state, traj_batch = jax.lax.scan(_env_step, runner_state, None, cfg["NUM_STEPS"])
        train_states, env_state, last_obs, last_done, hstates, rng_cur = runner_state
        actor_ts0, critic_ts0 = train_states

        last_ws = last_obs["world_state"].swapaxes(0, 1).reshape((num_actors, -1))
        _, last_val = critic_network.apply(
            critic_ts0.params, hstates[1], (last_ws[None, :], last_done[np.newaxis, :])
        )
        last_val = last_val.squeeze()

        def _get_advantages(carry, tr: Transition):
            gae, next_val = carry
            delta = tr.reward + cfg["GAMMA"] * next_val * (1.0 - tr.global_done) - tr.value
            gae = delta + cfg["GAMMA"] * cfg["GAE_LAMBDA"] * (1.0 - tr.global_done) * gae
            return (gae, tr.value), gae

        _, advantages = jax.lax.scan(
            _get_advantages,
            (jnp.zeros_like(last_val), last_val),
            traj_batch,
            reverse=True,
            unroll=min(16, cfg["NUM_STEPS"]),
        )
        targets = advantages + traj_batch.value

        # Always train the critic on all NUM_ENVS for UPDATE_EPOCHS (no split tax on critic).
        def _critic_epoch(carry, _u):
            c_ts, u_rng = carry
            u_rng, rng_perm = jax.random.split(u_rng)
            cr_ih_exp = jnp.reshape(initial_hstates[1], (1, num_actors, -1))
            batch = (cr_ih_exp, traj_batch, targets.squeeze())
            perm = jax.random.permutation(rng_perm, num_actors)
            shuffled = jax.tree.map(lambda x: jnp.take(x, perm, axis=1), batch)
            mbs = jax.tree.map(
                lambda x: jnp.swapaxes(
                    jnp.reshape(x, [x.shape[0], num_minibatches, -1] + list(x.shape[2:])), 1, 0
                ),
                shuffled,
            )
            c_ts, v_losses = jax.lax.scan(_critic_minibatch_update, c_ts, mbs)
            return (c_ts, u_rng), v_losses.mean()

        rng_cur, rng_critic_loop, rng_split, rng_actor_loop = jax.random.split(rng_cur, 4)
        (critic_ts_final, _), critic_vlosses = jax.lax.scan(
            _critic_epoch, (critic_ts0, rng_critic_loop), None, critic_epochs
        )
        mean_vloss = critic_vlosses.mean()

        # Prepare actor training data (all envs for fixed/kl_stop, or train_envs for split modes).
        if use_split:
            env_perm = jax.random.permutation(rng_split, num_envs)
            train_env_idx = env_perm[:n_train_envs]
            val_env_idx = env_perm[n_train_envs:]
            ac_ih_tr = _split_actors_by_env(initial_hstates[0], train_env_idx, num_agents, num_envs, actor_axis=0)
            tb_tr = _select_transition_envs(traj_batch, train_env_idx, num_agents, num_envs)
            adv_tr = _split_actors_by_env(advantages, train_env_idx, num_agents, num_envs, actor_axis=1)

            ac_ih_va = _split_actors_by_env(initial_hstates[0], val_env_idx, num_agents, num_envs, actor_axis=0)
            tb_va = _select_transition_envs(traj_batch, val_env_idx, num_agents, num_envs)
            adv_va = _split_actors_by_env(advantages, val_env_idx, num_agents, num_envs, actor_axis=1)
        else:
            ac_ih_tr = initial_hstates[0]
            tb_tr = traj_batch
            adv_tr = advantages
            ac_ih_va = initial_hstates[0]
            tb_va = traj_batch
            adv_va = advantages

        def _actor_epoch(carry, epoch_idx):
            a_ts, best_a_ts, best_score, chosen_ep, chosen_kl, stopped, u_rng = carry
            u_rng, rng_perm = jax.random.split(u_rng)
            ac_ih_exp = jnp.reshape(ac_ih_tr, (1, n_train_actors, -1))
            batch = (ac_ih_exp, tb_tr, adv_tr.squeeze())
            perm = jax.random.permutation(rng_perm, n_train_actors)
            shuffled = jax.tree.map(lambda x: jnp.take(x, perm, axis=1), batch)
            mbs = jax.tree.map(
                lambda x: jnp.swapaxes(
                    jnp.reshape(x, [x.shape[0], num_minibatches, -1] + list(x.shape[2:])), 1, 0
                ),
                shuffled,
            )
            a_ts_next, l_info = jax.lax.scan(_actor_minibatch_update, a_ts, mbs)
            ep_kl = l_info["approx_kl"].mean()

            if stop_mode == "split_peak_g1":
                val_g1, _ = _eval_g1_on_subset(a_ts_next.params, ac_ih_va, tb_va, adv_va, n_val_envs)
                better = val_g1 > best_score
                best_a_ts = jax.tree.map(lambda n, o: jnp.where(better, n, o), a_ts_next, best_a_ts)
                best_score = jnp.where(better, val_g1, best_score)
                chosen_ep = jnp.where(better, epoch_idx + 1, chosen_ep)
                chosen_kl = jnp.where(better, ep_kl, chosen_kl)
                next_carry = (a_ts_next, best_a_ts, best_score, chosen_ep, chosen_kl, stopped, u_rng)
                return next_carry, (l_info, val_g1)
            elif stop_mode in ("kl_split_peak_g1", "kl_split_peak_g1_noskip", "kl_split_refit_g1_noskip"):
                val_g1, _ = _eval_g1_on_subset(a_ts_next.params, ac_ih_va, tb_va, adv_va, n_val_envs)
                exceeded = ep_kl > target_kl
                still_ok = (~stopped) & (~exceeded)
                better = still_ok & (val_g1 > best_score)
                best_a_ts = jax.tree.map(lambda n, o: jnp.where(better, n, o), a_ts_next, best_a_ts)
                best_score = jnp.where(better, val_g1, best_score)
                chosen_ep = jnp.where(better, epoch_idx + 1, chosen_ep)
                chosen_kl = jnp.where(better, ep_kl, chosen_kl)
                stopped = stopped | exceeded
                next_carry = (a_ts_next, best_a_ts, best_score, chosen_ep, chosen_kl, stopped, u_rng)
                return next_carry, (l_info, val_g1)
            elif stop_mode == "kl_stop":
                exceeded = ep_kl > target_kl
                still_ok = (~stopped) & (~exceeded)
                best_a_ts = jax.tree.map(lambda n, o: jnp.where(still_ok, n, o), a_ts_next, best_a_ts)
                chosen_ep = jnp.where(still_ok, epoch_idx + 1, chosen_ep)
                chosen_kl = jnp.where(still_ok, ep_kl, chosen_kl)
                stopped = stopped | exceeded
                next_carry = (a_ts_next, best_a_ts, best_score, chosen_ep, chosen_kl, stopped, u_rng)
                return next_carry, (l_info, jnp.array(0.0, dtype=jnp.float32))
            else:
                next_carry = (a_ts_next, a_ts_next, best_score, epoch_idx + 1, ep_kl, stopped, u_rng)
                return next_carry, (l_info, jnp.array(0.0, dtype=jnp.float32))

        init_best_score = jnp.array(
            -jnp.inf if stop_mode in ("kl_split_peak_g1_noskip", "kl_split_refit_g1_noskip") else 0.0,
            dtype=jnp.float32,
        )
        rng_actor_loop, rng_refit_loop = jax.random.split(rng_actor_loop)
        init_actor_carry = (
            actor_ts0,
            actor_ts0,
            init_best_score,
            jnp.array(0, dtype=jnp.int32),
            jnp.array(0.0, dtype=jnp.float32),
            jnp.array(False),
            rng_actor_loop,
        )
        final_actor_carry, (epoch_l_info, epoch_val_g1) = jax.lax.scan(
            _actor_epoch, init_actor_carry, jnp.arange(update_epochs, dtype=jnp.int32)
        )
        a_ts_end, best_a_ts, best_val_g1, chosen_ep, chosen_kl, _, _ = final_actor_carry

        if stop_mode == "kl_split_refit_g1_noskip":
            # Zero-sample-tax refit: train on 100% of environments for up to `chosen_ep`
            # epochs from `actor_ts0`, guarded by the same KL trust region.
            target_ep = chosen_ep

            def _refit_epoch(carry, epoch_idx):
                r_ts, r_best_ts, r_ep, r_kl, r_stopped, r_rng = carry
                r_rng, rng_perm = jax.random.split(r_rng)
                ac_ih_full = jnp.reshape(initial_hstates[0], (1, num_actors, -1))
                batch_full = (ac_ih_full, traj_batch, advantages.squeeze())
                perm = jax.random.permutation(rng_perm, num_actors)
                shuffled = jax.tree.map(lambda x: jnp.take(x, perm, axis=1), batch_full)
                mbs = jax.tree.map(
                    lambda x: jnp.swapaxes(
                        jnp.reshape(x, [x.shape[0], num_minibatches, -1] + list(x.shape[2:])), 1, 0
                    ),
                    shuffled,
                )
                r_ts_next, r_info = jax.lax.scan(_actor_minibatch_update, r_ts, mbs)
                ep_kl = r_info["approx_kl"].mean()
                exceeded = ep_kl > target_kl
                still_ok = (epoch_idx < target_ep) & (~r_stopped) & (~exceeded)
                r_best_ts = jax.tree.map(lambda n, o: jnp.where(still_ok, n, o), r_ts_next, r_best_ts)
                r_ep = jnp.where(still_ok, epoch_idx + 1, r_ep)
                r_kl = jnp.where(still_ok, ep_kl, r_kl)
                r_stopped = r_stopped | exceeded | (epoch_idx + 1 >= target_ep)
                return (r_ts_next, r_best_ts, r_ep, r_kl, r_stopped, r_rng), r_info

            init_refit_carry = (
                actor_ts0,
                actor_ts0,
                jnp.array(0, dtype=jnp.int32),
                jnp.array(0.0, dtype=jnp.float32),
                jnp.array(False),
                rng_refit_loop,
            )
            final_refit_carry, epoch_l_info = jax.lax.scan(
                _refit_epoch, init_refit_carry, jnp.arange(update_epochs, dtype=jnp.int32)
            )
            a_ts_end, best_a_ts, chosen_ep, chosen_kl, _, _ = final_refit_carry

        # Preserve identical LR schedule progression across modes by keeping `step` at full-update count.
        actor_ts_final = best_a_ts.replace(step=a_ts_end.step)
        next_runner_state = ((actor_ts_final, critic_ts_final), env_state, last_obs, last_done, hstates, rng_cur)

        ret = traj_batch.info.get("returned_episode_returns")
        win = traj_batch.info.get("returned_won_episode")
        metrics = {
            "mean_return": jnp.mean(ret[-1]) if ret is not None else jnp.array(jnp.nan),
            "mean_win": jnp.mean(win[-1]) if win is not None else jnp.array(jnp.nan),
            "actor_loss": epoch_l_info["actor_loss"].mean(),
            "value_loss": mean_vloss,
            "entropy": epoch_l_info["entropy"].mean(),
            "approx_kl": chosen_kl,
            "clip_frac": epoch_l_info["clip_frac"].mean(),
            "chosen_epoch": chosen_ep.astype(jnp.float32),
            "best_val_g1": jnp.where(jnp.isfinite(best_val_g1), best_val_g1, 0.0),
            "last_val_g1": epoch_val_g1[-1],
        }
        return next_runner_state, metrics

    cb_ctx = {
        "env": env,
        "actor_network": actor_network,
        "use_avail_actions": use_avail,
        "config": cfg,
    }
    total_updates = int(cfg["NUM_UPDATES"])
    if chunk_updates is None or int(chunk_updates) <= 0 or int(chunk_updates) >= total_updates:
        @jax.jit
        def _run(key: jax.Array):
            rstate0 = init_state(key)
            rstate_final, metrics = jax.lax.scan(single_update, rstate0, None, total_updates)
            return rstate_final, metrics

        rstate_final, metrics = _run(rng)
        metrics_np = jax.tree.map(np.asarray, metrics)
        if chunk_callback is not None:
            chunk_callback(total_updates, total_updates, rstate_final[0][0].params, metrics_np, cb_ctx)
    else:
        c_len = int(chunk_updates)
        _init = jax.jit(init_state)

        @jax.jit
        def _run_chunk(rstate):
            return jax.lax.scan(single_update, rstate, None, c_len)

        rstate_final = _init(rng)
        chunk_metrics_list: list[dict[str, np.ndarray]] = []
        done_updates = 0
        n_full = total_updates // c_len
        for _ in range(n_full):
            rstate_final, cm = _run_chunk(rstate_final)
            cm_np = jax.tree.map(np.asarray, cm)
            chunk_metrics_list.append(cm_np)
            done_updates += c_len
            if chunk_callback is not None:
                chunk_callback(done_updates, total_updates, rstate_final[0][0].params, cm_np, cb_ctx)

        rem = total_updates % c_len
        if rem > 0:
            @jax.jit
            def _run_rem(rstate):
                return jax.lax.scan(single_update, rstate, None, rem)

            rstate_final, cm = _run_rem(rstate_final)
            cm_np = jax.tree.map(np.asarray, cm)
            chunk_metrics_list.append(cm_np)
            done_updates += rem
            if chunk_callback is not None:
                chunk_callback(done_updates, total_updates, rstate_final[0][0].params, cm_np, cb_ctx)

        metrics_np = {
            k: np.concatenate([cm[k] for cm in chunk_metrics_list], axis=0)
            for k in chunk_metrics_list[0]
        }

    return {
        "config": cfg,
        "env": env,
        "actor_network": actor_network,
        "critic_network": critic_network,
        "use_avail_actions": use_avail,
        "actor_params": rstate_final[0][0].params,
        "critic_params": rstate_final[0][1].params,
        "metrics": metrics_np,
    }


def evaluate_policy_rollouts(
    env: Any,
    actor_network: ActorRNN,
    actor_params: Any,
    *,
    num_envs: int,
    num_steps: int,
    use_avail_actions: bool,
    gru_hidden_dim: int,
    seed: int,
) -> dict[str, float]:
    """Evaluate a trained actor on `num_envs` independent held-out episodes."""
    num_agents = int(env.num_agents)
    num_actors = num_agents * int(num_envs)
    action_dim = int(env.action_space(env.agents[0]).n)

    @jax.jit
    def _eval(key: jax.Array):
        key, k_reset = jax.random.split(key)
        obsv, env_state = jax.vmap(env.reset, in_axes=(0,))(jax.random.split(k_reset, num_envs))
        ac_h = ScannedRNN.initialize_carry(num_actors, gru_hidden_dim)
        last_done = jnp.zeros((num_actors,), dtype=bool)

        def _step(carry, _u):
            es, obs, done_prev, h, k = carry
            k, k_act, k_step = jax.random.split(k, 3)
            obs_b = batchify(obs, env.agents, num_actors)
            if use_avail_actions and hasattr(env, "get_avail_actions"):
                avail_raw = jax.vmap(env.get_avail_actions)(es.env_state)
                avail_b = batchify(avail_raw, env.agents, num_actors)
                ac_in: tuple[Any, ...] = (obs_b[None, :], done_prev[None, :], avail_b[None, :])
            else:
                ac_in = (obs_b[None, :], done_prev[None, :])
            h_next, pi = actor_network.apply(actor_params, h, ac_in)
            act = pi.sample(seed=k_act)
            env_act = {a: v.squeeze() for a, v in unbatchify(act, env.agents, num_envs, num_agents).items()}
            obsv_n, es_n, rew, done_n, info = jax.vmap(env.step, in_axes=(0, 0, 0))(
                jax.random.split(k_step, num_envs), es, env_act
            )
            done_b = batchify(done_n, env.agents, num_actors).squeeze()
            done_all = done_n["__all__"]
            ret_ep = info["returned_episode_returns"]
            # ret_ep has shape (num_envs,) or (num_envs, num_agents); take mean over agents if 2D
            if ret_ep.ndim == 2:
                ret_ep = jnp.mean(ret_ep, axis=-1)
            win_ep = info.get("returned_won_episode", jnp.full((num_envs,), jnp.nan))
            if win_ep.ndim == 2:
                win_ep = jnp.mean(win_ep, axis=-1)
            return (es_n, obsv_n, done_b, h_next, k), (done_all, ret_ep, win_ep)

        _, (done_seq, ret_seq, win_seq) = jax.lax.scan(_step, (env_state, obsv, last_done, ac_h, key), None, num_steps)
        # First completed episode per env
        has_done = jnp.any(done_seq, axis=0)
        first_idx = jnp.argmax(done_seq, axis=0)
        env_idx = jnp.arange(num_envs)
        first_ret = ret_seq[first_idx, env_idx]
        first_win = win_seq[first_idx, env_idx]
        return has_done, first_ret, first_win

    has_done, first_ret, first_win = _eval(jax.random.PRNGKey(int(seed)))
    has_done_np = np.asarray(has_done, dtype=bool)
    ret_np = np.asarray(first_ret, dtype=np.float64)
    win_np = np.asarray(first_win, dtype=np.float64)
    done_frac = float(np.mean(has_done_np))
    valid_ret = ret_np[has_done_np] if np.any(has_done_np) else ret_np
    valid_win = win_np[has_done_np] if np.any(has_done_np) else win_np
    win_mean = float(np.nanmean(valid_win)) if np.any(np.isfinite(valid_win)) else float("nan")
    return {
        "eval_return_mean": float(np.mean(valid_ret)),
        "eval_return_se": float(np.std(valid_ret, ddof=1) / np.sqrt(max(len(valid_ret), 1))),
        "eval_win_rate": win_mean,
        "eval_complete_frac": done_frac,
    }
