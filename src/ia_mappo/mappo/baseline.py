"""Faithful JaxMARL recurrent MAPPO baseline with read-only checkpoint hooks.

Upstream source:
- Repository: https://github.com/FLAIROx/JaxMARL
- Commit:     3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f
- License:    Apache-2.0
- Files:      baselines/MAPPO/mappo_rnn_mpe.py, baselines/MAPPO/mappo_rnn_smax.py

Documented deviations from upstream script:
1. Refactored single-file Hydra/WandB script into reusable pure functions while preserving
   exact ScannedRNN, ActorRNN, CriticRNN, GAE, PPO clipping, entropy, gradient clipping,
   Adam schedule, and actor-minibatch shuffling math.
2. Added optional `use_avail_actions` flag cleanly supporting both MPE (`False`) and
   SMAX/masked discrete environments (`True`).
3. Replaced monolithic outer `lax.scan` with per-update JIT calls (`run_mappo_instrumented`)
   that yield immutable trajectory + epoch parameter snapshots without altering RNG streams,
   gradients, or optimizer state (verified by exact equivalence unit tests against `run_upstream_scan_baseline`).
"""
from __future__ import annotations

import copy
import functools
from typing import Any, Callable, Dict, NamedTuple, Sequence

import distrax
import flax.linen as nn
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import jaxmarl
from jaxmarl.wrappers.baselines import LogWrapper, MPELogWrapper, SMAXLogWrapper
import numpy as np
import optax
from flax.linen.initializers import constant, orthogonal

from .wrappers import (
    UPSTREAM_JAXMARL_COMMIT,
    UPSTREAM_JAXMARL_LICENSE,
    UPSTREAM_JAXMARL_REPO,
    HanabiWorldStateWrapper,
    SMAXWorldStateWrapper,
    WorldStateWrapper,
)


def default_mpe_config(**overrides: Any) -> dict[str, Any]:
    """Return upstream JaxMARL `mappo_homogenous_rnn_mpe.yaml` defaults plus safe overrides."""
    cfg: dict[str, Any] = {
        "LR": 2e-3,
        "NUM_ENVS": 16,
        "NUM_STEPS": 128,
        "TOTAL_TIMESTEPS": 200_000,
        "FC_DIM_SIZE": 128,
        "GRU_HIDDEN_DIM": 128,
        "UPDATE_EPOCHS": 4,
        "NUM_MINIBATCHES": 4,
        "GAMMA": 0.99,
        "GAE_LAMBDA": 0.95,
        "CLIP_EPS": 0.2,
        "SCALE_CLIP_EPS": False,
        "ENT_COEF": 0.01,
        "VF_COEF": 0.5,
        "MAX_GRAD_NORM": 0.5,
        "ACTIVATION": "tanh",
        "ENV_NAME": "MPE_simple_spread_v3",
        "ENV_KWARGS": {},
        "ANNEAL_LR": True,
        "USE_AVAIL_ACTIONS": None,
        "MASK_INACTIVE_ACTOR_LOSS": False,
        "ACTOR_ARCH": "gru",
        "SHARE_ACTOR_PARAMS": True,
        "CRITIC_TYPE": "centralized",
        "CRITIC_STATE_MODE": "concat_obs",
        "OPTIMIZER_MODE": "standard",
        "KL_LIMIT": 0.05,
        "OC_ESTIMATOR": "sgd_trace_heuristic",
        "OC_COEF": 1.0,
        "VAL_ENVS": 0,
        "SEED": 0,
    }
    cfg.update(copy.deepcopy(overrides))
    return cfg


def default_hanabi_config(**overrides: Any) -> dict[str, Any]:
    """Return JaxMARL-style Hanabi recurrent MAPPO baseline config (width 128)."""
    cfg: dict[str, Any] = {
        "LR": 5e-4,
        "NUM_ENVS": 128,
        "NUM_STEPS": 128,
        "TOTAL_TIMESTEPS": 10_000_000,
        "FC_DIM_SIZE": 128,
        "GRU_HIDDEN_DIM": 128,
        "UPDATE_EPOCHS": 4,
        "NUM_MINIBATCHES": 4,
        "GAMMA": 0.99,
        "GAE_LAMBDA": 0.95,
        "CLIP_EPS": 0.2,
        "SCALE_CLIP_EPS": False,
        "ENT_COEF": 0.01,
        "VF_COEF": 0.5,
        "MAX_GRAD_NORM": 0.5,
        "ACTIVATION": "relu",
        "ENV_NAME": "hanabi",
        "ENV_KWARGS": {},
        "ANNEAL_LR": False,
        "USE_AVAIL_ACTIONS": True,
        "MASK_INACTIVE_ACTOR_LOSS": True,
        "ACTOR_ARCH": "gru",
        "SHARE_ACTOR_PARAMS": True,
        "CRITIC_TYPE": "centralized",
        "CRITIC_STATE_MODE": "concat_obs",
        "OPTIMIZER_MODE": "standard",
        "KL_LIMIT": 0.05,
        "OC_ESTIMATOR": "sgd_trace_heuristic",
        "OC_COEF": 1.0,
        "VAL_ENVS": 0,
        "SEED": 0,
    }
    cfg.update(copy.deepcopy(overrides))
    return cfg


def default_hanabi_original_mappo_config(**overrides: Any) -> dict[str, Any]:
    """Return original-paper-style (Yu et al., 2022) recurrent MAPPO Hanabi config."""
    merged: dict[str, Any] = {
        "LR": 7e-4,
        "UPDATE_EPOCHS": 15,
        "NUM_MINIBATCHES": 1,
        "CRITIC_STATE_MODE": "agent_specific",
    }
    merged.update(overrides)
    return default_hanabi_config(**merged)


def default_hanabi_ippo_config(**overrides: Any) -> dict[str, Any]:
    """Return recurrent IPPO Hanabi baseline config (decentralized critic on local obs)."""
    merged: dict[str, Any] = {"CRITIC_TYPE": "decentralized"}
    merged.update(overrides)
    return default_hanabi_config(**merged)


class ScannedRNN(nn.Module):
    """Exact port of upstream JaxMARL `ScannedRNN` (GRUCell with episode-done carry resets)."""

    @functools.partial(
        nn.scan,
        variable_broadcast="params",
        in_axes=0,
        out_axes=0,
        split_rngs={"params": False},
    )
    @nn.compact
    def __call__(self, carry: jax.Array, x: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        rnn_state = carry
        ins, resets = x
        rnn_state = jnp.where(
            resets[:, np.newaxis],
            self.initialize_carry(*rnn_state.shape),
            rnn_state,
        )
        new_rnn_state, y = nn.GRUCell(features=ins.shape[1])(rnn_state, ins)
        return new_rnn_state, y

    @staticmethod
    def initialize_carry(batch_size: int, hidden_size: int) -> jax.Array:
        cell = nn.GRUCell(features=hidden_size)
        return cell.initialize_carry(jax.random.PRNGKey(0), (batch_size, hidden_size))


class ActorRNN(nn.Module):
    """Shared-parameter recurrent PPO actor matching upstream JaxMARL `ActorRNN`."""

    action_dim: int
    config: Dict[str, Any]

    @nn.compact
    def __call__(self, hidden: jax.Array, x: tuple[Any, ...]) -> tuple[jax.Array, distrax.Categorical]:
        if len(x) == 3:
            obs, dones, avail_actions = x
        else:
            obs, dones = x
            avail_actions = None

        embedding = nn.Dense(
            self.config["FC_DIM_SIZE"],
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
        )(obs)
        embedding = nn.relu(embedding)

        rnn_in = (embedding, dones)
        hidden, embedding = ScannedRNN()(hidden, rnn_in)

        actor_mean = nn.Dense(
            self.config["GRU_HIDDEN_DIM"],
            kernel_init=orthogonal(2),
            bias_init=constant(0.0),
        )(embedding)
        actor_mean = nn.relu(actor_mean)
        action_logits = nn.Dense(
            self.action_dim,
            kernel_init=orthogonal(0.01),
            bias_init=constant(0.0),
        )(actor_mean)

        if avail_actions is not None:
            unavail_actions = 1.0 - avail_actions
            action_logits = action_logits - (unavail_actions * 1e10)

        pi = distrax.Categorical(logits=action_logits)
        return hidden, pi


class ActorMLP(nn.Module):
    """Feedforward MLP actor matching `ActorRNN` input/output signature."""

    action_dim: int
    config: Dict[str, Any]

    @nn.compact
    def __call__(self, hidden: jax.Array, x: tuple[Any, ...]) -> tuple[jax.Array, distrax.Categorical]:
        if len(x) == 3:
            obs, _dones, avail_actions = x
        else:
            obs, _dones = x
            avail_actions = None

        h1 = nn.Dense(
            self.config["FC_DIM_SIZE"],
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
        )(obs)
        h1 = nn.relu(h1)

        h2 = nn.Dense(
            self.config["GRU_HIDDEN_DIM"],
            kernel_init=orthogonal(2),
            bias_init=constant(0.0),
        )(h1)
        h2 = nn.relu(h2)
        action_logits = nn.Dense(
            self.action_dim,
            kernel_init=orthogonal(0.01),
            bias_init=constant(0.0),
        )(h2)

        if avail_actions is not None:
            unavail_actions = 1.0 - avail_actions
            action_logits = action_logits - (unavail_actions * 1e10)

        pi = distrax.Categorical(logits=action_logits)
        return hidden, pi


class ActorIndependent(nn.Module):
    """Per-agent independent actor wrapper preserving `(T, num_agents * n_envs, ...)` layout."""

    action_dim: int
    config: Dict[str, Any]
    num_agents: int
    arch: str = "gru"

    @nn.compact
    def __call__(self, hidden: jax.Array, x: tuple[Any, ...]) -> tuple[jax.Array, distrax.Categorical]:
        has_avail = len(x) == 3
        obs, dones = x[0], x[1]
        avail_actions = x[2] if has_avail else None
        t_steps, n_actors = obs.shape[0], obs.shape[1]
        if n_actors % self.num_agents != 0:
            raise ValueError(f"Expected n_actors ({n_actors}) divisible by num_agents ({self.num_agents})")
        n_envs = n_actors // self.num_agents

        obs_a = obs.reshape((t_steps, self.num_agents, n_envs, obs.shape[-1]))
        dones_a = dones.reshape((t_steps, self.num_agents, n_envs))
        h_a = hidden.reshape((self.num_agents, n_envs, hidden.shape[-1]))
        avail_a = (
            avail_actions.reshape((t_steps, self.num_agents, n_envs, avail_actions.shape[-1]))
            if avail_actions is not None
            else None
        )

        sub_cls = ActorRNN if self.arch == "gru" else ActorMLP
        h_out = []
        logits_out = []
        for i in range(self.num_agents):
            sub_actor = sub_cls(self.action_dim, config=self.config, name=f"agent_{i}")
            sub_x: tuple[Any, ...] = (
                (obs_a[:, i], dones_a[:, i], avail_a[:, i])
                if avail_a is not None
                else (obs_a[:, i], dones_a[:, i])
            )
            hi, pi_i = sub_actor(h_a[i], sub_x)
            h_out.append(hi)
            logits_out.append(pi_i.logits)

        h_next = jnp.stack(h_out, axis=0).reshape((n_actors, hidden.shape[-1]))
        logits = jnp.stack(logits_out, axis=1).reshape((t_steps, n_actors, self.action_dim))
        return h_next, distrax.Categorical(logits=logits)


def build_actor_network(action_dim: int, config: dict[str, Any], num_agents: int) -> nn.Module:
    """Instantiate configured actor (`gru` or `mlp`, shared or independent)."""
    arch = str(config.get("ACTOR_ARCH", "gru")).lower()
    if arch not in {"gru", "mlp"}:
        raise ValueError(f"Unsupported ACTOR_ARCH '{arch}'; expected 'gru' or 'mlp'")
    share = bool(config.get("SHARE_ACTOR_PARAMS", True))
    if share:
        return ActorRNN(action_dim, config=config) if arch == "gru" else ActorMLP(action_dim, config=config)
    return ActorIndependent(action_dim, config=config, num_agents=int(num_agents), arch=arch)


def count_params(params: Any) -> int:
    """Return total scalar parameter count in a JAX/Flax parameter pytree."""
    return int(sum(int(np.prod(x.shape)) for x in jax.tree.leaves(params)))


class CriticRNN(nn.Module):
    """Centralized recurrent critic matching upstream JaxMARL `CriticRNN`."""

    config: Dict[str, Any]

    @nn.compact
    def __call__(self, hidden: jax.Array, x: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        world_state, dones = x
        embedding = nn.Dense(
            self.config["FC_DIM_SIZE"],
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
        )(world_state)
        embedding = nn.relu(embedding)

        rnn_in = (embedding, dones)
        hidden, embedding = ScannedRNN()(hidden, rnn_in)

        critic = nn.Dense(
            self.config["GRU_HIDDEN_DIM"],
            kernel_init=orthogonal(2),
            bias_init=constant(0.0),
        )(embedding)
        critic = nn.relu(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(critic)
        return hidden, jnp.squeeze(critic, axis=-1)


class Transition(NamedTuple):
    """Unshuffled rollout step storage preserving agent/env sequence structure."""

    global_done: jax.Array
    done: jax.Array
    action: jax.Array
    value: jax.Array
    reward: jax.Array
    log_prob: jax.Array
    obs: jax.Array
    world_state: jax.Array
    avail_actions: jax.Array
    active: jax.Array
    info: dict[str, jax.Array]


def batchify(x: dict[str, jax.Array], agent_list: Sequence[str], num_actors: int) -> jax.Array:
    stacked = jnp.stack([x[a] for a in agent_list])
    return stacked.reshape((num_actors, -1))


def unbatchify(x: jax.Array, agent_list: Sequence[str], num_envs: int, num_agents: int) -> dict[str, jax.Array]:
    reshaped = x.reshape((num_agents, num_envs, -1))
    return {a: reshaped[i] for i, a in enumerate(agent_list)}


def prepare_mappo_env(config: dict[str, Any], raw_env: Any | None = None) -> tuple[Any, dict[str, Any], bool]:
    """Instantiate JaxMARL env + WorldState + Log wrapper identically to upstream MAPPO."""
    cfg = copy.deepcopy(config)
    if raw_env is None:
        env_kwargs = copy.deepcopy(cfg.get("ENV_KWARGS", {}))
        if "SMAX" in str(cfg["ENV_NAME"]) and "map_name" in env_kwargs and "scenario" not in env_kwargs:
            from jaxmarl.environments.smax import map_name_to_scenario

            env_kwargs["scenario"] = map_name_to_scenario(str(env_kwargs.pop("map_name")))
        env = jaxmarl.make(cfg["ENV_NAME"], **env_kwargs)
    else:
        env = raw_env
    cfg["NUM_AGENTS"] = env.num_agents
    cfg["NUM_ACTORS"] = env.num_agents * cfg["NUM_ENVS"]
    opt_mode = str(cfg.get("OPTIMIZER_MODE", "standard"))
    if opt_mode not in {"standard", "kl_early_stop", "heldout_g1", "validation_placebo", "oc_mappo"}:
        raise ValueError(f"Unsupported OPTIMIZER_MODE '{opt_mode}'")
    val_envs = (
        int(cfg.get("VAL_ENVS", 0)) or max(4, int(cfg["NUM_ENVS"]) // 4)
        if opt_mode in {"heldout_g1", "validation_placebo"}
        else 0
    )
    cfg["VAL_ENVS"] = val_envs
    cfg["ENV_STEPS_PER_UPDATE"] = int(cfg["NUM_STEPS"]) * (int(cfg["NUM_ENVS"]) + val_envs)
    cfg["NUM_UPDATES"] = int(cfg["TOTAL_TIMESTEPS"] // cfg["ENV_STEPS_PER_UPDATE"])
    if cfg["NUM_UPDATES"] < 1:
        raise ValueError(
            f"TOTAL_TIMESTEPS ({cfg['TOTAL_TIMESTEPS']}) < ENV_STEPS_PER_UPDATE ({cfg['ENV_STEPS_PER_UPDATE']})"
        )
    if (cfg["NUM_ACTORS"] * cfg["NUM_STEPS"]) % cfg["NUM_MINIBATCHES"] != 0:
        raise ValueError("NUM_ACTORS must be divisible by NUM_MINIBATCHES for recurrent actor batch splitting")
    if cfg["NUM_ACTORS"] % cfg["NUM_MINIBATCHES"] != 0:
        raise ValueError(f"NUM_ACTORS ({cfg['NUM_ACTORS']}) must be divisible by NUM_MINIBATCHES ({cfg['NUM_MINIBATCHES']})")

    cfg["MINIBATCH_SIZE"] = cfg["NUM_ACTORS"] * cfg["NUM_STEPS"] // cfg["NUM_MINIBATCHES"]
    cfg["CLIP_EPS_EFF"] = cfg["CLIP_EPS"] / env.num_agents if cfg.get("SCALE_CLIP_EPS", False) else cfg["CLIP_EPS"]

    is_mpe = cfg.get("ENV_NAME", "").startswith("MPE_") and raw_env is None
    is_smax = "SMAX" in cfg.get("ENV_NAME", "") and raw_env is None
    is_hanabi = "hanabi" in cfg.get("ENV_NAME", "").lower() and raw_env is None
    use_avail = bool((is_smax or is_hanabi) if cfg.get("USE_AVAIL_ACTIONS") is None else cfg["USE_AVAIL_ACTIONS"])

    if is_mpe:
        env = WorldStateWrapper(env)
        env = MPELogWrapper(env)
    elif is_smax:
        env = SMAXWorldStateWrapper(env, obs_with_agent_id=cfg.get("OBS_WITH_AGENT_ID", True))
        env = SMAXLogWrapper(env)
    elif is_hanabi:
        env = HanabiWorldStateWrapper(
            env,
            obs_with_agent_id=cfg.get("OBS_WITH_AGENT_ID", True),
            critic_state_mode=str(cfg.get("CRITIC_STATE_MODE", "concat_obs")),
        )
        env = LogWrapper(env)
    else:
        env = WorldStateWrapper(env)
        env = LogWrapper(env)
    return env, cfg, use_avail


def _build_mappo_components(
    config: dict[str, Any],
    raw_env: Any | None = None,
    *,
    capture_rollout_states: bool = False,
):
    env, cfg, use_avail = prepare_mappo_env(config, raw_env=raw_env)
    action_dim = int(env.action_space(env.agents[0]).n)
    _obs_shape = env.observation_space(env.agents[0]).shape
    obs_dim = int(_obs_shape[0]) if isinstance(_obs_shape, tuple) else int(_obs_shape)
    world_dim = env.world_state_size()
    critic_is_central = str(cfg.get("CRITIC_TYPE", "centralized")) == "centralized"
    critic_obs_dim = world_dim if critic_is_central else obs_dim
    actor_network = build_actor_network(action_dim, cfg, env.num_agents)
    critic_network = CriticRNN(config=cfg)

    def linear_schedule(count: jax.Array) -> jax.Array:
        frac = 1.0 - (count // (cfg["NUM_MINIBATCHES"] * cfg["UPDATE_EPOCHS"])) / cfg["NUM_UPDATES"]
        return cfg["LR"] * frac

    def init_state(rng: jax.Array):
        rng, rng_actor, rng_critic, rng_env, rng_loop = jax.random.split(rng, 5)
        init_batch = cfg["NUM_ENVS"] if bool(cfg.get("SHARE_ACTOR_PARAMS", True)) else cfg["NUM_ACTORS"]
        if use_avail:
            ac_init_x: tuple[Any, ...] = (
                jnp.zeros((1, init_batch, obs_dim)),
                jnp.zeros((1, init_batch)),
                jnp.ones((1, init_batch, action_dim)),
            )
        else:
            ac_init_x = (
                jnp.zeros((1, init_batch, obs_dim)),
                jnp.zeros((1, init_batch)),
            )
        ac_init_h = ScannedRNN.initialize_carry(init_batch, cfg["GRU_HIDDEN_DIM"])
        actor_params = actor_network.init(rng_actor, ac_init_h, ac_init_x)

        cr_init_x = (
            jnp.zeros((1, cfg["NUM_ENVS"], critic_obs_dim)),
            jnp.zeros((1, cfg["NUM_ENVS"])),
        )
        cr_init_h = ScannedRNN.initialize_carry(cfg["NUM_ENVS"], cfg["GRU_HIDDEN_DIM"])
        critic_params = critic_network.init(rng_critic, cr_init_h, cr_init_x)

        lr = linear_schedule if cfg.get("ANNEAL_LR", True) else cfg["LR"]
        actor_tx = optax.chain(optax.clip_by_global_norm(cfg["MAX_GRAD_NORM"]), optax.adam(lr, eps=1e-5))
        critic_tx = optax.chain(optax.clip_by_global_norm(cfg["MAX_GRAD_NORM"]), optax.adam(lr, eps=1e-5))
        actor_ts = TrainState.create(apply_fn=actor_network.apply, params=actor_params, tx=actor_tx)
        critic_ts = TrainState.create(apply_fn=critic_network.apply, params=critic_params, tx=critic_tx)

        reset_rng = jax.random.split(rng_env, cfg["NUM_ENVS"])
        obsv, env_state = jax.vmap(env.reset, in_axes=(0,))(reset_rng)
        ac_h0 = ScannedRNN.initialize_carry(cfg["NUM_ACTORS"], cfg["GRU_HIDDEN_DIM"])
        cr_h0 = ScannedRNN.initialize_carry(cfg["NUM_ACTORS"], cfg["GRU_HIDDEN_DIM"])
        last_done = jnp.zeros((cfg["NUM_ACTORS"],), dtype=bool)
        runner_state = ((actor_ts, critic_ts), env_state, obsv, last_done, (ac_h0, cr_h0), rng_loop)
        return runner_state

    def single_update_step(update_runner_state, unused):
        runner_state, update_steps = update_runner_state
        old_actor_params = runner_state[0][0].params
        old_actor_opt_state = runner_state[0][0].opt_state
        old_actor_step = runner_state[0][0].step
        old_critic_params = runner_state[0][1].params
        initial_hstates = runner_state[-2]

        def _env_step(rstate, _unused):
            train_states, env_state, last_obs, last_done, hstates, rng = rstate
            env_state_pre = env_state
            last_obs_pre = last_obs
            ac_hstate_pre = hstates[0]
            rng, rng_act, rng_step = jax.random.split(rng, 3)

            obs_batch = batchify(last_obs, env.agents, cfg["NUM_ACTORS"])
            if use_avail and hasattr(env, "get_avail_actions"):
                avail_raw = jax.vmap(env.get_avail_actions)(env_state.env_state)
                avail_batch = jax.lax.stop_gradient(batchify(avail_raw, env.agents, cfg["NUM_ACTORS"]))
                ac_in: tuple[Any, ...] = (
                    obs_batch[np.newaxis, :],
                    last_done[np.newaxis, :],
                    avail_batch[np.newaxis, :],
                )
            else:
                avail_batch = jnp.ones((cfg["NUM_ACTORS"], action_dim), dtype=jnp.float32)
                ac_in = (
                    obs_batch[np.newaxis, :],
                    last_done[np.newaxis, :],
                )

            ac_hstate, pi = actor_network.apply(train_states[0].params, hstates[0], ac_in)
            action = pi.sample(seed=rng_act)
            log_prob = pi.log_prob(action)
            env_act = unbatchify(action, env.agents, cfg["NUM_ENVS"], env.num_agents)
            env_act = {k: v.squeeze() for k, v in env_act.items()}

            world_state = (
                last_obs["world_state"].swapaxes(0, 1).reshape((cfg["NUM_ACTORS"], -1))
                if critic_is_central
                else obs_batch
            )
            cr_in = (world_state[None, :], last_done[np.newaxis, :])
            cr_hstate, value = critic_network.apply(train_states[1].params, hstates[1], cr_in)

            rng_step_envs = jax.random.split(rng_step, cfg["NUM_ENVS"])
            obsv, env_state, reward, done, info = jax.vmap(env.step, in_axes=(0, 0, 0))(rng_step_envs, env_state, env_act)
            info = jax.tree.map(lambda x: x.reshape((cfg["NUM_ACTORS"],)), info)
            done_batch = batchify(done, env.agents, cfg["NUM_ACTORS"]).squeeze()
            # Agent has active stochastic choice unless masked (0 or 1 forced action, e.g. dead SMAX unit)
            active_batch = (
                (jnp.sum(avail_batch > 0.0, axis=-1) > 1)
                if use_avail
                else jnp.ones((cfg["NUM_ACTORS"],), dtype=bool)
            )

            transition = Transition(
                global_done=jnp.tile(done["__all__"], env.num_agents),
                done=last_done,
                action=action.squeeze(),
                value=value.squeeze(),
                reward=batchify(reward, env.agents, cfg["NUM_ACTORS"]).squeeze(),
                log_prob=log_prob.squeeze(),
                obs=obs_batch,
                world_state=world_state,
                avail_actions=avail_batch,
                active=active_batch,
                info=info,
            )
            next_rstate = (train_states, env_state, obsv, done_batch, (ac_hstate, cr_hstate), rng)
            if capture_rollout_states:
                return next_rstate, (transition, env_state_pre, last_obs_pre, ac_hstate_pre)
            return next_rstate, transition

        if capture_rollout_states:
            runner_state, (traj_batch, rollout_env_states, rollout_obs, rollout_ac_hstates) = jax.lax.scan(
                _env_step, runner_state, None, cfg["NUM_STEPS"]
            )
        else:
            runner_state, traj_batch = jax.lax.scan(_env_step, runner_state, None, cfg["NUM_STEPS"])
            rollout_env_states = None
            rollout_obs = None
            rollout_ac_hstates = None

        train_states, env_state, last_obs, last_done, hstates, rng = runner_state
        last_ws = (
            last_obs["world_state"].swapaxes(0, 1).reshape((cfg["NUM_ACTORS"], -1))
            if critic_is_central
            else batchify(last_obs, env.agents, cfg["NUM_ACTORS"])
        )
        _, last_val = critic_network.apply(
            train_states[1].params, hstates[1], (last_ws[None, :], last_done[np.newaxis, :])
        )
        last_val = last_val.squeeze()

        def _calculate_gae(tb: Transition, l_val: jax.Array) -> tuple[jax.Array, jax.Array]:
            def _get_advantages(carry, tr: Transition):
                gae, next_val = carry
                delta = tr.reward + cfg["GAMMA"] * next_val * (1.0 - tr.global_done) - tr.value
                gae = delta + cfg["GAMMA"] * cfg["GAE_LAMBDA"] * (1.0 - tr.global_done) * gae
                return (gae, tr.value), gae

            _, adv = jax.lax.scan(
                _get_advantages,
                (jnp.zeros_like(l_val), l_val),
                tb,
                reverse=True,
                unroll=min(16, cfg["NUM_STEPS"]),
            )
            return adv, adv + tb.value

        advantages, targets = _calculate_gae(traj_batch, last_val)

        def _update_epoch(update_state, _unused):
            def _update_minbatch(ts_pair, batch_info):
                actor_ts, critic_ts = ts_pair
                ac_ih, cr_ih, tb_mb, adv_mb, tgt_mb = batch_info

                def _actor_loss_fn(actor_params, init_hstate, tb_sub: Transition, gae: jax.Array):
                    ac_in_mb: tuple[Any, ...] = (
                        (tb_sub.obs, tb_sub.done, tb_sub.avail_actions)
                        if use_avail
                        else (tb_sub.obs, tb_sub.done)
                    )
                    _, pi = actor_network.apply(actor_params, init_hstate.squeeze(), ac_in_mb)
                    log_prob = pi.log_prob(tb_sub.action)

                    logratio = log_prob - tb_sub.log_prob
                    ratio = jnp.exp(logratio)
                    if cfg.get("MASK_INACTIVE_ACTOR_LOSS", False):
                        act_f = tb_sub.active.astype(jnp.float32)
                        act_sum = jnp.maximum(jnp.sum(act_f), 1.0)
                        gae_mean = jnp.sum(gae * act_f) / act_sum
                        gae_var = jnp.sum(jnp.square(gae - gae_mean) * act_f) / act_sum
                        gae_norm = (gae - gae_mean) / (jnp.sqrt(gae_var) + 1e-8)
                        loss_a1 = ratio * gae_norm
                        loss_a2 = jnp.clip(ratio, 1.0 - cfg["CLIP_EPS_EFF"], 1.0 + cfg["CLIP_EPS_EFF"]) * gae_norm
                        loss_actor = -jnp.sum(jnp.minimum(loss_a1, loss_a2) * act_f) / act_sum
                        entropy = jnp.sum(pi.entropy() * act_f) / act_sum
                        approx_kl = jnp.sum(((ratio - 1.0) - logratio) * act_f) / act_sum
                        clip_frac = jnp.sum((jnp.abs(ratio - 1.0) > cfg["CLIP_EPS_EFF"]).astype(jnp.float32) * act_f) / act_sum
                    else:
                        gae_norm = (gae - gae.mean()) / (gae.std() + 1e-8)
                        loss_a1 = ratio * gae_norm
                        loss_a2 = jnp.clip(ratio, 1.0 - cfg["CLIP_EPS_EFF"], 1.0 + cfg["CLIP_EPS_EFF"]) * gae_norm
                        loss_actor = -jnp.minimum(loss_a1, loss_a2).mean()
                        entropy = pi.entropy().mean()
                        approx_kl = ((ratio - 1.0) - logratio).mean()
                        clip_frac = jnp.mean(jnp.abs(ratio - 1.0) > cfg["CLIP_EPS_EFF"])
                    actor_loss = loss_actor - cfg["ENT_COEF"] * entropy
                    return actor_loss, (loss_actor, entropy, ratio, approx_kl, clip_frac)

                def _critic_loss_fn(critic_params, init_hstate, tb_sub: Transition, tgt: jax.Array):
                    _, value = critic_network.apply(
                        critic_params, init_hstate.squeeze(), (tb_sub.world_state, tb_sub.done)
                    )
                    val_clipped = tb_sub.value + (value - tb_sub.value).clip(-cfg["CLIP_EPS_EFF"], cfg["CLIP_EPS_EFF"])
                    v_loss_unclipped = jnp.square(value - tgt)
                    v_loss_clipped = jnp.square(val_clipped - tgt)
                    v_loss = 0.5 * jnp.maximum(v_loss_unclipped, v_loss_clipped).mean()
                    return cfg["VF_COEF"] * v_loss, v_loss

                (a_loss_val, a_aux), a_grads = jax.value_and_grad(_actor_loss_fn, has_aux=True)(
                    actor_ts.params, ac_ih, tb_mb, adv_mb
                )
                (c_loss_val, c_aux), c_grads = jax.value_and_grad(_critic_loss_fn, has_aux=True)(
                    critic_ts.params, cr_ih, tb_mb, tgt_mb
                )
                actor_ts = actor_ts.apply_gradients(grads=a_grads)
                critic_ts = critic_ts.apply_gradients(grads=c_grads)
                loss_info = {
                    "total_loss": a_loss_val + c_loss_val,
                    "actor_loss": a_aux[0],
                    "value_loss": c_aux,
                    "entropy": a_aux[1],
                    "ratio": a_aux[2],
                    "approx_kl": a_aux[3],
                    "clip_frac": a_aux[4],
                }
                return (actor_ts, critic_ts), loss_info

            tstates, ihs, tb, adv, tgt, u_rng = update_state
            u_rng, rng_perm = jax.random.split(u_rng)
            init_hs_exp = jax.tree.map(lambda x: jnp.reshape(x, (1, cfg["NUM_ACTORS"], -1)), ihs)
            batch = (init_hs_exp[0], init_hs_exp[1], tb, adv.squeeze(), tgt.squeeze())
            perm = jax.random.permutation(rng_perm, cfg["NUM_ACTORS"])
            shuffled = jax.tree.map(lambda x: jnp.take(x, perm, axis=1), batch)
            minibatches = jax.tree.map(
                lambda x: jnp.swapaxes(
                    jnp.reshape(x, [x.shape[0], cfg["NUM_MINIBATCHES"], -1] + list(x.shape[2:])),
                    1,
                    0,
                ),
                shuffled,
            )
            tstates, l_info = jax.lax.scan(_update_minbatch, tstates, minibatches)
            next_u_state = (tstates, jax.tree.map(lambda x: x.squeeze(), init_hs_exp), tb, adv, tgt, u_rng)
            # Passively emit epoch actor params, opt_state, and step without changing update_state
            return next_u_state, (l_info, tstates[0].params, tstates[0].opt_state, tstates[0].step)

        update_state0 = (train_states, initial_hstates, traj_batch, advantages, targets, rng)
        update_state, (epoch_loss_info, epoch_actor_params, epoch_actor_opt_states, epoch_actor_steps) = jax.lax.scan(
            _update_epoch, update_state0, None, cfg["UPDATE_EPOCHS"]
        )
        mean_losses = jax.tree.map(lambda x: x.mean(), epoch_loss_info)

        opt_mode = str(cfg.get("OPTIMIZER_MODE", "standard"))
        if opt_mode == "standard":
            sel_actor_ts = update_state[0][0]
            mean_losses["selected_epoch"] = jnp.asarray(cfg["UPDATE_EPOCHS"], dtype=jnp.float32)
            mean_losses["selected_train_gain"] = jnp.asarray(0.0, dtype=jnp.float32)
            mean_losses["selected_est_optimism"] = jnp.asarray(0.0, dtype=jnp.float32)
            mean_losses["selected_score"] = jnp.asarray(0.0, dtype=jnp.float32)
            mean_losses["selected_kl"] = jnp.asarray(0.0, dtype=jnp.float32)
            mean_losses["grad_noise_trace"] = jnp.asarray(0.0, dtype=jnp.float32)
            post_rng = update_state[-1]
        else:
            all_actor_params = jax.tree.map(
                lambda o, e: jnp.concatenate([o[None], e], axis=0), old_actor_params, epoch_actor_params
            )
            all_actor_opt_states = jax.tree.map(
                lambda o, e: jnp.concatenate([o[None], e], axis=0), old_actor_opt_state, epoch_actor_opt_states
            )
            all_actor_steps = jnp.concatenate([old_actor_step[None], epoch_actor_steps], axis=0)

            def _masked_stats(a_arr: jax.Array, active_arr: jax.Array):
                if cfg.get("MASK_INACTIVE_ACTOR_LOSS", False):
                    af = active_arr.astype(jnp.float32)
                    asum = jnp.maximum(jnp.sum(af), 1.0)
                    am = jnp.sum(a_arr * af) / asum
                    av = jnp.sum(jnp.square(a_arr - am) * af) / asum
                    return am, jnp.sqrt(av) + 1e-8
                return jnp.mean(a_arr), jnp.std(a_arr) + 1e-8

            tr_adv_mean, tr_adv_std = _masked_stats(advantages, traj_batch.active)
            tr_adv_norm = (advantages - tr_adv_mean) / tr_adv_std
            tr_ac_in_old: tuple[Any, ...] = (
                (traj_batch.obs, traj_batch.done, traj_batch.avail_actions)
                if use_avail
                else (traj_batch.obs, traj_batch.done)
            )
            _, tr_old_pi = actor_network.apply(old_actor_params, initial_hstates[0], tr_ac_in_old)
            tr_old_logits = jax.lax.stop_gradient(tr_old_pi.logits)

            def _eval_cand_on_batch(c_params, tb_b: Transition, ih_b: jax.Array, adv_n: jax.Array, old_l: jax.Array):
                ac_in_b: tuple[Any, ...] = (
                    (tb_b.obs, tb_b.done, tb_b.avail_actions) if use_avail else (tb_b.obs, tb_b.done)
                )
                _, c_pi = actor_network.apply(c_params, ih_b, ac_in_b)
                logp = c_pi.log_prob(tb_b.action)
                ratio = jnp.exp(jnp.clip(logp - tb_b.log_prob, -20.0, 20.0))
                p_log = jax.nn.log_softmax(old_l, axis=-1)
                q_log = jax.nn.log_softmax(c_pi.logits, axis=-1)
                kl_step = jnp.sum(jnp.exp(p_log) * (p_log - q_log), axis=-1)
                if cfg.get("MASK_INACTIVE_ACTOR_LOSS", False):
                    af = tb_b.active.astype(jnp.float32)
                    asum = jnp.maximum(jnp.sum(af), 1.0)
                    gain = jnp.sum(((ratio - 1.0) * adv_n) * af) / asum
                    kl = jnp.sum(kl_step * af) / asum
                else:
                    gain = jnp.mean((ratio - 1.0) * adv_n)
                    kl = jnp.mean(kl_step)
                return gain, kl

            train_gains, train_kls = jax.vmap(
                lambda p: _eval_cand_on_batch(p, traj_batch, initial_hstates[0], tr_adv_norm, tr_old_logits)
            )(all_actor_params)
            train_gains = train_gains.at[0].set(0.0)
            train_kls = train_kls.at[0].set(0.0)

            post_rng = update_state[-1]
            grad_trace = jnp.asarray(0.0, dtype=jnp.float32)
            if opt_mode == "kl_early_stop":
                est_opt = jnp.zeros_like(train_gains)
                scores = train_gains
            elif opt_mode in {"heldout_g1", "validation_placebo"}:
                val_envs = int(cfg["VAL_ENVS"])
                val_actors = env.num_agents * val_envs
                post_rng, rng_val_reset, rng_val_roll = jax.random.split(post_rng, 3)
                v_obs0, v_es0 = jax.vmap(env.reset, in_axes=(0,))(jax.random.split(rng_val_reset, val_envs))
                v_ac_h0 = ScannedRNN.initialize_carry(val_actors, cfg["GRU_HIDDEN_DIM"])
                v_cr_h0 = ScannedRNN.initialize_carry(val_actors, cfg["GRU_HIDDEN_DIM"])
                v_done0 = jnp.zeros((val_actors,), dtype=bool)

                def _val_step(vr_state, _unused):
                    ves, vlo, vld, (vah, vch), vrng = vr_state
                    vrng, vka, vks = jax.random.split(vrng, 3)
                    v_ob_b = batchify(vlo, env.agents, val_actors)
                    if use_avail and hasattr(env, "get_avail_actions"):
                        vav = jax.lax.stop_gradient(
                            batchify(jax.vmap(env.get_avail_actions)(ves.env_state), env.agents, val_actors)
                        )
                        vac_in: tuple[Any, ...] = (v_ob_b[None], vld[None], vav[None])
                    else:
                        vav = jnp.ones((val_actors, action_dim), dtype=jnp.float32)
                        vac_in = (v_ob_b[None], vld[None])
                    vah_n, vpi = actor_network.apply(old_actor_params, vah, vac_in)
                    vact = vpi.sample(seed=vka)
                    vlp = vpi.log_prob(vact)
                    venv_act = {k: v.squeeze() for k, v in unbatchify(vact, env.agents, val_envs, env.num_agents).items()}
                    v_ws = (
                        vlo["world_state"].swapaxes(0, 1).reshape((val_actors, -1))
                        if critic_is_central
                        else v_ob_b
                    )
                    vch_n, vval = critic_network.apply(old_critic_params, vch, (v_ws[None], vld[None]))
                    vn_obs, vn_es, vrew, vdone, vinfo = jax.vmap(env.step, in_axes=(0, 0, 0))(
                        jax.random.split(vks, val_envs), ves, venv_act
                    )
                    vdone_b = batchify(vdone, env.agents, val_actors).squeeze()
                    vact_b = (
                        (jnp.sum(vav > 0.0, axis=-1) > 1)
                        if use_avail
                        else jnp.ones((val_actors,), dtype=bool)
                    )
                    vtr = Transition(
                        global_done=jnp.tile(vdone["__all__"], env.num_agents),
                        done=vld,
                        action=vact.squeeze(),
                        value=vval.squeeze(),
                        reward=batchify(vrew, env.agents, val_actors).squeeze(),
                        log_prob=vlp.squeeze(),
                        obs=v_ob_b,
                        world_state=v_ws,
                        avail_actions=vav,
                        active=vact_b,
                        info=jax.tree.map(lambda x: x.reshape((val_actors,)), vinfo),
                    )
                    return (vn_es, vn_obs, vdone_b, (vah_n, vch_n), vrng), vtr

                v_fin, v_tb = jax.lax.scan(
                    _val_step, (v_es0, v_obs0, v_done0, (v_ac_h0, v_cr_h0), rng_val_roll), None, cfg["NUM_STEPS"]
                )
                v_lws = (
                    v_fin[1]["world_state"].swapaxes(0, 1).reshape((val_actors, -1))
                    if critic_is_central
                    else batchify(v_fin[1], env.agents, val_actors)
                )
                _, v_lval = critic_network.apply(old_critic_params, v_fin[3][1], (v_lws[None], v_fin[2][None]))
                v_adv, _ = _calculate_gae(v_tb, v_lval.squeeze())
                v_adv_norm = (v_adv - tr_adv_mean) / tr_adv_std
                ho_gains, _ = jax.vmap(
                    lambda p: _eval_cand_on_batch(p, v_tb, v_ac_h0, v_adv_norm, v_tb.obs[..., :action_dim] * 0.0)
                )(all_actor_params)
                ho_gains = ho_gains.at[0].set(0.0)
                est_opt = jnp.zeros_like(ho_gains)
                scores = ho_gains
            else:
                oc_est = str(cfg.get("OC_ESTIMATOR", "sgd_trace_heuristic"))
                ep_grid = jnp.arange(cfg["UPDATE_EPOCHS"] + 1, dtype=jnp.float32)
                if oc_est == "constant_per_epoch":
                    const_pen = float(cfg.get("OC_CONST_PENALTY", 0.004))
                    est_opt = float(cfg.get("OC_COEF", 1.0)) * ep_grid * jnp.asarray(const_pen, dtype=jnp.float32)
                    est_opt = est_opt.at[0].set(0.0)
                    grad_trace = jnp.asarray(0.0, dtype=jnp.float32)
                    scores = train_gains - est_opt
                else:
                    # oc_mappo: matrix-free cluster gradient trace on GPU via vmap(grad) (heuristic multi-epoch)
                    n_ev = int(cfg["NUM_ENVS"])
                    n_ag = int(env.num_agents)
                    t_steps = int(cfg["NUM_STEPS"])
                    obs_e = jnp.swapaxes(traj_batch.obs.reshape((t_steps, n_ag, n_ev, -1)), 0, 2).swapaxes(1, 2)
                    done_e = jnp.swapaxes(traj_batch.done.reshape((t_steps, n_ag, n_ev)), 0, 2).swapaxes(1, 2)
                    act_e = jnp.swapaxes(traj_batch.action.reshape((t_steps, n_ag, n_ev)), 0, 2).swapaxes(1, 2)
                    logp_e = jnp.swapaxes(traj_batch.log_prob.reshape((t_steps, n_ag, n_ev)), 0, 2).swapaxes(1, 2)
                    av_e = jnp.swapaxes(traj_batch.avail_actions.reshape((t_steps, n_ag, n_ev, -1)), 0, 2).swapaxes(1, 2)
                    af_e = jnp.swapaxes(traj_batch.active.astype(jnp.float32).reshape((t_steps, n_ag, n_ev)), 0, 2).swapaxes(1, 2)
                    adv_e = jnp.swapaxes(tr_adv_norm.reshape((t_steps, n_ag, n_ev)), 0, 2).swapaxes(1, 2)
                    ih_e = jnp.swapaxes(initial_hstates[0].reshape((n_ag, n_ev, -1)), 0, 1)

                    def _env_grad_tree(o_tna, d_tna, a_tna, lp_tna, av_tna, af_tna, adv_tna, h0_na):
                        def _surr(params):
                            ac_in = (o_tna, d_tna, av_tna) if use_avail else (o_tna, d_tna)
                            _, pi = actor_network.apply(params, h0_na, ac_in)
                            ratio = jnp.exp(pi.log_prob(a_tna) - lp_tna)
                            if cfg.get("MASK_INACTIVE_ACTOR_LOSS", False):
                                return jnp.sum(((ratio - 1.0) * adv_tna) * af_tna) / jnp.maximum(jnp.sum(af_tna), 1.0)
                            return jnp.mean((ratio - 1.0) * adv_tna)

                        return jax.grad(_surr)(old_actor_params)

                    cluster_grad_trees = jax.vmap(_env_grad_tree)(obs_e, done_e, act_e, logp_e, av_e, af_e, adv_e, ih_e)

                    p_diag_tree = None
                    if oc_est == "adam_precond_heuristic":
                        adam_node = None

                        def _find_adam(node):
                            nonlocal adam_node
                            if adam_node is not None:
                                return
                            if hasattr(node, "nu") and hasattr(node, "count"):
                                adam_node = node
                                return
                            if isinstance(node, (tuple, list)):
                                for it in node:
                                    _find_adam(it)

                        _find_adam(old_actor_opt_state)
                        if adam_node is not None:
                            c_safe = jnp.maximum(adam_node.count.astype(jnp.float32), 1.0)
                            has_m = (adam_node.count > 0).astype(jnp.float32)

                            def _leaf_p(nu_l):
                                v_hat = jnp.maximum(nu_l / (1.0 - jnp.power(0.999, c_safe)), 0.0)
                                p_adam = 1.0 / (jnp.sqrt(v_hat) + 1e-5)
                                return has_m * p_adam + (1.0 - has_m) * jnp.ones_like(nu_l)

                            p_diag_tree = jax.tree.map(_leaf_p, adam_node.nu)

                    def _leaf_var_sum(g_ed, p_l=None):
                        centered = g_ed - jnp.mean(g_ed, axis=0, keepdims=True)
                        sq = centered * centered
                        if p_l is not None:
                            sq = sq * p_l[None]
                        return jnp.sum(sq) / float(max(n_ev - 1, 1))

                    if p_diag_tree is not None:
                        leaf_traces = jax.tree.leaves(jax.tree.map(_leaf_var_sum, cluster_grad_trees, p_diag_tree))
                    else:
                        leaf_traces = jax.tree.leaves(jax.tree.map(lambda g: _leaf_var_sum(g), cluster_grad_trees))
                    grad_trace = jnp.sum(jnp.stack(leaf_traces))
                    eta_curr = linear_schedule(old_actor_step) if cfg.get("ANNEAL_LR", True) else jnp.asarray(cfg["LR"], dtype=jnp.float32)
                    est_opt = float(cfg.get("OC_COEF", 1.0)) * ep_grid * eta_curr * grad_trace / float(n_ev)
                    est_opt = est_opt.at[0].set(0.0)
                    scores = train_gains - est_opt

            admissible = (train_kls <= float(cfg.get("KL_LIMIT", 0.05))) | (
                jnp.arange(cfg["UPDATE_EPOCHS"] + 1) == 0
            )
            if opt_mode == "validation_placebo":
                # Spend the same validation rollout budget as heldout_g1, but keep the
                # final PPO epoch so the arm controls for validation cost alone.
                best_k = jnp.asarray(cfg["UPDATE_EPOCHS"], dtype=jnp.int32)
            else:
                best_k = jnp.argmax(jnp.where(admissible, scores, -1e9))
            sel_params = jax.tree.map(lambda x: x[best_k], all_actor_params)
            sel_opt = jax.tree.map(lambda x: x[best_k], all_actor_opt_states)
            sel_step = all_actor_steps[best_k]
            sel_actor_ts = update_state[0][0].replace(params=sel_params, opt_state=sel_opt, step=sel_step)

            mean_losses["selected_epoch"] = best_k.astype(jnp.float32)
            mean_losses["selected_train_gain"] = train_gains[best_k]
            mean_losses["selected_est_optimism"] = est_opt[best_k]
            mean_losses["selected_score"] = scores[best_k]
            mean_losses["selected_kl"] = train_kls[best_k]
            mean_losses["grad_noise_trace"] = grad_trace

        next_tstates = (sel_actor_ts, update_state[0][1])
        next_runner_state = (next_tstates, env_state, last_obs, last_done, hstates, post_rng)

        aux_diag = {
            "loss": mean_losses,
            "epoch_clip_frac": jnp.mean(epoch_loss_info["clip_frac"], axis=-1),
            "returned_episode_returns": traj_batch.info.get("returned_episode_returns"),
            "old_actor_params": old_actor_params,
            "old_actor_opt_state": old_actor_opt_state,
            "old_critic_params": old_critic_params,
            "ac_init_hstate": initial_hstates[0],
            "cr_init_hstate": initial_hstates[1],
            "traj_batch": traj_batch,
            "advantages": advantages,
            "targets": targets,
            "last_obs_world_state": last_obs["world_state"],
            "last_critic_input": last_ws,
            "last_done": last_done,
            "last_cr_hstate": hstates[1],
            "epoch_actor_params": epoch_actor_params,
            "epoch_actor_opt_states": epoch_actor_opt_states,
            "rollout_env_states": rollout_env_states,
            "rollout_obs": rollout_obs,
            "rollout_ac_hstates": rollout_ac_hstates,
        }
        return (next_runner_state, update_steps + 1), aux_diag

    def single_update_lean(update_runner_state, _unused):
        next_carry, aux = single_update_step(update_runner_state, None)
        return next_carry, {
            "loss": aux["loss"],
            "returned_episode_returns": aux["returned_episode_returns"],
        }

    return env, cfg, use_avail, actor_network, critic_network, init_state, single_update_step, single_update_lean


def run_upstream_scan_baseline(
    config: dict[str, Any],
    rng: jax.Array,
    raw_env: Any | None = None,
) -> dict[str, Any]:
    """Run unmodified upstream `jax.lax.scan` MAPPO baseline (used for optimization-invariance parity checks)."""
    _, cfg, _, _, _, init_state, _, single_update_lean = _build_mappo_components(config, raw_env=raw_env)

    @jax.jit
    def _run(key: jax.Array):
        rstate0 = init_state(key)
        (rstate_final, final_step), metrics = jax.lax.scan(single_update_lean, (rstate0, 0), None, cfg["NUM_UPDATES"])
        return rstate_final, final_step, metrics

    rstate_final, final_step, metrics = _run(rng)
    return {
        "config": cfg,
        "runner_state": rstate_final,
        "final_step": int(final_step),
        "metrics": metrics,
        "actor_params": rstate_final[0][0].params,
        "critic_params": rstate_final[0][1].params,
    }


def run_mappo_instrumented(
    config: dict[str, Any],
    rng_train: jax.Array,
    *,
    raw_env: Any | None = None,
    diag_updates: Sequence[int] | None = None,
    on_update_snapshot: Callable[[int, dict[str, Any], dict[str, Any]], None] | None = None,
    capture_rollout_states: bool = False,
    initial_carry: tuple[Any, int] | None = None,
    on_checkpoint_save: Callable[[int, tuple[Any, int]], None] | None = None,
) -> dict[str, Any]:
    """Execute identical MAPPO updates while streaming read-only unshuffled snapshots on selected updates."""
    env, cfg, use_avail, actor_net, critic_net, init_state, single_update_step, single_update_lean = (
        _build_mappo_components(config, raw_env=raw_env, capture_rollout_states=capture_rollout_states)
    )
    diag_set = set(range(cfg["NUM_UPDATES"])) if diag_updates is None else set(int(u) for u in diag_updates)

    import time as _time

    t_init0 = _time.perf_counter()
    step_lean_jit = jax.jit(single_update_lean)
    step_full_jit = jax.jit(single_update_step)
    if initial_carry is None:
        carry = (jax.jit(init_state)(rng_train), 0)
        start_u = 0
    else:
        carry = initial_carry
        start_u = int(initial_carry[1])

    context = {
        "env": env,
        "config": cfg,
        "use_avail_actions": use_avail,
        "actor_network": actor_net,
        "critic_network": critic_net,
    }
    history: list[dict[str, float]] = []
    compile_wall_s = float("nan")
    t_train0 = _time.perf_counter()
    for u in range(start_u, cfg["NUM_UPDATES"]):
        t_u0 = _time.perf_counter()
        if u in diag_set and on_update_snapshot is not None:
            carry, full_aux = step_full_jit(carry, None)
            loss_m = full_aux["loss"]
            on_update_snapshot(u, full_aux, context)
            ret = full_aux["returned_episode_returns"]
        else:
            carry, lean_aux = step_lean_jit(carry, None)
            loss_m = lean_aux["loss"]
            ret = lean_aux["returned_episode_returns"]
        if u == start_u:
            jax.block_until_ready(carry[0][0][0].step)
            compile_wall_s = float(_time.perf_counter() - t_init0)
        if on_checkpoint_save is not None:
            on_checkpoint_save(u, carry)
        history.append({
            "update_step": u,
            "env_steps": int((u + 1) * cfg["ENV_STEPS_PER_UPDATE"]),
            "wall_s": float(_time.perf_counter() - t_train0),
            "step_wall_s": float(_time.perf_counter() - t_u0),
            "mean_returned_episode_return": float(np.mean(np.asarray(ret[-1]))) if ret is not None else float("nan"),
            "actor_loss": float(loss_m["actor_loss"]),
            "value_loss": float(loss_m["value_loss"]),
            "entropy": float(loss_m["entropy"]),
            "approx_kl": float(loss_m["approx_kl"]),
            "clip_frac": float(loss_m["clip_frac"]),
            "selected_epoch": float(loss_m.get("selected_epoch", cfg["UPDATE_EPOCHS"])),
            "selected_train_gain": float(loss_m.get("selected_train_gain", 0.0)),
            "selected_est_optimism": float(loss_m.get("selected_est_optimism", 0.0)),
            "selected_score": float(loss_m.get("selected_score", 0.0)),
            "selected_kl": float(loss_m.get("selected_kl", 0.0)),
            "grad_noise_trace": float(loss_m.get("grad_noise_trace", 0.0)),
        })

    rstate_final, final_step = carry
    return {
        "config": cfg,
        "env": env,
        "actor_network": actor_net,
        "critic_network": critic_net,
        "use_avail_actions": use_avail,
        "runner_state": rstate_final,
        "final_step": int(final_step),
        "compile_wall_s": compile_wall_s,
        "train_wall_s": float(_time.perf_counter() - t_train0),
        "history": history,
        "actor_params": rstate_final[0][0].params,
        "critic_params": rstate_final[0][1].params,
    }
