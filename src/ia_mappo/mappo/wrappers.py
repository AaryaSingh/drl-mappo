"""JaxMARL wrappers and exact cooperative matrix environment for PR #4.

Attribution:
- WorldStateWrapper mirrors `MPEWorldStateWrapper` from FLAIROx/JaxMARL
  (commit 3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f, Apache-2.0).
"""
from __future__ import annotations

from functools import partial
from typing import Any, Tuple

from flax import struct
import jax
import jax.numpy as jnp
from jaxtyping import PRNGKeyArray
from jaxmarl.environments.multi_agent_env import MultiAgentEnv
from jaxmarl.environments.spaces import Box, Discrete
from jaxmarl.wrappers.baselines import JaxMARLWrapper

from ..games import Game

UPSTREAM_JAXMARL_REPO = "https://github.com/FLAIROx/JaxMARL"
UPSTREAM_JAXMARL_COMMIT = "3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f"
UPSTREAM_JAXMARL_LICENSE = "Apache-2.0"


class WorldStateWrapper(JaxMARLWrapper):
    """Attach global `world_state` observations matching JaxMARL's MPE MAPPO baseline."""

    @partial(jax.jit, static_argnums=0)
    def reset(self, key: PRNGKeyArray) -> Tuple[dict[str, Any], Any]:
        obs, env_state = self._env.reset(key)
        if "world_state" not in obs:
            obs["world_state"] = self.world_state(obs)
        return obs, env_state

    @partial(jax.jit, static_argnums=0)
    def step(self, key: PRNGKeyArray, state: Any, action: Any) -> Tuple[dict[str, Any], Any, Any, Any, Any]:
        obs, env_state, reward, done, info = self._env.step(key, state, action)
        if "world_state" not in obs:
            obs["world_state"] = self.world_state(obs)
        return obs, env_state, reward, done, info

    @partial(jax.jit, static_argnums=0)
    def world_state(self, obs: dict[str, Any]) -> jax.Array:
        if "world_state" in obs:
            return obs["world_state"]
        all_obs = jnp.array([obs[agent] for agent in self._env.agents]).flatten()
        return jnp.expand_dims(all_obs, axis=0).repeat(self._env.num_agents, axis=0)

    def world_state_size(self) -> int:
        if "world_state" in self._env.observation_spaces:
            return int(self._env.observation_space("world_state").shape[-1])
        spaces = [self._env.observation_space(agent) for agent in self._env.agents]
        return int(sum(int(space.shape[-1]) for space in spaces))


class SMAXWorldStateWrapper(JaxMARLWrapper):
    """Exact port of upstream `SMAXWorldStateWrapper` for SMAX centralized critics."""

    def __init__(self, env: MultiAgentEnv, obs_with_agent_id: bool = True) -> None:
        super().__init__(env)
        self.obs_with_agent_id = bool(obs_with_agent_id)
        base_sz = int(getattr(self._env, "state_size"))
        n_allies = int(getattr(self._env, "num_allies", self._env.num_agents))
        self._n_allies = n_allies
        self._world_state_size = base_sz + (n_allies if self.obs_with_agent_id else 0)

    @partial(jax.jit, static_argnums=0)
    def reset(self, key: PRNGKeyArray) -> Tuple[dict[str, Any], Any]:
        obs, env_state = self._env.reset(key)
        obs["world_state"] = self.world_state(obs)
        return obs, env_state

    @partial(jax.jit, static_argnums=0)
    def step(self, key: PRNGKeyArray, state: Any, action: Any) -> Tuple[dict[str, Any], Any, Any, Any, Any]:
        obs, env_state, reward, done, info = self._env.step(key, state, action)
        obs["world_state"] = self.world_state(obs)
        return obs, env_state, reward, done, info

    @partial(jax.jit, static_argnums=0)
    def world_state(self, obs: dict[str, Any]) -> jax.Array:
        ws = obs["world_state"][None].repeat(self._n_allies, axis=0)
        if not self.obs_with_agent_id:
            return ws
        one_hot = jnp.eye(self._n_allies, dtype=ws.dtype)
        return jnp.concatenate((ws, one_hot), axis=1)

    def world_state_size(self) -> int:
        return self._world_state_size


class HanabiWorldStateWrapper(JaxMARLWrapper):
    """Centralized-critic world_state + legal-action masking wrapper for JaxMARL Hanabi.

    Supports two centralized critic representations without leaking private cards to actors:
    - `concat_obs`: concatenates all agents' observations + optional agent-ID one-hot.
    - `agent_specific`: Yu et al. (2022) MAPPO AS(s) style `obs[a] + all_hands_flat + agent_id`.
    """

    def __init__(
        self,
        env: MultiAgentEnv,
        obs_with_agent_id: bool = True,
        critic_state_mode: str = "concat_obs",
    ) -> None:
        super().__init__(env)
        self.obs_with_agent_id = bool(obs_with_agent_id)
        self.critic_state_mode = str(critic_state_mode)
        if self.critic_state_mode not in {"concat_obs", "agent_specific"}:
            raise ValueError(f"Unsupported critic_state_mode '{self.critic_state_mode}'")

        obs_dims = []
        for a in self._env.agents:
            sp_shape = self._env.observation_space(a).shape
            obs_dims.append(int(sp_shape[-1]) if isinstance(sp_shape, tuple) else int(sp_shape))
        self._single_obs_dim = obs_dims[0]
        if self.critic_state_mode == "concat_obs":
            base_dim = sum(obs_dims)
        else:
            hands_dim = int(self._env.num_agents * self._env.hand_size * self._env.num_colors * self._env.num_ranks)
            base_dim = self._single_obs_dim + hands_dim
        self._world_state_size = base_dim + (self._env.num_agents if self.obs_with_agent_id else 0)

    def get_avail_actions(self, state: Any) -> dict[str, jax.Array]:
        return self._env.get_legal_moves(state)

    @partial(jax.jit, static_argnums=0)
    def reset(self, key: PRNGKeyArray) -> Tuple[dict[str, Any], Any]:
        obs, env_state = self._env.reset(key)
        obs["world_state"] = self.world_state(obs, env_state)
        return obs, env_state

    @partial(jax.jit, static_argnums=0)
    def step(self, key: PRNGKeyArray, state: Any, action: Any) -> Tuple[dict[str, Any], Any, Any, Any, Any]:
        obs, env_state, reward, done, info = self._env.step(key, state, action)
        obs["world_state"] = self.world_state(obs, env_state)
        return obs, env_state, reward, done, info

    @partial(jax.jit, static_argnums=0)
    def world_state(self, obs: dict[str, Any], env_state: Any = None) -> jax.Array:
        if self.critic_state_mode == "concat_obs":
            all_obs = jnp.concatenate([obs[a] for a in self._env.agents], axis=-1)
            ws = jnp.expand_dims(all_obs, axis=0).repeat(self._env.num_agents, axis=0)
        else:
            agent_obs = jnp.stack([obs[a] for a in self._env.agents], axis=0)
            hands_flat = env_state.player_hands.astype(agent_obs.dtype).reshape((-1,))
            hands_rep = jnp.expand_dims(hands_flat, axis=0).repeat(self._env.num_agents, axis=0)
            ws = jnp.concatenate((agent_obs, hands_rep), axis=1)
        if not self.obs_with_agent_id:
            return ws
        one_hot = jnp.eye(self._env.num_agents, dtype=ws.dtype)
        return jnp.concatenate((ws, one_hot), axis=1)

    def world_state_size(self) -> int:
        return self._world_state_size


@struct.dataclass
class MatrixEnvState:
    """State for the JaxMARL-compatible cooperative matrix game."""

    step_count: jax.Array
    prev_actions: jax.Array


class CooperativeMatrixEnv(MultiAgentEnv):
    """JaxMARL-compatible cooperative binary-action multilinear game wrapping `ia_mappo.games.Game`."""

    def __init__(
        self,
        game: Game,
        horizon: int = 1,
        include_prev_actions: bool = False,
    ) -> None:
        if game.n < 2:
            raise ValueError("CooperativeMatrixEnv requires at least 2 agents")
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        super().__init__(num_agents=game.n)
        self.game = game
        self.horizon = int(horizon)
        self.include_prev_actions = bool(include_prev_actions)
        self.agents = [f"agent_{i}" for i in range(game.n)]
        obs_dim = game.n + (game.n if self.include_prev_actions else 0)
        self.obs_dim = obs_dim
        self.action_spaces = {a: Discrete(2) for a in self.agents}
        self.observation_spaces = {a: Box(-1.0, 1.0, (obs_dim,)) for a in self.agents}

        # Precompute fixed multilinear interaction matrix so JAX reward evaluation is pure & JIT-friendly
        max_order = max((len(ids) for ids, _ in game.terms), default=1)
        self._num_terms = len(game.terms)
        self._max_order = max(1, max_order)
        term_idx = jnp.zeros((self._num_terms, self._max_order), dtype=jnp.int32)
        term_active = jnp.zeros((self._num_terms, self._max_order), dtype=bool)
        term_w = jnp.zeros((self._num_terms,), dtype=jnp.float32)
        for t_i, (ids, w) in enumerate(game.terms):
            for k, aid in enumerate(ids):
                term_idx = term_idx.at[t_i, k].set(int(aid))
                term_active = term_active.at[t_i, k].set(True)
            term_w = term_w.at[t_i].set(float(w))
        self._term_idx = term_idx
        self._term_active = term_active
        self._term_w = term_w
        self._agent_eye = jnp.eye(game.n, dtype=jnp.float32)

    @property
    def name(self) -> str:
        return "CooperativeMatrixGame"

    def _obs_from_state(self, state: MatrixEnvState) -> dict[str, jax.Array]:
        obs: dict[str, jax.Array] = {}
        for i, a in enumerate(self.agents):
            oh = self._agent_eye[i]
            if self.include_prev_actions:
                obs[a] = jnp.concatenate([oh, state.prev_actions.astype(jnp.float32)], axis=-1)
            else:
                obs[a] = oh
        return obs

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, key: PRNGKeyArray) -> Tuple[dict[str, jax.Array], MatrixEnvState]:
        del key
        state = MatrixEnvState(
            step_count=jnp.array(0, dtype=jnp.int32),
            prev_actions=jnp.full((self.num_agents,), -1.0, dtype=jnp.float32),
        )
        return self._obs_from_state(state), state

    @partial(jax.jit, static_argnums=(0,))
    def step_env(
        self,
        key: PRNGKeyArray,
        state: MatrixEnvState,
        actions: dict[str, jax.Array],
    ) -> Tuple[dict[str, jax.Array], MatrixEnvState, dict[str, jax.Array], dict[str, jax.Array], dict[str, Any]]:
        del key
        act_vec = jnp.stack([actions[a] for a in self.agents]).astype(jnp.float32)
        spins = 2.0 * act_vec - 1.0
        gathered = jnp.where(self._term_active, spins[self._term_idx], 1.0)
        rew_scalar = jnp.sum(self._term_w * jnp.prod(gathered, axis=-1))

        next_step = state.step_count + 1
        ep_done = next_step >= self.horizon
        next_state = MatrixEnvState(
            step_count=next_step,
            prev_actions=act_vec,
        )
        rewards = {a: rew_scalar for a in self.agents}
        dones = {a: ep_done for a in self.agents}
        dones["__all__"] = ep_done
        return self._obs_from_state(next_state), next_state, rewards, dones, {}
