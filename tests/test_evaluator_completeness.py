"""Regression tests for uncensored complete-episode evaluation across MPE, SMAX, and Hanabi."""
from __future__ import annotations

from typing import Any

from flax import struct
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ia_mappo.mappo.adaptive_stopping import evaluate_policy_rollouts
from ia_mappo.mappo.baseline import default_hanabi_config, default_mpe_config, prepare_mappo_env
from ia_mappo.mappo.eval import summarize_paired_returns
from ia_mappo.mappo.hanabi_eval import make_hanabi_pair_evaluator, summarize_hanabi_rollout, summarize_hanabi_selfplay_rollout


@struct.dataclass
class _MockState:
    step: jax.Array
    env_id: jax.Array


class _VariableLengthMockEnv:
    """Mock 2-agent MultiAgentEnv emitting fast/slow wins/losses and auto-resetting."""

    agents = ["a0", "a1"]
    num_agents = 2

    def __init__(self, max_steps: int = 20) -> None:
        self.max_steps = max_steps
        self._env = self

    def reset(self, key: jax.Array):
        env_id = jax.random.randint(key, (), 0, 4)
        obs = {"a0": jnp.zeros((2,), dtype=jnp.float32), "a1": jnp.zeros((2,), dtype=jnp.float32)}
        return obs, _MockState(step=jnp.array(0, dtype=jnp.int32), env_id=env_id)

    def step(self, key: jax.Array, state: _MockState, actions: dict[str, jax.Array]):
        del key, actions
        next_step = state.step + 1
        # Env 0: fast win (len=2, ret=+2, win=1); Env 1: slow win (len=8, ret=+4, win=1)
        # Env 2: fast loss (len=3, ret=-1, win=0); Env 3: slow loss (len=10, ret=-5, win=0)
        targets = jnp.array([2, 8, 3, 10], dtype=jnp.int32)
        rets = jnp.array([2.0, 4.0, -1.0, -5.0], dtype=jnp.float32)
        wins = jnp.array([1.0, 1.0, 0.0, 0.0], dtype=jnp.float32)
        t_goal = targets[state.env_id]
        done_ep = next_step >= t_goal
        # Emit reward only on terminal step of each episode; after auto-reset assign huge distinct return
        # to verify post-reset auto-episodes NEVER overwrite the first completed episode.
        ep_ret = rets[state.env_id]
        step_r = jnp.where(done_ep, ep_ret, jnp.array(0.0, dtype=jnp.float32))
        ep_win = wins[state.env_id]

        # Rotate env_id on auto-reset so any accidental second episode would poison results with -999
        next_env_id = jnp.where(done_ep, jnp.array(3, dtype=jnp.int32), state.env_id)
        next_state = _MockState(
            step=jnp.where(done_ep, jnp.array(0, dtype=jnp.int32), next_step),
            env_id=next_env_id,
        )
        obs = {
            "a0": jnp.array([next_step.astype(jnp.float32), done_ep.astype(jnp.float32)]),
            "a1": jnp.array([next_step.astype(jnp.float32), done_ep.astype(jnp.float32)]),
        }
        rew = {"a0": step_r, "a1": step_r}
        done = {"a0": done_ep, "a1": done_ep, "__all__": done_ep}
        info = {
            "returned_episode_returns": jnp.where(done_ep, ep_ret, jnp.array(-999.0, dtype=jnp.float32)),
            "returned_won_episode": jnp.where(done_ep, ep_win, jnp.array(0.0, dtype=jnp.float32)),
            "truncated": done_ep & (next_step >= self.max_steps),
        }
        return obs, next_state, rew, done, info


class _RecordingRNNActor:
    """Minimal actor stub verifying RNN carry propagation and reset signals."""

    def __init__(self) -> None:
        self.saw_true_done_input = False

    def apply(self, params: Any, hstate: jax.Array, ac_in: tuple[Any, ...]):
        del params
        obs_t, done_t = ac_in[0], ac_in[1]
        # Verify hidden state resets strictly when done_t is True
        h_eff = jnp.where(done_t.squeeze(0)[:, None], jnp.zeros_like(hstate), hstate)
        h_next = h_eff + 1.0
        n_actors = obs_t.shape[1]
        logits = jnp.zeros((1, n_actors, 2), dtype=jnp.float32)

        class _Cat:
            def __init__(self, lgt: jax.Array) -> None:
                self.logits = lgt

            def sample(self, seed: jax.Array) -> jax.Array:
                del seed
                return jnp.zeros(self.logits.shape[:-1], dtype=jnp.int32)

        return h_next, _Cat(logits)


def test_evaluate_policy_rollouts_extends_for_slow_episodes_and_autoreset(monkeypatch: pytest.MonkeyPatch) -> None:
    env = _VariableLengthMockEnv(max_steps=12)
    # Assign deterministic distinct env_ids [0, 1, 2, 3] (fast win, slow win, fast loss, slow loss)
    counter = {"n": 0}
    orig_reset = env.reset

    def det_reset(key: jax.Array):
        del key
        eid = jax.lax.cond(
            True,
            lambda: jnp.array(0, dtype=jnp.int32),
            lambda: jnp.array(0, dtype=jnp.int32),
        )
        del eid
        return orig_reset(jax.random.PRNGKey(counter["n"]))

    # Override vmap-friendly reset via a deterministic key->id env subclass
    class _DetEnv(_VariableLengthMockEnv):
        def reset(self, key: jax.Array):
            # Pull 0..3 from key bits uniquely via mod
            eid = jnp.mod(jnp.abs(key[0].astype(jnp.int32)) + jnp.abs(key[1].astype(jnp.int32)), 4)
            obs = {"a0": jnp.zeros((2,), dtype=jnp.float32), "a1": jnp.zeros((2,), dtype=jnp.float32)}
            return obs, _MockState(step=jnp.array(0, dtype=jnp.int32), env_id=eid)

    det_env = _DetEnv(max_steps=12)
    actor = _RecordingRNNActor()

    # Chunk size = 4 (fewer than slow win len=8 and slow loss len=10), max_steps=12 should extend automatically!
    res = evaluate_policy_rollouts(
        det_env,
        actor,  # type: ignore[arg-type]
        actor_params={},
        num_envs=8,
        num_steps=4,
        max_steps=16,
        use_avail_actions=False,
        gru_hidden_dim=4,
        seed=7,
        require_complete_episodes=True,
    )
    assert res["eval_n_envs"] == 8
    assert res["eval_n_completed"] == 8
    assert res["eval_n_truncated"] == 0
    assert res["eval_complete_frac"] == 1.0
    assert res["eval_extensions_used"] >= 1
    assert np.isfinite(res["eval_return_mean"])
    assert np.isfinite(res["eval_win_rate"])
    assert res["eval_ep_len_min"] <= res["eval_ep_len_median"] <= res["eval_ep_len_p95"] <= res["eval_ep_len_max"]
    assert res["eval_ep_len_max"] <= 10.0

    # If horizon is capped before slowest episodes (max_steps=5), require_complete_episodes=True must fail
    with pytest.raises(ValueError, match="Incomplete evaluation episodes"):
        evaluate_policy_rollouts(
            det_env,
            actor,  # type: ignore[arg-type]
            {},
            num_envs=8,
            num_steps=4,
            max_steps=5,
            use_avail_actions=False,
            gru_hidden_dim=4,
            seed=7,
            require_complete_episodes=True,
        )

    # Even with require_complete_episodes=False, partial censoring MUST NOT leak into eval_return_mean
    partial = evaluate_policy_rollouts(
        det_env,
        actor,  # type: ignore[arg-type]
        {},
        num_envs=8,
        num_steps=4,
        max_steps=5,
        use_avail_actions=False,
        gru_hidden_dim=4,
        seed=7,
        require_complete_episodes=False,
    )
    assert partial["eval_truncated"] is True
    assert partial["eval_n_truncated"] > 0
    assert np.isnan(partial["eval_return_mean"])
    assert np.isnan(partial["eval_win_rate"])

    # When ZERO episodes finish (max_steps=1 < min ep len=2), BOTH eval_return_mean and subset MUST be NaN
    zero = evaluate_policy_rollouts(
        det_env,
        actor,  # type: ignore[arg-type]
        {},
        num_envs=8,
        num_steps=1,
        max_steps=1,
        use_avail_actions=False,
        gru_hidden_dim=4,
        seed=7,
        require_complete_episodes=False,
    )
    assert zero["eval_n_completed"] == 0
    assert np.isnan(zero["eval_return_mean"])
    assert np.isnan(zero["eval_completed_subset_return_mean"])
    assert np.isnan(zero["eval_ep_len_mean"])


def test_recurrent_hidden_state_reset_inside_evaluator() -> None:
    """Verify RNN carry actually resets to zero on post-terminal step across auto-reset."""

    class _SingleEnv(_VariableLengthMockEnv):
        def reset(self, key: jax.Array):
            del key
            obs = {"a0": jnp.zeros((2,), dtype=jnp.float32), "a1": jnp.zeros((2,), dtype=jnp.float32)}
            return obs, _MockState(step=jnp.array(0, dtype=jnp.int32), env_id=jnp.array(0, dtype=jnp.int32))  # len=2

    observed: list[tuple[bool, float]] = []

    def _rec(done_arr: jax.Array, h_arr: jax.Array) -> None:
        observed.append((bool(done_arr[0]), float(h_arr[0, 0])))

    class _CarryProbeActor:
        def apply(self, params: Any, hstate: jax.Array, ac_in: tuple[Any, ...]):
            del params
            done_t = ac_in[1].squeeze(0)
            h_reset = jnp.where(done_t[:, None], jnp.zeros_like(hstate), hstate)
            jax.debug.callback(_rec, done_t, h_reset)
            logits = jnp.zeros((1, hstate.shape[0], 2), dtype=jnp.float32)

            class _Cat:
                def sample(self, seed: jax.Array) -> jax.Array:
                    del seed
                    return jnp.zeros((1, hstate.shape[0]), dtype=jnp.int32)

            return h_reset + 1.0, _Cat()

    res = evaluate_policy_rollouts(
        _SingleEnv(max_steps=10),
        _CarryProbeActor(),  # type: ignore[arg-type]
        {},
        num_envs=1,
        num_steps=4,
        max_steps=4,
        use_avail_actions=False,
        gru_hidden_dim=2,
        seed=0,
        require_complete_episodes=True,
    )
    assert res["eval_return_mean"] == pytest.approx(2.0)
    assert res["eval_ep_len_max"] == pytest.approx(2.0)
    # Chunk runs all 4 steps: done_t resets on step t=2 right after ep1 terminates at step t=1 (len=2)
    assert observed == [(False, 0.0), (False, 1.0), (True, 0.0), (False, 1.0)]


def test_paired_and_hanabi_summaries_never_drop_or_substitute_incomplete() -> None:
    # Fast win vs slow win vs incomplete env
    r0 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [5.0, 5.0, 5.0]])
    d0 = np.array([[False, False, False], [True, False, False], [False, True, False], [False, False, False]])
    r1 = r0 * 2.0
    d1 = d0.copy()

    # Partial completion (env 2 never finishes): ep_return fields MUST be NaN (never silently censored!)
    p = summarize_paired_returns(r0, d0, r1, d1, gamma=0.99, require_complete_episodes=False)
    assert p["n_completed_episodes"] == 2
    assert p["old_n_truncated"] == 1
    assert np.isnan(p["diff_ep_return"])
    assert np.isnan(p["diff_disc_ep_return"])
    assert np.isnan(p["diff_complete_ep_return"])
    assert p["old_ep_len_min"] == pytest.approx(2.0)
    assert p["old_ep_len_max"] == pytest.approx(3.0)

    # Zero completed episodes: ep_return fields MUST still be NaN (never substitute unfinished sums!)
    z = summarize_paired_returns(r0[:1], d0[:1], r1[:1], d1[:1], gamma=0.99, require_complete_episodes=False)
    assert z["n_completed_episodes"] == 0
    assert np.isnan(z["old_ep_return"])
    assert np.isnan(z["old_disc_ep_return"])

    # Hanabi summaries: partial and zero completions must NOT return finite mean_score
    zeros = np.zeros((4, 2), dtype=bool)
    ones = np.ones((4, 2), dtype=bool)
    acts = np.full((4, 2), 20, dtype=np.int32)
    h_part = summarize_hanabi_rollout((r0[:, :2], d0[:, :2], zeros, acts, acts, ones, zeros), require_complete_episodes=True)
    assert h_part["complete_ep_frac"] == 1.0
    assert h_part["mean_score"] == pytest.approx(1.5)
    assert h_part["ep_len_min"] == pytest.approx(2.0)
    assert h_part["ep_len_max"] == pytest.approx(3.0)

    # Now make env 1 incomplete -> require_complete_episodes=False must set mean_score = NaN
    d_inc = np.array([[False, False], [True, False], [False, False], [False, False]])
    h_inc = summarize_hanabi_rollout((r0[:, :2], d_inc, zeros, acts, acts, ones, zeros), require_complete_episodes=False)
    assert h_inc["n_truncated"] == 1
    assert np.isnan(h_inc["mean_score"])
    assert np.isnan(h_inc["disc_return"])

    sp_inc = summarize_hanabi_selfplay_rollout((r0[:, :2], d_inc, zeros, zeros, zeros, zeros, zeros), require_complete_episodes=False)
    assert sp_inc["n_truncated"] == 1
    assert np.isnan(sp_inc["mean_score"])


def test_real_hanabi_chunk_extension_completes_episodes() -> None:
    cfg = default_hanabi_config(FC_DIM_SIZE=16, GRU_HIDDEN_DIM=16, NUM_ENVS=2, NUM_STEPS=8, TOTAL_TIMESTEPS=32, NUM_MINIBATCHES=2)
    env, cfg_eff, _, anet, _, init_fn, _, _ = __import__("ia_mappo.mappo.baseline", fromlist=["_build_mappo_components"])._build_mappo_components(cfg)
    rs = init_fn(jax.random.PRNGKey(0))
    params = rs[0][0].params
    # Use tiny chunk_size eval_steps=16; rollout_complete must auto-extend until all 4 envs finish!
    pair_fn = make_hanabi_pair_evaluator(env, anet, anet, 16, 16, n_eval_envs=4, eval_steps=16, deterministic=False)
    outs = pair_fn.rollout_complete(params, params, jax.random.PRNGKey(1), jax.random.PRNGKey(2), jax.random.PRNGKey(3), max_steps=160)
    stats = summarize_hanabi_rollout(outs, gamma=0.99, require_complete_episodes=True)
    assert stats["complete_ep_frac"] == 1.0
    assert stats["n_completed"] == 4.0
    assert stats["n_truncated"] == 0.0
    assert np.isfinite(stats["mean_score"])
