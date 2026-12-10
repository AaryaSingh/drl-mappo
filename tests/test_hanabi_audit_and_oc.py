"""Tests for Hanabi baseline audit, agent-specific state, IPPO, 3p/4p support, and GPU-resident OC-MAPPO."""
from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ia_mappo.mappo.baseline import (
    _build_mappo_components,
    default_hanabi_config,
    default_hanabi_ippo_config,
    default_hanabi_original_mappo_config,
    prepare_mappo_env,
    run_mappo_instrumented,
)
from ia_mappo.mappo.hanabi_eval import make_hanabi_selfplay_evaluator, summarize_hanabi_rollout
from ia_mappo.mappo.hanabi_runner import aggregate_hanabi_results, evaluate_saved_checkpoint, run_hanabi_oc_experiment


def test_hanabi_agent_specific_state_and_multiplayer_support() -> None:
    for n_ag, expected_obs, expected_hand in ((2, 658, 5), (3, 956, 5), (4, 1041, 4)):
        cfg = default_hanabi_config(
            ENV_KWARGS={"num_agents": n_ag},
            CRITIC_STATE_MODE="agent_specific",
            NUM_ENVS=4,
            NUM_STEPS=8,
            TOTAL_TIMESTEPS=64,
            NUM_MINIBATCHES=2,
        )
        env, _, use_av = prepare_mappo_env(cfg)
        assert use_av is True
        assert env.num_agents == n_ag
        expected_ws = expected_obs + n_ag * expected_hand * 25 + n_ag
        assert env.world_state_size() == expected_ws
        obs, _ = env.reset(jax.random.PRNGKey(n_ag))
        assert obs["agent_0"].shape == (expected_obs,)
        assert obs["world_state"].shape == (n_ag, expected_ws)

    # Verify 3-player rollout evaluator runs cleanly
    cfg3 = default_hanabi_config(
        ENV_KWARGS={"num_agents": 3},
        CRITIC_STATE_MODE="agent_specific",
        FC_DIM_SIZE=32,
        GRU_HIDDEN_DIM=32,
        NUM_ENVS=2,
        NUM_STEPS=8,
        TOTAL_TIMESTEPS=32,
        NUM_MINIBATCHES=3,
    )
    env3, cfg3_eff, _, anet3, _, init3, _, _ = _build_mappo_components(cfg3)
    rs3 = init3(jax.random.PRNGKey(0))
    sp3 = make_hanabi_selfplay_evaluator(env3, anet3, 32, n_eval_envs=2, eval_steps=16, deterministic=True)
    outs = sp3(rs3[0][0].params, jax.random.PRNGKey(1), jax.random.PRNGKey(2), jax.random.PRNGKey(3))
    assert outs[0].shape == (16, 2)


def test_hanabi_exact_bombed_detection_under_autoreset() -> None:
    # A synthetic summarize check confirming pre-step life_token bomb flag is preserved
    # even after MultiAgentEnv auto-resets env_state on done["__all__"].
    t_steps, n_envs = 10, 2
    rew_te = np.zeros((t_steps, n_envs), dtype=np.float32)
    done_te = np.zeros((t_steps, n_envs), dtype=bool)
    bombed_te = np.zeros((t_steps, n_envs), dtype=bool)
    act0_te = np.full((t_steps, n_envs), 20, dtype=np.int32)
    act1_te = np.full((t_steps, n_envs), 20, dtype=np.int32)
    active0_te = np.ones((t_steps, n_envs), dtype=bool)
    active1_te = np.zeros((t_steps, n_envs), dtype=bool)

    # Env 0 scores 2 then bombs on step 5 (net score 0); Env 1 reaches score 3 safely at step 8
    rew_te[1, 0] = 2.0
    rew_te[5, 0] = -2.0
    done_te[5, 0] = True
    bombed_te[5, 0] = True

    rew_te[2, 1] = 3.0
    done_te[8, 1] = True
    bombed_te[8, 1] = False

    stats = summarize_hanabi_rollout(
        (rew_te, done_te, bombed_te, act0_te, act1_te, active0_te, active1_te),
        require_complete_episodes=True,
    )
    assert np.isclose(stats["mean_score"], 1.5)
    assert np.isclose(stats["life_exhaustion_rate"], 0.5)


def test_hanabi_ippo_and_active_optimizer_modes_and_fallback() -> None:
    # 1. IPPO (decentralized critic)
    cfg_ippo = default_hanabi_ippo_config(
        FC_DIM_SIZE=32, GRU_HIDDEN_DIM=32, NUM_ENVS=4, NUM_STEPS=8, TOTAL_TIMESTEPS=64, UPDATE_EPOCHS=2, NUM_MINIBATCHES=2
    )
    res_ippo = run_mappo_instrumented(cfg_ippo, jax.random.PRNGKey(0))
    assert len(res_ippo["history"]) == 2

    # 2. Original MAPPO preset
    cfg_orig = default_hanabi_original_mappo_config(
        FC_DIM_SIZE=32, GRU_HIDDEN_DIM=32, NUM_ENVS=4, NUM_STEPS=8, TOTAL_TIMESTEPS=64, UPDATE_EPOCHS=2, NUM_MINIBATCHES=1
    )
    res_orig = run_mappo_instrumented(cfg_orig, jax.random.PRNGKey(0))
    assert len(res_orig["history"]) == 2

    # 3. Heldout G1 with strict budget accounting
    cfg_ho = default_hanabi_config(
        FC_DIM_SIZE=32,
        GRU_HIDDEN_DIM=32,
        NUM_ENVS=4,
        VAL_ENVS=4,
        NUM_STEPS=8,
        TOTAL_TIMESTEPS=128,
        UPDATE_EPOCHS=2,
        NUM_MINIBATCHES=2,
        OPTIMIZER_MODE="heldout_g1",
    )
    res_ho = run_mappo_instrumented(cfg_ho, jax.random.PRNGKey(1))
    assert res_ho["config"]["ENV_STEPS_PER_UPDATE"] == 8 * (4 + 4)
    assert res_ho["history"][-1]["env_steps"] <= 128

    # 4. OC-MAPPO epoch-0 fallback when KL_LIMIT = -1e-6 (only epoch 0 admissible)
    cfg_oc_zero = default_hanabi_config(
        FC_DIM_SIZE=32,
        GRU_HIDDEN_DIM=32,
        NUM_ENVS=4,
        NUM_STEPS=8,
        TOTAL_TIMESTEPS=64,
        UPDATE_EPOCHS=2,
        NUM_MINIBATCHES=2,
        OPTIMIZER_MODE="oc_mappo",
        OC_ESTIMATOR="adam_precond_heuristic",
        KL_LIMIT=-1e-6,
    )
    _, _, _, _, _, init_oc, _, _ = _build_mappo_components(cfg_oc_zero)
    init_p = init_oc(jax.random.PRNGKey(2))[0][0].params
    res_oc0 = run_mappo_instrumented(cfg_oc_zero, jax.random.PRNGKey(2))
    assert res_oc0["history"][0]["selected_epoch"] == 0.0
    assert res_oc0["history"][0]["selected_est_optimism"] == 0.0
    for a, b in zip(jax.tree.leaves(init_p), jax.tree.leaves(res_oc0["actor_params"])):
        assert np.allclose(np.asarray(a), np.asarray(b), atol=1e-6)


def test_hanabi_matched_budget_runner_aggregate_and_eval_ckpt(tmp_path: Path) -> None:
    spec = {
        "seed": 99,
        "runs": [
            {
                "run_id": "arm_std",
                "baseline_preset": "jaxmarl_mappo",
                "seeds": [0],
                "eval_envs": 4,
                "final_eval_envs": 4,
                "eval_steps": 128,
                "max_diag_updates": 1,
                "checkpoint_every": 2,
                "mappo": {
                    "FC_DIM_SIZE": 32,
                    "GRU_HIDDEN_DIM": 32,
                    "NUM_ENVS": 4,
                    "NUM_STEPS": 16,
                    "TOTAL_TIMESTEPS": 128,
                    "UPDATE_EPOCHS": 2,
                    "NUM_MINIBATCHES": 2,
                    "OPTIMIZER_MODE": "standard",
                },
            },
            {
                "run_id": "arm_oc",
                "baseline_preset": "jaxmarl_mappo",
                "seeds": [0],
                "eval_envs": 4,
                "final_eval_envs": 4,
                "eval_steps": 128,
                "max_diag_updates": 1,
                "checkpoint_every": 2,
                "mappo": {
                    "FC_DIM_SIZE": 32,
                    "GRU_HIDDEN_DIM": 32,
                    "NUM_ENVS": 4,
                    "NUM_STEPS": 16,
                    "TOTAL_TIMESTEPS": 128,
                    "UPDATE_EPOCHS": 2,
                    "NUM_MINIBATCHES": 2,
                    "OPTIMIZER_MODE": "oc_mappo",
                    "OC_ESTIMATOR": "sgd_trace_heuristic",
                },
            },
        ],
    }
    res = run_hanabi_oc_experiment(spec, tmp_path)
    assert len(res["runs"]) == 2
    assert (tmp_path / "hanabi_learning_curves.csv").exists()
    assert (tmp_path / "hanabi_aggregated.json").exists()
    agg = aggregate_hanabi_results(tmp_path)
    assert len(agg["aggregated"]) == 2

    cfg_path = tmp_path / "spec.json"
    import json
    cfg_path.write_text(json.dumps(spec))
    ckpt_stats = evaluate_saved_checkpoint(
        tmp_path / "ckpt_arm_oc_s0.bin", cfg_path, "arm_oc", seed=0, eval_envs=4, eval_steps=128
    )
    assert np.isfinite(ckpt_stats["mean_score"])
