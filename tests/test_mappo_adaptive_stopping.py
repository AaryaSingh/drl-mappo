from __future__ import annotations

from pathlib import Path

import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("jaxmarl")
import numpy as np

from ia_mappo.mappo.adaptive_stopping import _split_actors_by_env, evaluate_policy_rollouts, run_mappo_adaptive
from ia_mappo.mappo.baseline import default_mpe_config, run_mappo_instrumented
from ia_mappo.mappo.stage2_benchmark import PRESETS, run_stage2_seed, summarize_stage2


def test_split_actors_by_env_preserves_agent_grouping() -> None:
    # 3 agents, 4 envs -> layout (agent0_e0..e3, agent1_e0..e3, agent2_e0..e3)
    num_agents, num_envs = 3, 4
    arr = jax.numpy.arange(num_agents * num_envs).reshape((num_agents, num_envs)).reshape((num_agents * num_envs,))
    env_idx = jax.numpy.array([1, 3])
    selected = _split_actors_by_env(arr, env_idx, num_agents, num_envs, actor_axis=0)
    expected = np.array([1, 3, 5, 7, 9, 11])
    assert np.array_equal(np.asarray(selected), expected)


def test_adaptive_modes_run_and_respect_epoch_bounds() -> None:
    base = default_mpe_config(
        ENV_NAME="MPE_simple_spread_v3",
        NUM_ENVS=8,
        NUM_STEPS=32,
        TOTAL_TIMESTEPS=512,
        FC_DIM_SIZE=32,
        GRU_HIDDEN_DIM=32,
        UPDATE_EPOCHS=4,
        NUM_MINIBATCHES=2,
        LR=0.003,
    )
    for mode, extra in (
        ("fixed", {"CRITIC_EPOCHS": 2}),
        ("kl_stop", {"TARGET_KL": 0.03, "CRITIC_EPOCHS": 2}),
        ("split_peak_g1", {"VAL_FRAC": 0.25}),
        ("kl_split_peak_g1", {"TARGET_KL": 0.03, "VAL_FRAC": 0.25, "CRITIC_EPOCHS": 2}),
        ("kl_split_peak_g1_noskip", {"TARGET_KL": 0.03, "VAL_FRAC": 0.25, "CRITIC_EPOCHS": 2}),
        ("kl_split_refit_g1_noskip", {"TARGET_KL": 0.03, "VAL_FRAC": 0.25, "CRITIC_EPOCHS": 2}),
    ):
        cfg = dict(base, STOP_MODE=mode, **extra)
        out = run_mappo_adaptive(cfg, jax.random.PRNGKey(0))
        m = out["metrics"]
        assert np.all(np.isfinite(m["mean_return"]))
        assert np.all(np.isfinite(m["approx_kl"]))
        assert np.all(m["chosen_epoch"] >= 0)
        assert np.all(m["chosen_epoch"] <= 4)
        if mode == "fixed":
            assert np.all(m["chosen_epoch"] == 4)
        if mode in ("kl_stop", "kl_split_peak_g1", "kl_split_peak_g1_noskip", "kl_split_refit_g1_noskip"):
            assert np.all(m["approx_kl"] <= 0.03 + 1e-6)
        ev = evaluate_policy_rollouts(
            out["env"],
            out["actor_network"],
            out["actor_params"],
            num_envs=4,
            num_steps=32,
            use_avail_actions=out["use_avail_actions"],
            gru_hidden_dim=32,
            seed=99,
        )
        assert np.isfinite(ev["eval_return_mean"])


def test_stage2_smoke_and_aggregate(tmp_path: Path) -> None:
    for s in (0, 1):
        res = run_stage2_seed(tmp_path / f"seed_{s}", seed=s, preset="smoke_zst", code_version="test")
        assert len(res["records"]) == 5
    agg = summarize_stage2(tmp_path, tmp_path / "analysis", n_boot=50, seed=0)
    assert agg["n_seeds"] == 2
    report = (tmp_path / "analysis" / "stage2_report.md").read_text()
    assert "hybrid_v125" in report
    assert "hybrid_refit" in report
    assert "smoke_mpe_zst" in report


def test_causal_control_stop_modes_and_constant_penalty_oc() -> None:
    base = default_mpe_config(
        ENV_NAME="MPE_simple_spread_v3",
        NUM_ENVS=8,
        NUM_STEPS=32,
        TOTAL_TIMESTEPS=512,
        FC_DIM_SIZE=32,
        GRU_HIDDEN_DIM=32,
        UPDATE_EPOCHS=4,
        NUM_MINIBATCHES=2,
        LR=0.003,
    )
    for mode, extra in (
        ("random_depth", {"SPLIT_CANDIDATES": True, "VAL_FRAC": 0.25, "RAND_DEPTH_PROBS": [0.0, 0.25, 0.25, 0.25, 0.25]}),
        ("kl_random_depth", {"SPLIT_CANDIDATES": True, "VAL_FRAC": 0.25, "TARGET_KL": 0.03}),
        ("split_peak_g1_noskip", {"VAL_FRAC": 0.25}),
    ):
        out = run_mappo_adaptive(dict(base, STOP_MODE=mode, **extra), jax.random.PRNGKey(1))
        ep = out["metrics"]["chosen_epoch"]
        assert np.all((ep >= 0) & (ep <= 4))
        if mode == "split_peak_g1_noskip":
            assert np.all(ep >= 1)
        if mode == "kl_random_depth":
            assert np.all(out["metrics"]["approx_kl"] <= 0.03 + 1e-6)

    # Constant-per-epoch penalty in oc_mappo
    cfg_const = dict(
        base,
        OPTIMIZER_MODE="oc_mappo",
        OC_ESTIMATOR="constant_per_epoch",
        OC_CONST_PENALTY=10.0,  # large penalty forces epoch 0 fallback when ep>0 gain < 10
        KL_LIMIT=0.5,
    )
    res_c = run_mappo_instrumented(cfg_const, jax.random.PRNGKey(0))
    assert all(float(h["selected_epoch"]) == 0.0 for h in res_c["history"])
    assert "smax_fixed_dev" in PRESETS and "smax_causal" in PRESETS and "smax_3s5z" in PRESETS
