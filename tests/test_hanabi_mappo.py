"""Unit and smoke tests for Hanabi Neural MAPPO integration, masking, and mixed-checkpoint eval."""
from __future__ import annotations

from pathlib import Path

import jax
import jaxmarl
import numpy as np

from ia_mappo.mappo.baseline import (
    default_hanabi_config,
    prepare_mappo_env,
    run_mappo_instrumented,
)
from ia_mappo.mappo.diagnostics import (
    _eval_actor_sequence_logits,
    compute_candidate_passive_diagnostics,
    compute_shared_team_gae,
    unflatten_actor_axis,
)
from ia_mappo.mappo.hanabi_eval import (
    evaluate_hanabi_mixed_checkpoints,
    evaluate_hanabi_obl_crossplay,
    make_hanabi_pair_evaluator,
)
from ia_mappo.mappo.hanabi_runner import run_hanabi_oc_experiment


def test_hanabi_wrapper_no_actor_leakage() -> None:
    raw = jaxmarl.make("hanabi")
    cfg = default_hanabi_config(NUM_ENVS=4, NUM_STEPS=8, TOTAL_TIMESTEPS=64, NUM_MINIBATCHES=2)
    env, cfg_eff, use_av = prepare_mappo_env(cfg)
    assert use_av is True
    assert env.num_agents == 2
    sp_shape = raw.observation_space("agent_0").shape
    obs_dim = int(sp_shape[-1]) if isinstance(sp_shape, tuple) else int(sp_shape)
    assert env.world_state_size() == 2 * obs_dim + 2

    obs, state = env.reset(jax.random.PRNGKey(0))
    raw_obs, _ = raw.reset(jax.random.PRNGKey(0))
    assert np.allclose(np.asarray(obs["agent_0"]), np.asarray(raw_obs["agent_0"]))
    assert np.allclose(np.asarray(obs["agent_1"]), np.asarray(raw_obs["agent_1"]))
    assert obs["world_state"].shape == (2, env.world_state_size())
    av = env.get_avail_actions(state.env_state)
    assert int(np.sum(np.asarray(av["agent_0"]) > 0)) > 1
    assert int(np.sum(np.asarray(av["agent_1"]) > 0)) == 1


def test_hanabi_inactive_zero_ratio_deviation_and_zero_pairwise_interaction() -> None:
    cfg = default_hanabi_config(
        FC_DIM_SIZE=32,
        GRU_HIDDEN_DIM=32,
        NUM_ENVS=4,
        NUM_STEPS=16,
        TOTAL_TIMESTEPS=64,
        UPDATE_EPOCHS=2,
        NUM_MINIBATCHES=2,
    )
    captured: dict[str, object] = {}

    def _snap(u_step, aux, ctx):
        if u_step == 0:
            captured["aux"] = aux
            captured["ctx"] = ctx

    run_mappo_instrumented(cfg, jax.random.PRNGKey(5), diag_updates=[0], on_update_snapshot=_snap)
    aux = captured["aux"]  # type: ignore[assignment]
    ctx = captured["ctx"]  # type: ignore[assignment]

    actor_net = ctx["actor_network"]  # type: ignore[index]
    tb = aux["traj_batch"]  # type: ignore[index]
    old_p = aux["old_actor_params"]  # type: ignore[index]
    cand_p = jax.tree.map(lambda x: x[1], aux["epoch_actor_params"])  # type: ignore[index]

    old_cache = _eval_actor_sequence_logits(actor_net, old_p, aux["ac_init_hstate"], tb, True)  # type: ignore[index]
    _, cand_logp = _eval_actor_sequence_logits(actor_net, cand_p, aux["ac_init_hstate"], tb, True)  # type: ignore[index]

    active = np.asarray(tb.active, dtype=bool)
    assert np.any(~active) and np.any(active)
    inactive_ratio = np.exp(cand_logp[~active] - old_cache[1][~active])
    assert np.allclose(inactive_ratio, 1.0, atol=1e-6)

    n_ag, n_ev = 2, cfg["NUM_ENVS"]
    rewards_ten = unflatten_actor_axis(np.asarray(tb.reward), n_ag, n_ev)
    values_ten = unflatten_actor_axis(np.asarray(tb.value), n_ag, n_ev)
    last_v_en = np.zeros((n_ev, n_ag), dtype=np.float64)
    gd_te = unflatten_actor_axis(np.asarray(tb.global_done), n_ag, n_ev)[:, :, 0]
    adv_raw, adv_norm = compute_shared_team_gae(rewards_ten, values_ten, last_v_en, gd_te, cfg["GAMMA"], cfg["GAE_LAMBDA"])

    diag = compute_candidate_passive_diagnostics(
        actor_network=actor_net,
        base_actor_params=old_p,
        cand_actor_params=cand_p,
        ac_init_hstate=aux["ac_init_hstate"],  # type: ignore[index]
        traj_batch=tb,
        team_adv_raw=adv_raw,
        team_adv_norm=adv_norm,
        global_done_te=gd_te,
        old_logits_logp_cache=old_cache,
        use_avail_actions=True,
        num_agents=n_ag,
        num_envs=n_ev,
        clip_eps=float(cfg["CLIP_EPS"]),
    )
    assert np.isclose(diag["raw_trans_pair"], 0.0, atol=1e-7)
    assert np.isclose(diag["raw_env_pair"], 0.0, atol=1e-7)
    assert np.isclose(diag["raw_ep_pair"], 0.0, atol=1e-7)


def test_hanabi_mixed_checkpoint_obl_and_resumable_runner(tmp_path: Path) -> None:
    spec = {
        "seed": 42,
        "runs": [
            {
                "run_id": "hanabi_smoke",
                "regime": "nominal",
                "seeds": [0, 1],
                "eval_envs": 4,
                "eval_steps": 80,
                "require_complete_episodes": True,
                "max_diag_updates": 2,
                "checkpoint_every": 1,
                "mappo": {
                    "ENV_NAME": "hanabi",
                    "FC_DIM_SIZE": 32,
                    "GRU_HIDDEN_DIM": 32,
                    "NUM_ENVS": 4,
                    "NUM_STEPS": 16,
                    "TOTAL_TIMESTEPS": 128,
                    "UPDATE_EPOCHS": 2,
                    "NUM_MINIBATCHES": 2,
                },
            }
        ],
    }
    res = run_hanabi_oc_experiment(spec, tmp_path, resume=False)
    assert res["n_checkpoints"] == 2 * 2 * 3  # 2 seeds * 2 diag updates * (epoch 0, 1, 2)
    assert res["n_crossplay"] == 1
    assert (tmp_path / "hanabi_checkpoints.csv").exists()
    assert (tmp_path / "hanabi_crossplay.csv").exists()
    assert (tmp_path / "hanabi_report.md").exists()
    assert (tmp_path / "ckpt_hanabi_smoke_s0.bin").exists()

    # Check mixed-checkpoint contrast invariant and OBL graceful fallback
    import csv
    with (tmp_path / "hanabi_checkpoints.csv").open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        contrast = float(r["Jkk"]) - float(r["Jk0"]) - float(r["J0k"]) + float(r["J00"])
        assert np.isclose(float(r["interaction_contrast"]), contrast, atol=1e-7)
        assert np.isclose(float(r["compatibility_gap"]), 0.5 * contrast, atol=1e-7)

    # Resume check
    res_resume = run_hanabi_oc_experiment(spec, tmp_path, resume=True)
    assert len(res_resume["runs"]) == 2

    cfg = default_hanabi_config(FC_DIM_SIZE=32, GRU_HIDDEN_DIM=32, NUM_ENVS=4, NUM_STEPS=8, TOTAL_TIMESTEPS=64, NUM_MINIBATCHES=2)
    env, cfg_eff, _ = prepare_mappo_env(cfg)
    from ia_mappo.mappo.baseline import build_actor_network
    anet = build_actor_network(21, cfg_eff, 2)
    obl_none = evaluate_hanabi_obl_crossplay(env, anet, None, 32, eval_seed=0, obl_params=None, obl_weights_path=None)
    assert obl_none["obl_available"] is False
