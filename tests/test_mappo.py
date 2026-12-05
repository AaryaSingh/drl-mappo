"""Unit and integration tests for PR #4 passive JaxMARL MAPPO instrumentation."""
from __future__ import annotations

import csv
import math
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import pytest

jaxmarl = pytest.importorskip("jaxmarl")

from ia_mappo.analysis import analyze_passive_mappo
from ia_mappo.crossfit import crossfit_from_split_moments, shrinkage_from_fold_moments
from ia_mappo.estimators import ratio_terms
from ia_mappo.games import Game, make_game
from ia_mappo.moments import batch_moments, bernoulli_chi_squared
from ia_mappo.mappo import (
    CooperativeMatrixEnv,
    categorical_kl_and_chi2,
    compute_candidate_passive_diagnostics,
    compute_recurrent_conditioning_audit,
    compute_shared_team_gae,
    compute_shared_team_mc_advantages,
    default_mpe_config,
    derive_stream_seeds,
    episode_segment_crossfit_folds,
    episode_segment_pseudo_values,
    evaluate_checkpoint_pair,
    make_continuation_mc_evaluator,
    make_crn_evaluator,
    make_heldout_old_rollout_fn,
    prepare_mappo_env,
    run_mappo_instrumented,
    run_mpe_transfer_diagnostics,
    run_passive_mappo_experiment,
    run_upstream_scan_baseline,
    solve_matched_kl_alpha,
    split_eval_keys,
    summarize_paired_returns,
    unflatten_actor_axis,
)
from ia_mappo.mappo.diagnostics import _safe_ratio_decomposition
from ia_mappo.policies import team_kl


def _max_tree_diff(tree_a, tree_b) -> float:
    leaves_a = jax.tree.leaves(tree_a)
    leaves_b = jax.tree.leaves(tree_b)
    assert len(leaves_a) == len(leaves_b)
    return max(float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) for a, b in zip(leaves_a, leaves_b))


def test_baseline_optimization_invariance_mpe():
    cfg = default_mpe_config(
        ENV_NAME="MPE_simple_spread_v3",
        NUM_ENVS=4,
        NUM_STEPS=16,
        TOTAL_TIMESTEPS=128,
        FC_DIM_SIZE=16,
        GRU_HIDDEN_DIM=16,
        UPDATE_EPOCHS=2,
        NUM_MINIBATCHES=2,
    )
    ref = run_upstream_scan_baseline(cfg, jax.random.PRNGKey(7))

    snapshots = []

    def _hook(u_step, aux, ctx):
        # Also invoke CRN eval with an isolated eval RNG stream to prove eval never perturbs training
        ev_fn = make_crn_evaluator(ctx["env"], ctx["actor_network"], ctx["use_avail_actions"], ctx["config"], 4, 8)
        ev = evaluate_checkpoint_pair(ev_fn, aux["old_actor_params"], aux["old_actor_params"], eval_seed=999 + u_step, gamma=0.99)
        assert ev["diff_step_return"] == 0.0
        snapshots.append(u_step)

    inst = run_mappo_instrumented(cfg, jax.random.PRNGKey(7), diag_updates=[0, 1], on_update_snapshot=_hook)
    assert snapshots == [0, 1]
    assert _max_tree_diff(ref["actor_params"], inst["actor_params"]) == 0.0
    assert _max_tree_diff(ref["critic_params"], inst["critic_params"]) == 0.0


def test_unshuffled_joint_alignment_and_old_logp_replay():
    cfg = default_mpe_config(
        ENV_NAME="MPE_simple_spread_v3",
        NUM_ENVS=4,
        NUM_STEPS=30,  # >25 steps forces mid-rollout episode reset inside MPE
        TOTAL_TIMESTEPS=120,
        FC_DIM_SIZE=16,
        GRU_HIDDEN_DIM=16,
        UPDATE_EPOCHS=2,
        NUM_MINIBATCHES=2,
    )
    captured = []

    def _hook(u_step, aux, ctx):
        tb = aux["traj_batch"]
        n_ag = ctx["env"].num_agents
        n_ev = ctx["config"]["NUM_ENVS"]
        obs_ten = unflatten_actor_axis(np.asarray(tb.obs), n_ag, n_ev)
        assert obs_ten.shape == (30, 4, 3, obs_ten.shape[-1])
        # Agent own velocity/pos slots (dims 2:4) differ across agents in the same env
        assert float(np.max(np.abs(obs_ten[:, :, 0, :] - obs_ten[:, :, 1, :]))) > 1e-4

        last_ws = aux["last_obs_world_state"].swapaxes(0, 1).reshape((ctx["config"]["NUM_ACTORS"], -1))
        _, lv = ctx["critic_network"].apply(
            aux["old_critic_params"], aux["last_cr_hstate"], (last_ws[None, :], aux["last_done"][None, :])
        )
        lv_en = np.asarray(lv).squeeze().reshape((n_ag, n_ev)).T
        rew_ten = unflatten_actor_axis(np.asarray(tb.reward), n_ag, n_ev)
        val_ten = unflatten_actor_axis(np.asarray(tb.value), n_ag, n_ev)
        gd_te = unflatten_actor_axis(np.asarray(tb.global_done), n_ag, n_ev)[:, :, 0]
        adv_raw, adv_norm = compute_shared_team_gae(rew_ten, val_ten, lv_en, gd_te, 0.99, 0.95)

        cand_p = jax.tree.map(lambda x: x[1], aux["epoch_actor_params"])
        diag = compute_candidate_passive_diagnostics(
            actor_network=ctx["actor_network"],
            base_actor_params=aux["old_actor_params"],
            cand_actor_params=cand_p,
            ac_init_hstate=aux["ac_init_hstate"],
            traj_batch=tb,
            team_adv_raw=adv_raw,
            team_adv_norm=adv_norm,
            use_avail_actions=ctx["use_avail_actions"],
            num_agents=n_ag,
            num_envs=n_ev,
            clip_eps=0.2,
            measure_overhead=True,
        )
        assert diag["old_logp_replay_max_diff"] < 1e-5
        assert np.isfinite(diag["raw_env_g_cov_pp"])
        assert np.isfinite(diag["norm_env_g_cov_pp"])
        captured.append(diag)

    run_mappo_instrumented(cfg, jax.random.PRNGKey(3), diag_updates=[0], on_update_snapshot=_hook)
    assert len(captured) == 1


def test_matrix_game_jax_vs_exact_numpy_ratios_and_kl():
    rng = np.random.default_rng(12)
    game = make_game(3, "dense", coupling=1.2, triple=0.8, rng=rng)
    raw_env = CooperativeMatrixEnv(game, horizon=1, include_prev_actions=False)
    cfg = default_mpe_config(
        ENV_NAME="CooperativeMatrixGame",
        NUM_ENVS=8,
        NUM_STEPS=4,
        TOTAL_TIMESTEPS=32,
        FC_DIM_SIZE=16,
        GRU_HIDDEN_DIM=16,
        UPDATE_EPOCHS=2,
        NUM_MINIBATCHES=2,
        LR=5e-2,
        ENT_COEF=0.0,
    )

    checked = []

    def _hook(u_step, aux, ctx):
        tb = aux["traj_batch"]
        n_ag = ctx["env"].num_agents
        n_ev = ctx["config"]["NUM_ENVS"]
        cand_p = jax.tree.map(lambda x: x[1], aux["epoch_actor_params"])

        ob = raw_env._agent_eye[None, :, :]
        dn = jnp.zeros((1, n_ag), dtype=bool)
        ih_mat = jnp.zeros((n_ag, 16), dtype=jnp.float32)
        _, pi_old_m = ctx["actor_network"].apply(aux["old_actor_params"], ih_mat, (ob, dn))
        _, pi_new_m = ctx["actor_network"].apply(cand_p, ih_mat, (ob, dn))
        p_old = np.asarray(jax.nn.softmax(pi_old_m.logits[0], axis=-1)[:, 1], dtype=np.float64)
        p_new = np.asarray(jax.nn.softmax(pi_new_m.logits[0], axis=-1)[:, 1], dtype=np.float64)

        actions_ten = unflatten_actor_axis(np.asarray(tb.action), n_ag, n_ev)
        # Verify JAX reward equals exact numpy Game.reward
        rew_ten = unflatten_actor_axis(np.asarray(tb.reward), n_ag, n_ev)
        np_rew = game.reward(actions_ten)
        np.testing.assert_allclose(rew_ten[:, :, 0], np_rew, atol=1e-5)

        adv = np_rew - game.expected(p_old)
        old_lp = np.where(actions_ten == 1, np.log(p_old), np.log1p(-p_old))
        new_lp = np.where(actions_ten == 1, np.log(p_new), np.log1p(-p_new))
        np_terms = ratio_terms(old_lp, new_lp, adv)

        diag = compute_candidate_passive_diagnostics(
            actor_network=ctx["actor_network"],
            base_actor_params=aux["old_actor_params"],
            cand_actor_params=cand_p,
            ac_init_hstate=aux["ac_init_hstate"],
            traj_batch=tb,
            team_adv_raw=adv,
            team_adv_norm=adv,
            use_avail_actions=False,
            num_agents=n_ag,
            num_envs=n_ev,
            clip_eps=0.2,
        )
        np.testing.assert_allclose(diag["team_kl_mean"], team_kl(p_old, p_new), atol=1e-5)
        np.testing.assert_allclose(diag["raw_trans_g1"], float(np.mean(np_terms["g1"])), atol=1e-5)
        np.testing.assert_allclose(diag["raw_trans_pair"], float(np.mean(np_terms["pair"])), atol=1e-5)
        np.testing.assert_allclose(diag["raw_trans_g2"], float(np.mean(np_terms["g2"])), atol=1e-5)
        np.testing.assert_allclose(diag["raw_joint_is"], float(np.mean(np_terms["joint_is"])), atol=1e-5)
        checked.append(True)

    run_mappo_instrumented(cfg, jax.random.PRNGKey(5), raw_env=raw_env, diag_updates=[0], on_update_snapshot=_hook)
    assert checked == [True]


def test_inactive_agent_and_avail_actions_mask_identity():
    # Shape (T=4, E=3, N=3, A=4); action 2 unavailable everywhere; agent 1 inactive on half of rows
    rng = np.random.default_rng(21)
    lo = rng.normal(0.0, 0.5, size=(4, 3, 3, 4))
    ln = lo + rng.normal(0.0, 0.25, size=(4, 3, 3, 4))
    avail = np.array([[[[1, 1, 0, 1]] * 3] * 3] * 4, dtype=np.float64)
    lo_m = lo - (1.0 - avail) * 1e10
    ln_m = ln - (1.0 - avail) * 1e10

    actions = rng.choice([0, 1, 3], size=(4, 3, 3))
    adv = rng.normal(size=(4, 3))
    active = np.ones((4, 3, 3), dtype=bool)
    active[:, :, 1] = False

    def _logp(logits, act):
        m = logits - np.max(logits, axis=-1, keepdims=True)
        lsm = m - np.log(np.sum(np.exp(m), axis=-1, keepdims=True))
        return np.take_along_axis(lsm, act[..., None], axis=-1)[..., 0]

    old_lp = _logp(lo_m, actions)
    new_lp = _logp(ln_m, actions)
    kl_masked = categorical_kl_and_chi2(lo_m, ln_m, active)
    # Match active {0, 2} explicitly with full weights zeroed on agent 1
    kl_only_02 = categorical_kl_and_chi2(lo_m[:, :, [0, 2], :], ln_m[:, :, [0, 2], :], np.ones((4, 3, 2), dtype=bool))
    np.testing.assert_allclose(kl_masked["team_kl_mean"], kl_only_02["team_kl_mean"], atol=1e-12)
    np.testing.assert_allclose(kl_masked["chi2_sum_mean"], kl_only_02["chi2_sum_mean"], atol=1e-12)

    dec_masked = _safe_ratio_decomposition(old_lp, new_lp, adv, active, clip_eps=0.2)
    dec_only_02 = _safe_ratio_decomposition(
        old_lp[:, :, [0, 2]], new_lp[:, :, [0, 2]], adv, np.ones((4, 3, 2), dtype=bool), clip_eps=0.2
    )
    np.testing.assert_allclose(dec_masked["g1_te"], dec_only_02["g1_te"], atol=1e-12)
    np.testing.assert_allclose(dec_masked["pair_te"], dec_only_02["pair_te"], atol=1e-12)
    np.testing.assert_allclose(dec_masked["jis"]["joint_is_mean"], dec_only_02["jis"]["joint_is_mean"], atol=1e-12)


def test_passive_mappo_runner_end_to_end(tmp_path: Path):
    spec = {
        "name": "mini_mappo_test",
        "seed": 0,
        "output": str(tmp_path / "mappo_out"),
        "runs": [
            {
                "run_id": "matrix_chain_n3",
                "env_kind": "matrix_game",
                "regime": "exact_matrix",
                "agents": 3,
                "topology": "chain",
                "coupling": 1.0,
                "triple": 0.0,
                "horizon": 1,
                "seeds": [0, 1],
                "eval_envs": 16,
                "eval_steps": 8,
                "max_diag_updates": 2,
                "mappo": {
                    "NUM_ENVS": 4,
                    "NUM_STEPS": 8,
                    "TOTAL_TIMESTEPS": 64,
                    "FC_DIM_SIZE": 16,
                    "GRU_HIDDEN_DIM": 16,
                    "UPDATE_EPOCHS": 2,
                    "NUM_MINIBATCHES": 2,
                },
            },
            {
                "run_id": "mpe_spread_smoke",
                "env_kind": "jaxmarl",
                "regime": "nominal",
                "seeds": [0],
                "eval_envs": 8,
                "eval_steps": 16,
                "max_diag_updates": 2,
                "mappo": {
                    "ENV_NAME": "MPE_simple_spread_v3",
                    "NUM_ENVS": 4,
                    "NUM_STEPS": 16,
                    "TOTAL_TIMESTEPS": 128,
                    "FC_DIM_SIZE": 16,
                    "GRU_HIDDEN_DIM": 16,
                    "UPDATE_EPOCHS": 2,
                    "NUM_MINIBATCHES": 2,
                },
            },
        ],
    }
    meta = run_passive_mappo_experiment(spec, tmp_path / "mappo_out")
    assert meta["n_checkpoint_rows"] == 2 * 2 * 2 + 1 * 2 * 2  # (2 seeds + 1 seed) * 2 updates * 2 epochs = 12
    assert (tmp_path / "mappo_out" / "checkpoints.csv").is_file()
    assert (tmp_path / "mappo_out" / "training_history.csv").is_file()
    assert (tmp_path / "mappo_out" / "config.json").is_file()

    ana = analyze_passive_mappo(tmp_path / "mappo_out", tmp_path / "mappo_ana", n_boot=30, seed=0)
    assert ana["meta"]["max_old_logp_replay_diff"] < 1e-4
    assert ana["meta"]["max_ho_old_logp_replay_diff"] < 1e-4
    assert ana["meta"]["has_heldout_decomposition"] is True
    assert ana["meta"]["primary_cluster_mode"] == "ep"
    assert (tmp_path / "mappo_ana" / "mappo_report.md").is_file()
    assert (tmp_path / "mappo_ana" / "mappo_predictive.csv").is_file()
    assert (tmp_path / "mappo_ana" / "mappo_uncertainty.csv").is_file()
    assert (tmp_path / "mappo_ana" / "mappo_decomposition.csv").is_file()
    assert len(ana["decomposition"]) >= 2


def test_categorical_chi2_direction_and_support():
    # Strongly asymmetric binary probs where chi^2(q || p) != chi^2(p || q)
    p = np.array([0.2, 0.85, 0.1], dtype=np.float64)
    q = np.array([0.6, 0.50, 0.35], dtype=np.float64)
    lo = np.log(np.stack([1.0 - p, p], axis=-1))[None, None, :, :]
    ln = np.log(np.stack([1.0 - q, q], axis=-1))[None, None, :, :]
    act = np.ones((1, 1, 3), dtype=bool)
    res = categorical_kl_and_chi2(lo, ln, act)
    expected_chi2 = float(np.sum(bernoulli_chi_squared(p, q)))
    reverse_chi2 = float(np.sum(bernoulli_chi_squared(q, p)))
    assert abs(expected_chi2 - reverse_chi2) > 0.5
    np.testing.assert_allclose(res["chi2_sum_mean"], expected_chi2, atol=1e-12)
    assert res["chi2_valid_frac"] == 1.0

    # q(a)=0 where p(a)>0 is valid for E_p[(q/p - 1)^2]; p=(0.5,0.5), q=(1,0) => chi^2(q||p) = 1.0
    lo_ok = np.array([[[[0.0, 0.0]]]], dtype=np.float64)
    ln_ok = np.array([[[[0.0, -1e9]]]], dtype=np.float64)
    res_ok = categorical_kl_and_chi2(lo_ok, ln_ok, np.ones((1, 1, 1), dtype=bool))
    assert res_ok["chi2_valid_frac"] == 1.0
    np.testing.assert_allclose(res_ok["chi2_sum_mean"], 1.0, atol=1e-12)

    # p(a)=0 where q(a)>0 violates importance-sampling support => chi2_valid_frac = 0.0
    lo_bad = np.array([[[[0.0, -1e9]]]], dtype=np.float64)
    ln_bad = np.array([[[[0.0, 0.0]]]], dtype=np.float64)
    res_bad = categorical_kl_and_chi2(lo_bad, ln_bad, np.ones((1, 1, 1), dtype=bool))
    assert res_bad["chi2_valid_frac"] == 0.0
    assert np.isnan(res_bad["chi2_sum_mean"])


def test_episode_segment_pseudo_values_identities():
    rng = np.random.default_rng(77)
    g1 = rng.normal(0.3, 1.0, size=(12, 4))
    pair = rng.normal(-0.1, 0.5, size=(12, 4))

    # 1. Unequal/truncated episodes preserve exact transition mean
    dones = np.zeros((12, 4), dtype=bool)
    dones[[3, 9], 0] = True
    dones[[4, 8, 11], 1] = True
    dones[[5], 2] = True
    # env 3 has no termination -> 1 trailing segment
    x_ep, y_ep, n_seg = episode_segment_pseudo_values(g1, pair, dones)
    assert n_seg == 3 + 3 + 2 + 1
    np.testing.assert_allclose(np.mean(x_ep), np.mean(g1), atol=1e-12)
    np.testing.assert_allclose(np.mean(y_ep), np.mean(pair), atol=1e-12)

    # 2. All-False done reduces identically to env-level means
    x_env, y_env, n_env = episode_segment_pseudo_values(g1, pair, np.zeros((12, 4), dtype=bool))
    assert n_env == 4
    np.testing.assert_allclose(x_env, np.mean(g1, axis=0), atol=1e-12)
    np.testing.assert_allclose(y_env, np.mean(pair, axis=0), atol=1e-12)

    # 3. All-True done reduces identically to transition-level values
    x_tr, y_tr, n_tr = episode_segment_pseudo_values(g1, pair, np.ones((12, 4), dtype=bool))
    assert n_tr == 48
    np.testing.assert_allclose(x_tr, g1.T.ravel(), atol=1e-12)
    np.testing.assert_allclose(y_tr, pair.T.ravel(), atol=1e-12)


def test_heldout_rollout_matches_crn_evaluator_and_smax_map_name():
    # Verify SMAX map_name convenience resolution
    env_smax, cfg_smax, use_av_smax = prepare_mappo_env(
        default_mpe_config(
            ENV_NAME="HeuristicEnemySMAX",
            ENV_KWARGS={"map_name": "2s3z"},
            NUM_ENVS=4,
            NUM_STEPS=8,
            TOTAL_TIMESTEPS=32,
            NUM_MINIBATCHES=2,
        )
    )
    assert use_av_smax is True
    assert env_smax.num_agents == 5
    assert cfg_smax["NUM_ACTORS"] == 20

    # Verify held-out rollout returns bit-for-bit identical rewards/dones to make_crn_evaluator
    cfg = default_mpe_config(
        ENV_NAME="MPE_simple_spread_v3",
        NUM_ENVS=4,
        NUM_STEPS=16,
        TOTAL_TIMESTEPS=64,
        FC_DIM_SIZE=16,
        GRU_HIDDEN_DIM=16,
        UPDATE_EPOCHS=1,
        NUM_MINIBATCHES=2,
    )
    verified = []

    def _hook(u_step, aux, ctx):
        ev_fn = make_crn_evaluator(ctx["env"], ctx["actor_network"], ctx["use_avail_actions"], ctx["config"], 4, 26)
        ho_fn = make_heldout_old_rollout_fn(
            ctx["env"], ctx["actor_network"], ctx["critic_network"], ctx["use_avail_actions"], ctx["config"], 4, 26
        )
        k_reset, k_env, k_act_old, _ = split_eval_keys(1234)
        r_crn, d_crn = ev_fn(aux["old_actor_params"], k_reset, k_env, k_act_old)
        r_ho, d_ho, ho_tb, ho_h0, ho_lv = ho_fn(
            aux["old_actor_params"], aux["old_critic_params"], k_reset, k_env, k_act_old
        )
        np.testing.assert_array_equal(np.asarray(r_ho), np.asarray(r_crn))
        np.testing.assert_array_equal(np.asarray(d_ho), np.asarray(d_crn))

        n_ag = ctx["env"].num_agents
        ho_rew = unflatten_actor_axis(np.asarray(ho_tb.reward), n_ag, 4)
        ho_val = unflatten_actor_axis(np.asarray(ho_tb.value), n_ag, 4)
        ho_lv_en = np.asarray(ho_lv).reshape((n_ag, 4)).T
        ho_gd = unflatten_actor_axis(np.asarray(ho_tb.global_done), n_ag, 4)[:, :, 0].astype(bool)
        adv_mc, _, comp_frac = compute_shared_team_mc_advantages(ho_rew, ho_val, ho_lv_en, ho_gd, 0.99)
        assert adv_mc.shape == (26, 4)
        assert comp_frac == 1.0  # JaxMARL MPE sets done["__all__"] at step index 25 (26 steps/episode)
        verified.append(True)

    run_mappo_instrumented(cfg, jax.random.PRNGKey(11), diag_updates=[0], on_update_snapshot=_hook)
    assert verified == [True]


def test_smax_avail_actions_and_dead_agent_mask():
    # Minimal HeuristicEnemySMAX check verifying avail_actions + active mask plumbing
    cfg = default_mpe_config(
        ENV_NAME="HeuristicEnemySMAX",
        ENV_KWARGS={},
        NUM_ENVS=2,
        NUM_STEPS=8,
        TOTAL_TIMESTEPS=32,
        FC_DIM_SIZE=16,
        GRU_HIDDEN_DIM=16,
        UPDATE_EPOCHS=2,
        NUM_MINIBATCHES=2,
    )
    diags = []

    def _hook(u_step, aux, ctx):
        tb = aux["traj_batch"]
        n_ag = ctx["env"].num_agents
        n_ev = ctx["config"]["NUM_ENVS"]
        rew_ten = unflatten_actor_axis(np.asarray(tb.reward), n_ag, n_ev)
        val_ten = unflatten_actor_axis(np.asarray(tb.value), n_ag, n_ev)
        last_ws = aux["last_obs_world_state"].swapaxes(0, 1).reshape((ctx["config"]["NUM_ACTORS"], -1))
        _, lv = ctx["critic_network"].apply(
            aux["old_critic_params"], aux["last_cr_hstate"], (last_ws[None, :], aux["last_done"][None, :])
        )
        lv_en = np.asarray(lv).squeeze().reshape((n_ag, n_ev)).T
        gd_te = unflatten_actor_axis(np.asarray(tb.global_done), n_ag, n_ev)[:, :, 0]
        adv_raw, adv_norm = compute_shared_team_gae(rew_ten, val_ten, lv_en, gd_te, 0.99, 0.95)
        cand_p = jax.tree.map(lambda x: x[0], aux["epoch_actor_params"])
        d = compute_candidate_passive_diagnostics(
            actor_network=ctx["actor_network"],
            base_actor_params=aux["old_actor_params"],
            cand_actor_params=cand_p,
            ac_init_hstate=aux["ac_init_hstate"],
            traj_batch=tb,
            team_adv_raw=adv_raw,
            team_adv_norm=adv_norm,
            use_avail_actions=True,
            num_agents=n_ag,
            num_envs=n_ev,
            clip_eps=0.2,
        )
        diags.append(d)

    out = run_mappo_instrumented(cfg, jax.random.PRNGKey(9), diag_updates=[0], on_update_snapshot=_hook)
    assert out["use_avail_actions"] is True
    assert len(diags) == 1
    assert diags[0]["old_logp_replay_max_diff"] < 1e-4
    assert 0.0 < diags[0]["active_agent_frac"] <= 1.0


def test_variable_length_episode_and_winrate_eval_consistency():
    # Policy A finishes short 4-step episodes (repeatedly in T=16), Policy B finishes single 10-step episodes
    r_old = np.zeros((16, 4), dtype=np.float64)
    d_old = np.zeros((16, 4), dtype=bool)
    w_old = np.full((16, 4), np.nan, dtype=np.float64)
    for t in (3, 7, 11, 15):
        r_old[t, :] = 1.0
        d_old[t, :] = True
        w_old[t, :] = 1.0

    r_cand = np.zeros((16, 4), dtype=np.float64)
    d_cand = np.zeros((16, 4), dtype=bool)
    w_cand = np.full((16, 4), np.nan, dtype=np.float64)
    # Episode 1 completes at t=9 with reward=3.0 (win=0.0); trailing steps t=10..15 have 0 reward and no done
    r_cand[9, :] = 3.0
    d_cand[9, :] = True
    w_cand[9, :] = 0.0

    summ = summarize_paired_returns(
        r_old, d_old, r_cand, d_cand, gamma=0.99, wins_old=w_old, wins_cand=w_cand, require_complete_episodes=True
    )
    assert summ["complete_ep_all_done"] is True
    assert summ["paired_complete_ep_frac"] == 1.0
    assert math.isclose(summ["old_complete_ep_return"], 1.0, rel_tol=1e-9)
    assert math.isclose(summ["cand_complete_ep_return"], 3.0, rel_tol=1e-9)
    assert math.isclose(summ["diff_complete_ep_return"], 2.0, rel_tol=1e-9)
    assert math.isclose(summ["old_win_rate"], 1.0, rel_tol=1e-9)
    assert math.isclose(summ["cand_win_rate"], 0.0, rel_tol=1e-9)
    assert math.isclose(summ["diff_win_rate"], -1.0, rel_tol=1e-9)

    # Under short window T=6 where Policy B never completes, partial episodes must fail fast when required
    with pytest.raises(ValueError, match="Incomplete paired episodes"):
        summarize_paired_returns(
            r_old[:6], d_old[:6], r_cand[:6], d_cand[:6], gamma=0.99, require_complete_episodes=True
        )
    partial_summ = summarize_paired_returns(r_old[:6], d_old[:6], r_cand[:6], d_cand[:6], gamma=0.99)
    assert partial_summ["complete_ep_all_done"] is False
    assert np.isnan(partial_summ["diff_complete_ep_return"])
    # Fixed-horizon discounted return still stays well-defined over T=6 identically
    assert math.isclose(partial_summ["old_fixed_horizon_disc_return"], 0.99 ** 3, rel_tol=1e-9)


def test_smax_2s3z_map_name_and_recurrent_conditioning_audit():
    cfg = default_mpe_config(
        ENV_NAME="MPE_simple_spread_v3",
        NUM_ENVS=4,
        NUM_STEPS=60,  # spans 2 MPE episode resets per env so post_reset_full_episode is populated
        TOTAL_TIMESTEPS=480,  # 2 updates so u=1 enters with nonzero carried hidden state
        FC_DIM_SIZE=16,
        GRU_HIDDEN_DIM=16,
        UPDATE_EPOCHS=2,
        NUM_MINIBATCHES=2,
    )
    audits = []

    def _hook(u_step, aux, ctx):
        if u_step < 1:
            return
        tb = aux["traj_batch"]
        n_ag = ctx["env"].num_agents
        n_ev = ctx["config"]["NUM_ENVS"]
        last_ws = aux["last_obs_world_state"].swapaxes(0, 1).reshape((ctx["config"]["NUM_ACTORS"], -1))
        _, lv = ctx["critic_network"].apply(
            aux["old_critic_params"], aux["last_cr_hstate"], (last_ws[None, :], aux["last_done"][None, :])
        )
        lv_en = np.asarray(lv).squeeze().reshape((n_ag, n_ev)).T
        rew_ten = unflatten_actor_axis(np.asarray(tb.reward), n_ag, n_ev)
        val_ten = unflatten_actor_axis(np.asarray(tb.value), n_ag, n_ev)
        gd_te = unflatten_actor_axis(np.asarray(tb.global_done), n_ag, n_ev)[:, :, 0]
        adv_raw, _ = compute_shared_team_gae(rew_ten, val_ten, lv_en, gd_te, 0.99, 0.95)
        cand_p = jax.tree.map(lambda x: x[1], aux["epoch_actor_params"])
        aud = compute_recurrent_conditioning_audit(
            actor_network=ctx["actor_network"],
            base_actor_params=aux["old_actor_params"],
            cand_actor_params=cand_p,
            ac_init_hstate=aux["ac_init_hstate"],
            traj_batch=tb,
            team_adv_raw=adv_raw,
            use_avail_actions=ctx["use_avail_actions"],
            num_agents=n_ag,
            num_envs=n_ev,
            clip_eps=0.2,
            burnin_steps=8,
        )
        audits.append(aud)

    run_mappo_instrumented(cfg, jax.random.PRNGKey(11), diag_updates=[0, 1], on_update_snapshot=_hook)
    assert len(audits) == 1
    a = audits[0]
    assert a["stored_carry"]["n_steps_used"] == 60 * 4
    assert a["burnin"]["n_steps_used"] == (60 - 8) * 4
    assert a["post_reset_full_episode"]["n_steps_used"] > 0
    assert np.isfinite(a["post_reset_full_episode"]["g1"])
    assert a["post_reset_full_episode"]["max_cand_logp_diff_stored_vs_zero_post_reset"] < 1e-5

    # Verify JSON-friendly SMAX 2s3z map_name resolution cleanly
    smax_cfg = default_mpe_config(
        ENV_NAME="HeuristicEnemySMAX",
        ENV_KWARGS={"map_name": "2s3z"},
        NUM_ENVS=4,
        NUM_STEPS=8,
        TOTAL_TIMESTEPS=32,
    )
    smax_env, _, smax_avail = prepare_mappo_env(smax_cfg)
    assert smax_env.num_agents == 5
    assert smax_avail is True


def test_transfer_diagnostics_mc_oracle_and_kl_interpolation(tmp_path: Path):
    # 1. Exact MC continuation check on CooperativeMatrixEnv(horizon=1) + zero-diff invariance with state capture
    rng = np.random.default_rng(19)
    game = make_game(3, "dense", coupling=1.2, triple=0.4, rng=rng)
    raw_env = CooperativeMatrixEnv(game, horizon=1, include_prev_actions=False)
    cfg = default_mpe_config(
        ENV_NAME="CooperativeMatrixGame",
        NUM_ENVS=8,
        NUM_STEPS=4,
        TOTAL_TIMESTEPS=32,
        FC_DIM_SIZE=16,
        GRU_HIDDEN_DIM=16,
        UPDATE_EPOCHS=4,
        NUM_MINIBATCHES=2,
        LR=0.05,
        ENT_COEF=0.0,
    )
    ref = run_upstream_scan_baseline(cfg, jax.random.PRNGKey(2), raw_env=raw_env)
    results_checked = []

    def _hook(u_step, aux, ctx):
        tb = aux["traj_batch"]
        n_ag = ctx["env"].num_agents
        n_ev = ctx["config"]["NUM_ENVS"]
        t_steps = ctx["config"]["NUM_STEPS"]
        cand_p = jax.tree.map(lambda x: x[-1], aux["epoch_actor_params"])

        mc_eval = make_continuation_mc_evaluator(
            ctx["env"], ctx["actor_network"], False, ctx["config"], n_states=t_steps * n_ev, n_rollouts_per_state=64, max_cont_steps=2, gamma=0.99
        )
        m_st = t_steps * n_ev
        es_m = jax.tree.map(lambda x: x.reshape((m_st,) + x.shape[2:]), aux["rollout_env_states"])
        obs_m = jax.tree.map(lambda x: x.reshape((m_st,) + x.shape[2:]), aux["rollout_obs"])
        done_mn = jnp.asarray(unflatten_actor_axis(np.asarray(tb.done), n_ag, n_ev)).reshape((m_st, n_ag))
        act_mn = jnp.asarray(unflatten_actor_axis(np.asarray(tb.action), n_ag, n_ev)).reshape((m_st, n_ag))
        h_mn = jnp.swapaxes(aux["rollout_ac_hstates"].reshape((t_steps, n_ag, n_ev, -1)), 1, 2).reshape((m_st, n_ag, -1))

        v_mk, qt_mk, qc_mk = mc_eval(
            aux["old_actor_params"], cand_p, es_m, obs_m, done_mn, h_mn, act_mn, jax.random.PRNGKey(123)
        )
        qt_mean = np.mean(np.asarray(qt_mk, dtype=np.float64), axis=1)
        exact_rew_m = game.reward(np.asarray(act_mn))
        # In H=1 CooperativeMatrixEnv, taking forced action yields exact reward with zero future variance
        np.testing.assert_allclose(qt_mean, exact_rew_m, atol=1e-5)

        ob = raw_env._agent_eye[None, :, :]
        dn = jnp.zeros((1, n_ag), dtype=bool)
        ih_m = jnp.zeros((n_ag, 16), dtype=jnp.float32)
        _, pi_o = ctx["actor_network"].apply(aux["old_actor_params"], ih_m, (ob, dn))
        _, pi_c = ctx["actor_network"].apply(cand_p, ih_m, (ob, dn))
        p_o = np.asarray(jax.nn.softmax(pi_o.logits[0], axis=-1)[:, 1], dtype=np.float64)
        p_c = np.asarray(jax.nn.softmax(pi_c.logits[0], axis=-1)[:, 1], dtype=np.float64)
        exact_g_star = game.expected(p_c) - game.expected(p_o)
        mc_g_star = float(np.mean(np.asarray(qc_mk) - np.asarray(v_mk)))
        assert abs(mc_g_star - exact_g_star) < 0.08

        # Matched-KL interpolation reachable & unreachable target check
        a_reach, kl_reach, ok_reach = solve_matched_kl_alpha(
            ctx["actor_network"], aux["old_actor_params"], cand_p, aux["ac_init_hstate"], tb, False, n_ag, n_ev, 0.02
        )
        assert ok_reach is True
        assert abs(kl_reach - 0.02) < 0.003
        assert a_reach > 0.0

        _, _, ok_unreach = solve_matched_kl_alpha(
            ctx["actor_network"], aux["old_actor_params"], cand_p, aux["ac_init_hstate"], tb, False, n_ag, n_ev, 50.0, max_alpha=4.0
        )
        assert ok_unreach is False
        results_checked.append(True)

    inst = run_mappo_instrumented(
        cfg, jax.random.PRNGKey(2), raw_env=raw_env, diag_updates=[0], on_update_snapshot=_hook, capture_rollout_states=True
    )
    assert results_checked == [True]
    assert _max_tree_diff(ref["actor_params"], inst["actor_params"]) == 0.0
    assert _max_tree_diff(ref["critic_params"], inst["critic_params"]) == 0.0

    # 2. Mini end-to-end MPE transfer diagnostics smoke test
    smoke_specs = [
        {
            "run_id": "mpe_smoke_diag",
            "seeds": [0],
            "diag_updates": [0],
            "mappo": {
                "ENV_NAME": "MPE_simple_spread_v3",
                "NUM_ENVS": 4,
                "NUM_STEPS": 32,
                "TOTAL_TIMESTEPS": 128,
                "FC_DIM_SIZE": 16,
                "GRU_HIDDEN_DIM": 16,
                "UPDATE_EPOCHS": 2,
                "NUM_MINIBATCHES": 2,
                "LR": 0.005,
                "CLIP_EPS": 0.2,
            },
        }
    ]
    res = run_mpe_transfer_diagnostics(
        tmp_path / "td_out",
        seed=0,
        run_specs=smoke_specs,
        kl_targets=(0.02, 0.20),
        eval_envs=8,
        eval_steps=32,
        n_mc_time_slices=4,
        n_mc_rollouts=4,
        max_mc_steps=26,
        reliability_replicates=2,
        reliability_budgets=(4, 8),
    )
    assert Path(res["report_path"]).is_file()
    for fn in (
        "matched_kl_interpolation.csv",
        "matched_kl_summary.csv",
        "mc_continuation_reference.csv",
        "mc_continuation_summary.csv",
        "recurrent_conditioning_audit.csv",
        "recurrent_conditioning_summary.csv",
        "label_reliability_replicates.csv",
        "label_reliability_summary.csv",
    ):
        assert (tmp_path / "td_out" / fn).is_file()
    with (tmp_path / "td_out" / "matched_kl_interpolation.csv").open(newline="") as f:
        mk_rows = list(csv.DictReader(f))
    assert mk_rows
    assert int(mk_rows[0]["diag_seed"]) != int(mk_rows[0]["eval_seed"])
    assert "ho_mc_ep_g2" in mk_rows[0] and np.isfinite(float(mk_rows[0]["ho_mc_ep_g2"]))


def test_stream_bc_rng_independence_and_gap_naming(tmp_path: Path):
    diag_seed, eval_seed = derive_stream_seeds(100, 0, 2, 5)
    assert diag_seed != eval_seed

    cfg = default_mpe_config(
        ENV_NAME="MPE_simple_spread_v3",
        NUM_ENVS=4,
        NUM_STEPS=32,
        TOTAL_TIMESTEPS=128,
        FC_DIM_SIZE=16,
        GRU_HIDDEN_DIM=16,
        UPDATE_EPOCHS=2,
        NUM_MINIBATCHES=2,
        LR=0.005,
    )
    stream_checked = []

    def _hook(u_step, aux, ctx):
        ev_fn = make_crn_evaluator(
            ctx["env"], ctx["actor_network"], ctx["use_avail_actions"], ctx["config"], n_eval_envs=8, eval_steps=32
        )
        ho_fn = make_heldout_old_rollout_fn(
            ctx["env"],
            ctx["actor_network"],
            ctx["critic_network"],
            ctx["use_avail_actions"],
            ctx["config"],
            n_eval_envs=8,
            eval_steps=32,
        )
        d_seed, e_seed = derive_stream_seeds(123, 0, 7, u_step)
        assert d_seed != e_seed
        kb_r, kb_e, kb_a, _ = split_eval_keys(d_seed)
        kc_r, kc_e, kc_a, _ = split_eval_keys(e_seed)
        r_b, d_b, _, _, _ = ho_fn(aux["old_actor_params"], aux["old_critic_params"], kb_r, kb_e, kb_a)
        r_c, d_c = ev_fn(aux["old_actor_params"], kc_r, kc_e, kc_a)
        # Stream B and Stream C must NOT share rollout trajectories/noise
        assert np.max(np.abs(np.asarray(r_b) - np.asarray(r_c))) > 1e-6 or np.any(np.asarray(d_b) != np.asarray(d_c))
        # Within Stream C, CRN identical policies have exactly zero paired return diff
        ev_self = evaluate_checkpoint_pair(ev_fn, aux["old_actor_params"], aux["old_actor_params"], eval_seed=e_seed, gamma=0.99)
        assert ev_self["diff_step_return"] == 0.0
        stream_checked.append(True)

    run_mappo_instrumented(cfg, jax.random.PRNGKey(7), diag_updates=[0], on_update_snapshot=_hook)
    assert stream_checked == [True]

    # End-to-end passive runner + analysis check: zero legacy decomp_* overclaim columns remain
    exp_dir = tmp_path / "exp_pr41"
    run_passive_mappo_experiment(
        {
            "seed": 11,
            "eval_envs": 8,
            "eval_steps": 32,
            "require_complete_episodes": True,
            "runs": [
                {
                    "run_id": "mpe_gap_check",
                    "regime": "nominal",
                    "seeds": [0, 1],
                    "diag_updates": [0],
                    "mappo": {
                        "ENV_NAME": "MPE_simple_spread_v3",
                        "NUM_ENVS": 4,
                        "NUM_STEPS": 32,
                        "TOTAL_TIMESTEPS": 128,
                        "FC_DIM_SIZE": 16,
                        "GRU_HIDDEN_DIM": 16,
                        "UPDATE_EPOCHS": 2,
                        "NUM_MINIBATCHES": 2,
                        "LR": 0.005,
                    },
                }
            ],
        },
        exp_dir,
    )
    with (exp_dir / "checkpoints.csv").open(newline="") as f:
        ckpt_rows = list(csv.DictReader(f))
    assert len(ckpt_rows) == 4
    for r in ckpt_rows:
        assert int(r["diag_seed"]) != int(r["eval_seed"])
        for col in (
            "train_heldout_surrogate_gap_g1",
            "train_heldout_surrogate_gap_g2",
            "gae_mc_surrogate_gap_g1",
            "gae_mc_surrogate_gap_g2",
            "return_surrogate_residual_g2",
            "return_surrogate_residual_jis",
        ):
            assert col in r and np.isfinite(float(r[col]))
        for legacy in ("decomp_overfit_g1", "decomp_critic_bias_g1", "decomp_state_shift_vs_mc_g2"):
            assert legacy not in r

    an_dir = tmp_path / "an_pr41"
    an_out = analyze_passive_mappo(exp_dir, an_dir, n_boot=20, refit_boot=10, seed=0)
    rep_txt = (an_dir / "mappo_report.md").read_text()
    assert "Non-Causal Diagnostic" in rep_txt
    assert "Mean Overfit" not in rep_txt
    assert "RMS Critic Bias" not in rep_txt
    assert "RMS State Shift" not in rep_txt
    assert an_out["decomposition"]
    assert "mean_train_heldout_gap_g1" in an_out["decomposition"][0]
    assert "rms_gae_mc_gap_g2" in an_out["decomposition"][0]
    assert "rms_return_surrogate_residual_g2" in an_out["decomposition"][0]


def test_episode_segment_crossfit_fold_isolation():
    rng = np.random.default_rng(314)
    g1_te = rng.normal(0.05, 0.2, size=(16, 4))
    pair_te = rng.normal(0.02, 0.1, size=(16, 4))
    gd_te = np.zeros((16, 4), dtype=bool)
    gd_te[3::4, :] = True

    x_a0, y_a0, x_b0, y_b0 = episode_segment_crossfit_folds(g1_te, pair_te, gd_te)
    mom_a0 = batch_moments(x_a0, y_a0)
    mom_b0 = batch_moments(x_b0, y_b0)
    mom_all0 = batch_moments(np.concatenate([x_a0, x_b0]), np.concatenate([y_a0, y_b0]))
    cf0 = crossfit_from_split_moments(mom_a0, mom_b0, mom_all=mom_all0, mode="cf_full", cov_aware=True)
    lam_a0 = shrinkage_from_fold_moments(
        mom_a0.i2_hat, mom_a0.v2, mom_a0.c12, b_fold=mom_a0.batch_size, b_target=mom_a0.batch_size, cov_aware=True
    )

    # 1. Perturb fold B values AND episode cut points: fold A pseudo-values & self-fold lambda change by 0.0
    g1_pert = g1_te.copy()
    pair_pert = pair_te.copy()
    gd_pert = gd_te.copy()
    g1_pert[:, 2:] += 100.0
    pair_pert[:, 2:] = -50.0 * rng.normal(1.0, 2.0, size=(16, 2))
    gd_pert[:, 2:] = False
    gd_pert[5::6, 2:] = True

    x_a1, y_a1, _x_b1, _y_b1 = episode_segment_crossfit_folds(g1_pert, pair_pert, gd_pert)
    assert np.max(np.abs(x_a1 - x_a0)) == 0.0
    assert np.max(np.abs(y_a1 - y_a0)) == 0.0

    mom_a1 = batch_moments(x_a1, y_a1)
    lam_a1 = shrinkage_from_fold_moments(
        mom_a1.i2_hat, mom_a1.v2, mom_a1.c12, b_fold=mom_a1.batch_size, b_target=mom_a1.batch_size, cov_aware=True
    )
    assert lam_a1 == lam_a0

    # 2. Perturb fold B values with fixed episode cuts: cross-fitted lambda applied to B (fitted on A) is invariant
    x_a2, y_a2, x_b2, y_b2 = episode_segment_crossfit_folds(g1_pert, pair_pert, gd_te)
    mom_a2 = batch_moments(x_a2, y_a2)
    mom_b2 = batch_moments(x_b2, y_b2)
    mom_all2 = batch_moments(np.concatenate([x_a2, x_b2]), np.concatenate([y_a2, y_b2]))
    cf2 = crossfit_from_split_moments(mom_a2, mom_b2, mom_all=mom_all2, mode="cf_full", cov_aware=True)
    assert cf2.lam_on_b == cf0.lam_on_b

    # Meanwhile naive full-array pseudo-values without env split would leak fold B into fold A
    x_full0, _, _ = episode_segment_pseudo_values(g1_te, pair_te, gd_te)
    x_full1, _, _ = episode_segment_pseudo_values(g1_pert, pair_pert, gd_pert)
    assert x_full0.shape[0] != x_full1.shape[0] or np.max(np.abs(x_full1[:4] - x_full0[:4])) > 1.0
