"""Unit and integration tests for PR #4 passive JaxMARL MAPPO instrumentation."""
from __future__ import annotations

from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import pytest

jaxmarl = pytest.importorskip("jaxmarl")

from ia_mappo.analysis import analyze_passive_mappo
from ia_mappo.estimators import ratio_terms
from ia_mappo.games import Game, make_game
from ia_mappo.moments import bernoulli_chi_squared
from ia_mappo.mappo import (
    CooperativeMatrixEnv,
    categorical_kl_and_chi2,
    compute_candidate_passive_diagnostics,
    compute_shared_team_gae,
    compute_shared_team_mc_advantages,
    default_mpe_config,
    episode_segment_pseudo_values,
    evaluate_checkpoint_pair,
    make_crn_evaluator,
    make_heldout_old_rollout_fn,
    prepare_mappo_env,
    run_mappo_instrumented,
    run_passive_mappo_experiment,
    run_upstream_scan_baseline,
    split_eval_keys,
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
