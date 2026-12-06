"""Tests for PR #5 passive research amendments (Sections A through I)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from ia_mappo.multistep_mdp import evaluate_policy_exact, make_cooperative_mdp
from ia_mappo.pr5_covariance import (
    compare_shared_vs_independent_actors,
    team_size_variance_scaling,
    verify_shared_reward_covariance_enumeration,
)
from ia_mappo.pr5_diagnostics import (
    assert_identical_advantage_scaling,
    categorical_kl_and_chi2_exact,
    evaluate_population_surrogate_ceiling,
    sample_ratio_diagnostics,
)
from ia_mappo.pr5_optimism import (
    evaluate_zero_holdout_correction,
    matrix_free_optimism_hat,
    simulate_optimizer_optimism_scaling,
    theoretical_first_step_adam_optimism,
    theoretical_fixed_precond_optimism,
)
from ia_mappo.pr5_selection import (
    cluster_weighted_mean_se,
    run_equal_budget_passive_comparison,
    run_pr5_amendments_suite,
    select_max_cum_val,
    select_max_ucb_val,
    select_paired_incumbent,
    simultaneous_cluster_bootstrap_bands,
)


def test_section_a_ceiling_and_four_way_decomposition():
    rng = np.random.default_rng(11)
    mdp = make_cooperative_mdp(
        n_agents=3, n_states=3, horizon=3, gamma=0.95,
        transition_dependence=0.25, reward_coupling=0.25, triple_coupling=0.0,
        rng=rng, transition_mode="directional_chain",
    )
    p0 = np.full((mdp.n_states, mdp.n_agents), 0.5)
    p1 = np.clip(p0 + rng.normal(0.0, 0.1, size=p0.shape), 0.1, 0.9)
    eval0 = evaluate_policy_exact(mdp, p0)
    v_fr = eval0.v + rng.normal(0.0, 0.2, size=eval0.v.shape)

    # Tiny synthetic batch
    states = rng.integers(0, mdp.n_states, size=(16, mdp.horizon))
    actions = rng.integers(0, 2, size=(16, mdp.horizon, mdp.n_agents))
    adv = rng.normal(0.0, 0.5, size=(16, mdp.horizon))
    ceil = evaluate_population_surrogate_ceiling(
        mdp, p0, [p0, p1], v_frozen=v_fr, train_trajs=(states, actions, adv), val_trajs=(states, actions, adv)
    )
    for row in ceil.rows:
        sum_parts = (
            row["finite_sample_optimism"]
            + row["advantage_approx_error"]
            + row["joint_surrogate_error"]
            + row["state_visitation_shift"]
        )
        assert math.isclose(sum_parts, row["total_train_error"], abs_tol=1e-12)
    assert ceil.selections["delta_j"] in (0, 1)


def test_section_b_kl_chi2_support_and_adv_scaling():
    p = np.array([[0.8, 0.2], [1.0, 0.0]])
    q = np.array([[0.5, 0.5], [0.7, 0.3]])
    res = categorical_kl_and_chi2_exact(p, q)
    assert res["q_pos_p_zero"] == 1.0
    assert res["kl_p_q"] > 0.0 and res["kl_q_p"] > 0.0 and res["chi2_q_p"] > 0.0

    # Sample-based formula check
    r = np.array([1.2, 0.8, 1.5, 0.5])
    sr = sample_ratio_diagnostics(r, clip_eps=0.2)
    assert sr["forward_kl_p_q"] > 0.0 and sr["reverse_kl_q_p"] > 0.0
    assert math.isclose(sr["clip_fraction"], 0.5, rel_tol=1e-12)

    with pytest.raises(ValueError, match="identical scaling"):
        assert_identical_advantage_scaling(np.ones(4), np.ones(4), (0.0, 1.0), (0.0, 2.0))


@pytest.mark.parametrize("unit_var", [False, True])
def test_section_c_shared_reward_covariance_theorem_and_law_of_total_cov(unit_var: bool):
    for reg in ("aligned", "opposing", "zero_individual", "zero_team_nonzero_individual", "action_independent_noise"):
        res = verify_shared_reward_covariance_enumeration(
            regime=reg, n_agents=3, n_actions=2, n_states=1, unit_var_norm=unit_var, seed=5
        )
        assert res["outer_identity_max_err"] < 1e-12
        assert res["law_of_total_cov_residual"] < 1e-12
        if reg == "opposing":
            assert res["has_negative_off_diag"] is True

    for reg in ("random_initial_states", "coupled_rewards", "action_dependent_transitions"):
        res = verify_shared_reward_covariance_enumeration(
            regime=reg, n_agents=2, n_actions=2, n_states=3, unit_var_norm=unit_var, seed=9
        )
        assert res["law_of_total_cov_residual"] < 1e-12

    scaling = team_size_variance_scaling((2, 4, 6))
    zero_rows = [r for r in scaling if r["regime"] == "zero_individual"]
    assert all(r["sum_grad_var_trace"] < 1e-12 for r in zero_rows)


def test_section_d_shared_vs_independent_block_diagonal():
    ind = compare_shared_vs_independent_actors(n_agents=4, regime="aligned", objective_norm="mean", seed=3)
    assert ind["ind_off_diag_block_contribution"] < 1e-12
    assert ind["shared_cross_cov_trace"] > 0.0


def test_section_e_optimizer_optimism_scaling_exact_identities():
    out = simulate_optimizer_optimism_scaling(batch_sizes=(32, 128, 512), dim=12, eta=0.02, snr_regime="low", n_trials=400, seed=7)
    for r in out["rows"]:
        if np.isfinite(r["theory_optimism"]):
            assert abs(r["emp_optimism"] - r["theory_optimism"]) <= 4.0 * r["emp_optimism_se"] + 1e-5
    # SGD decays ~ B^-1, step-1 zero-moment Adam decays ~ B^-0.5
    assert 0.85 <= out["exponents"]["sgd"]["exponent_alpha"] <= 1.15
    assert 0.35 <= out["exponents"]["adam_first_step"]["exponent_alpha"] <= 0.65

    # Direct formula checks
    assert math.isclose(theoretical_fixed_precond_optimism(0.1, np.array([2.0, 3.0]), np.array([1.0, 4.0]), 10), 0.14)
    assert math.isclose(theoretical_first_step_adam_optimism(0.1, np.array([1.0, 1.0]), 50), 0.2 * math.sqrt(2.0 / (math.pi * 50)))


def test_section_f_matrix_free_oc_and_unbiasedness():
    rng = np.random.default_rng(13)
    cg = rng.normal(0.1, 0.8, size=(20, 10))
    eta = 0.05
    p_diag = rng.uniform(0.5, 1.5, size=10)
    centered = cg - cg.mean(axis=0)
    sigma_hat = (centered.T @ centered) / 19.0
    dense_i = eta * float(np.trace(sigma_hat)) / 20.0
    dense_p = eta * float(np.trace(np.diag(p_diag) @ sigma_hat)) / 20.0

    assert math.isclose(matrix_free_optimism_hat(cg, eta), dense_i, rel_tol=1e-12)
    assert math.isclose(matrix_free_optimism_hat(cg, eta, p_diag=p_diag), dense_p, rel_tol=1e-12)
    assert math.isclose(matrix_free_optimism_hat(cg, eta, p_apply=lambda v: p_diag * v), dense_p, rel_tol=1e-12)
    proj = matrix_free_optimism_hat(cg, eta, p_diag=p_diag, n_proj=200, rng=np.random.default_rng(99))
    assert abs(proj - dense_p) < 0.2 * dense_p

    oc = evaluate_zero_holdout_correction(n_clusters=64, dim=12, n_candidates=150, seed=17)
    assert abs(oc["oc_hat_mean_bias"]) < 0.05 * oc["true_mean_optimism"]
    assert oc["rmse_vs_pop"]["analytical_oc"] < oc["rmse_vs_pop"]["uncorrected"]


def test_section_g_h_i_selectors_equal_budget_and_suite(tmp_path: Path):
    # Unequal cluster weights & <2 cluster edge case
    m1, se1 = cluster_weighted_mean_se(np.array([1.0]), np.array([5.0]))
    assert m1 == 1.0 and se1 == float("inf")

    val_scores = np.array([
        [0.0, 0.0, 0.0, 0.0],       # k=0 fallback
        [0.5, 0.6, 0.4, 0.5],       # k=1 strong improvement
        [0.8, -0.5, 0.9, -0.6],     # k=2 noisy high mean
        [1.5, 1.5, 1.5, 1.5],       # k=3 inadmissible (exceeds KL safeguard)
    ])
    adm = [True, True, True, False]
    assert select_max_cum_val(val_scores, adm) == 1
    assert select_max_ucb_val(val_scores, adm, c=1.0) == 1
    assert select_paired_incumbent(val_scores, adm, c=0.5) == 1
    assert select_paired_incumbent(val_scores[:, :1], adm, c=0.5) == 0  # <2 clusters falls back safely

    bands = simultaneous_cluster_bootstrap_bands(val_scores, n_boot=100, seed=0)
    assert bands["crit_t"] > 0.0 and bands["lo"].shape == (4,)

    eb = run_equal_budget_passive_comparison(n_seeds=3, total_trajs=24, n_epochs=3, seed=5)
    assert set(eb["summary"].keys()) == {"standard_mappo", "reduced_data_mappo", "ga_mappo_holdout", "oc_mappo", "cv_refit_mappo"}

    suite = run_pr5_amendments_suite(tmp_path / "pr5_out", seed=0)
    assert Path(suite["report_path"]).is_file()
    assert (tmp_path / "pr5_out" / "pr5_summary.json").is_file()
