"""Exact dynamic programming and multi-step error decomposition tests (PR #4.1 Experiment A)."""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np

from ia_mappo.games import make_game
from ia_mappo.multistep_mdp import (
    CooperativeMDP,
    decompose_multistep_update,
    enumerate_binary_actions,
    evaluate_policy_exact,
    exact_policy_gradient,
    make_cooperative_mdp,
    match_mdp_kl,
    run_multistep_experiment_a,
)


def test_exact_multistep_pdl_and_occupancy_identity():
    rng = np.random.default_rng(123)
    for tau in (0.0, 0.4, 1.0):
        for h, gamma in ((1, 1.0), (4, 0.95), (6, 0.9)):
            mdp = make_cooperative_mdp(
                n_agents=3,
                n_states=4,
                horizon=h,
                gamma=gamma,
                transition_dependence=tau,
                reward_coupling=1.2,
                triple_coupling=0.6,
                rng=rng,
            )
            p_old = rng.uniform(0.15, 0.85, size=(4, 3))
            p_new = rng.uniform(0.15, 0.85, size=(4, 3))
            ev_o = evaluate_policy_exact(mdp, p_old)

            # Occupancy-weighted immediate reward must equal exact DP value J(p_old)
            from ia_mappo.multistep_mdp import joint_action_probs

            pi_o = joint_action_probs(p_old, mdp.action_bits)
            j_from_d = float(np.sum(ev_o.d * (pi_o @ mdp.rewards.T if False else np.sum(pi_o * mdp.rewards, axis=-1)[None, :])))
            assert math.isclose(ev_o.j, j_from_d, abs_tol=1e-12)

            dec = decompose_multistep_update(mdp, p_old, p_new, eval_old=ev_o)
            assert abs(dec["identity_residual"]) < 1e-12
            assert math.isclose(dec["g_star"], dec["g1"] + dec["i2"] + dec["r3"], abs_tol=1e-12)
            assert math.isclose(dec["delta_j"], dec["g1"] + dec["i2"] + dec["r3"] + dec["e_shift"], abs_tol=1e-12)
            if tau == 0.0 or h == 1:
                assert abs(dec["e_shift"]) < 1e-12


def test_exact_single_step_game_equivalence_and_gradient():
    rng = np.random.default_rng(77)
    game = make_game(3, "chain", coupling=1.0, triple=0.5, rng=rng)
    bits = enumerate_binary_actions(3)
    rew = game.reward(bits)[None, :]  # (1, 8)
    mdp = CooperativeMDP(
        n_agents=3,
        n_states=1,
        horizon=1,
        gamma=1.0,
        rho0=np.array([1.0]),
        rewards=rew,
        transitions=np.ones((1, 8, 1)),
        action_bits=bits,
        transition_dependence=0.0,
        reward_coupling=1.0,
        triple_coupling=0.5,
    )
    p_old = np.array([[0.25, 0.55, 0.75]])
    p_new = np.array([[0.45, 0.35, 0.65]])
    dec = decompose_multistep_update(mdp, p_old, p_new)
    ex = game.exact_orders(p_old[0], p_new[0])
    assert math.isclose(dec["j_old"], game.expected(p_old[0]), abs_tol=1e-12)
    assert math.isclose(dec["g1"], float(ex[1]), abs_tol=1e-12)
    assert math.isclose(dec["i2"], float(ex[2]), abs_tol=1e-12)
    assert math.isclose(dec["r3"], float(ex[3]), abs_tol=1e-12)

    # Check finite-difference policy gradient on multi-step transition-coupled MDP
    mdp_ms = make_cooperative_mdp(3, 3, horizon=4, gamma=0.95, transition_dependence=0.7, reward_coupling=1.0, triple_coupling=0.0, rng=rng)
    p0 = rng.uniform(0.2, 0.8, size=(3, 3))
    ev0 = evaluate_policy_exact(mdp_ms, p0)
    grad = exact_policy_gradient(mdp_ms, ev0, p0)
    eps = 1e-6
    for s in range(3):
        for i in range(3):
            pp = p0.copy()
            pm = p0.copy()
            pp[s, i] += eps
            pm[s, i] -= eps
            fd = (evaluate_policy_exact(mdp_ms, pp).j - evaluate_policy_exact(mdp_ms, pm).j) / (2 * eps)
            assert math.isclose(grad[s, i], fd, abs_tol=1e-7)


def test_multistep_kl_matching_and_runner(tmp_path: Path):
    rng = np.random.default_rng(5)
    mdp = make_cooperative_mdp(3, 3, 3, 0.95, 0.5, 1.0, 0.0, rng)
    p0 = rng.uniform(0.2, 0.8, size=(3, 3))
    ev0 = evaluate_policy_exact(mdp, p0)
    p_new = match_mdp_kl(ev0.d, p0, rng.normal(size=p0.shape), target_kl=0.12)
    dec = decompose_multistep_update(mdp, p0, p_new, eval_old=ev0)
    assert math.isclose(dec["team_kl"], 0.12, abs_tol=1e-6)

    res = run_multistep_experiment_a(
        tmp_path / "exp_a",
        seed=0,
        n_mdps_per_cell=2,
        horizons=(1, 4),
        taus=(0.0, 1.0),
        couplings=(0.0, 1.5),
        kls=(0.05, 0.2),
    )
    assert (tmp_path / "exp_a" / "multistep_trials.csv").is_file()
    assert (tmp_path / "exp_a" / "multistep_summary.csv").is_file()
    assert (tmp_path / "exp_a" / "multistep_report.md").is_file()
    assert res["n_trials"] == 2 * 2 * 2 * 2 * 2 * 2 * 2  # modes * h * tau * cpl * mdps * dirs * kls = 128
