"""Imperfect-critic advantages, same-batch candidates and the destructive-interference stratum (PR #4.2 Experiment F)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ia_mappo.multistep_budget import (
    ADV_NAMES,
    DI_FLOOR_FRACTION,
    PRESETS,
    SAME_BATCH_STEPS,
    advantage_rms,
    batch_surrogate_gradient,
    find_destructive_candidates,
    gae_advantages,
    perturbed_value_function,
    run_error_budget,
    same_batch_candidate,
    summarize_error_budget,
)
from ia_mappo.multistep_mdp import evaluate_policy_exact, exact_policy_gradient, make_cooperative_mdp, mdp_policy_kl
from ia_mappo.multistep_temporal import (
    batch_estimates,
    per_trajectory_statistics,
    ratio_tables,
    sample_old_trajectories,
    second_order_decomposition,
    trajectory_advantages,
)


def _setup(seed: int, *, horizon: int = 6, coupling: float = 1.0, n_agents: int = 3, n_states: int = 4):
    rng = np.random.default_rng(seed)
    mdp = make_cooperative_mdp(n_agents, n_states, horizon, 0.95, 0.6, coupling, 0.0, rng)
    p_old = rng.uniform(0.25, 0.75, size=(n_states, n_agents))
    return rng, mdp, p_old, evaluate_policy_exact(mdp, p_old)


def test_gae_limits_match_monte_carlo_and_stay_unbiased_with_exact_values():
    rng, mdp, p_old, eo = _setup(1)
    states, actions = sample_old_trajectories(mdp, p_old, 150_000, rng)
    mc = trajectory_advantages(mdp, eo, states, actions, "mc")
    exact = trajectory_advantages(mdp, eo, states, actions, "exact")
    # lambda = 1 with the exact value function is the Monte Carlo advantage
    np.testing.assert_allclose(gae_advantages(mdp, eo.v, states, actions, 1.0), mc, atol=1e-12)

    p_new = 1.0 / (1.0 + np.exp(-(np.log(p_old / (1 - p_old)) + 0.2 * rng.normal(size=p_old.shape))))
    dec = second_order_decomposition(mdp, p_old, p_new, eval_old=eo)
    tables = ratio_tables(mdp, p_old, p_new)
    for lam in (0.0, 0.95):
        adv = gae_advantages(mdp, eo.v, states, actions, lam)
        stats = per_trajectory_statistics(mdp, eo, tables, states, actions, adv)
        for name, target in (("g1", dec["g1_norm"]), ("i2", dec["i2_norm"]), ("t2", dec["t2_norm"])):
            se = float(np.std(stats[name], ddof=1) / np.sqrt(stats[name].size))
            assert abs(float(np.mean(stats[name])) - target) < 4.5 * se, (lam, name)
    # One-step TD with exact values is closer to the exact advantage than Monte Carlo is
    td = gae_advantages(mdp, eo.v, states, actions, 0.0)
    assert np.corrcoef(td.ravel(), exact.ravel())[0, 1] > np.corrcoef(mc.ravel(), exact.ravel())[0, 1]


def test_value_error_is_systematic_and_biases_the_first_order_estimand():
    rng, mdp, p_old, eo = _setup(2)
    noise = rng.normal(size=(mdp.horizon, mdp.n_states))
    v_hat = perturbed_value_function(eo, 2.0 * advantage_rms(mdp, eo, p_old), noise)
    assert np.all(v_hat[-1] == 0.0) and not np.allclose(v_hat[:-1], eo.v[:-1])
    states, actions = sample_old_trajectories(mdp, p_old, 150_000, rng)
    p_new = 1.0 / (1.0 + np.exp(-(np.log(p_old / (1 - p_old)) + 0.3 * rng.normal(size=p_old.shape))))
    dec = second_order_decomposition(mdp, p_old, p_new, eval_old=eo)
    stats = per_trajectory_statistics(
        mdp, eo, ratio_tables(mdp, p_old, p_new), states, actions, gae_advantages(mdp, v_hat, states, actions, 0.0)
    )
    se = float(np.std(stats["g1"], ddof=1) / np.sqrt(stats["g1"].size))
    assert abs(float(np.mean(stats["g1"])) - dec["g1_norm"]) > 6.0 * se


def test_batch_gradient_matches_exact_gradient_and_candidates_hit_target_kl():
    rng, mdp, p_old, eo = _setup(3)
    states, actions = sample_old_trajectories(mdp, p_old, 200_000, rng)
    adv = trajectory_advantages(mdp, eo, states, actions, "exact")
    grad = batch_surrogate_gradient(mdp, eo, p_old, p_old, states, actions, adv)
    exact = exact_policy_gradient(mdp, eo, p_old) * p_old * (1.0 - p_old) / eo.z_norm
    assert np.corrcoef(grad.ravel(), exact.ravel())[0, 1] > 0.995
    np.testing.assert_allclose(grad, exact, atol=4e-3)
    for steps in SAME_BATCH_STEPS:
        p_new = same_batch_candidate(mdp, eo, p_old, states[:64], actions[:64], adv[:64], 0.05, steps)
        assert abs(mdp_policy_kl(eo.d, p_old, p_new) - 0.05) < 1e-6


def test_in_sample_first_order_estimate_is_optimistic_for_same_batch_candidates():
    rng, mdp, p_old, eo = _setup(4, n_agents=5, n_states=16, horizon=8)
    bsz, gaps_in, gaps_out = 16, [], []
    sa, aa = sample_old_trajectories(mdp, p_old, bsz * 300, rng)
    sb, ab = sample_old_trajectories(mdp, p_old, bsz * 300, rng)
    adv_a = trajectory_advantages(mdp, eo, sa, aa, "mc")
    adv_b = trajectory_advantages(mdp, eo, sb, ab, "mc")
    for c in range(300):
        sl = slice(c * bsz, (c + 1) * bsz)
        p_new = same_batch_candidate(mdp, eo, p_old, sa[sl], aa[sl], adv_a[sl], 0.05, 1)
        dec = second_order_decomposition(mdp, p_old, p_new, eval_old=eo)
        tab = ratio_tables(mdp, p_old, p_new)
        est_in, _ = batch_estimates(per_trajectory_statistics(mdp, eo, tab, sa[sl], aa[sl], adv_a[sl]), bsz, 1)
        est_out, _ = batch_estimates(per_trajectory_statistics(mdp, eo, tab, sb[sl], ab[sl], adv_b[sl]), bsz, 1)
        gaps_in.append(est_in[0, 0] - dec["delta_j_norm"])
        gaps_out.append(est_out[0, 0] - dec["delta_j_norm"])
    gi, go = np.asarray(gaps_in), np.asarray(gaps_out)
    assert np.mean(gi) > 5.0 * np.std(gi, ddof=1) / np.sqrt(gi.size)
    assert np.mean(gi) > np.mean(go) + 3.0 * np.std(gi - go, ddof=1) / np.sqrt(gi.size)


def test_destructive_candidates_satisfy_sign_and_floor_on_exact_quantities():
    found_any = False
    for seed in range(6):
        rng, mdp, p_old, eo = _setup(10 + seed)
        found, info = find_destructive_candidates(mdp, eo, p_old, 0.3, rng, n_try=60, n_keep=2)
        assert info["di_n_qualified"] <= info["di_n_sign_only"] <= info["di_n_try"]
        assert len(found) == min(2, int(info["di_n_qualified"]))
        for _p_new, dec in found:
            found_any = True
            assert dec["g1_norm"] > 0.0 > dec["delta_j_norm"]
            assert abs(dec["team_kl"] - 0.3) < 1e-6
        if len(found) == 2:
            assert found[0][1]["delta_j_norm"] <= found[1][1]["delta_j_norm"]
    assert found_any and 0.0 < DI_FLOOR_FRACTION < 1.0


def test_error_budget_sweep_and_report(tmp_path: Path):
    cfg = PRESETS["smoke"]
    run_dir = tmp_path / "run"
    for seed in (0, 1):
        meta = run_error_budget(run_dir / f"seed_{seed}", seed=seed, config=cfg)
        assert meta["n_rows"] > 0
    a = np.load(run_dir / "seed_0" / "trials.npz")
    again = run_error_budget(tmp_path / "repeat", seed=0, config=cfg)
    b = np.load(tmp_path / "repeat" / "trials.npz")
    np.testing.assert_array_equal(a["sse_g1"], b["sse_g1"])
    assert again["n_rows"] == a["seed"].size
    assert set(np.unique(a["adv_kind"])) == set(ADV_NAMES)
    assert {"in_sample", "held_out", "fresh"} == set(np.unique(a["eval_mode"]))
    same = a["arm"] == "same_batch"
    # Each same-batch row pools one estimate per candidate; independent rows pool many batches per candidate
    np.testing.assert_array_equal(a["n"][same], a["n_cand"][same])
    assert np.all(a["n"][~same] > a["n_cand"][~same])
    # Monte Carlo and exact advantages correlate perfectly with themselves
    assert np.allclose(a["adv_corr_exact"][a["adv_kind"] == "exact"], 1.0)
    assert np.allclose(a["adv_corr_mc"][a["adv_kind"] == "mc"], 1.0)

    res = summarize_error_budget(run_dir, tmp_path / "analysis", n_boot=40)
    assert res["n_seeds"] == 2 and (tmp_path / "analysis" / "budget_summary.csv").exists()
    report = Path(res["report_path"]).read_text()
    for heading in ("## 1. Critic quality", "## 2. Same-batch candidates", "## 3. Destructive interference"):
        assert heading in report
    for row in res["summary"]:
        assert row["rel_g1"] == 0.0 and row["rmse_g1"] > 0.0

    with pytest.raises(ValueError, match="Seed completeness check failed"):
        summarize_error_budget(run_dir, tmp_path / "analysis_incomplete", n_boot=10, expected_seeds=4)
