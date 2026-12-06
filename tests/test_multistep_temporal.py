"""Cross-time second-order term T2: exact order, unbiased sampling, and sweep plumbing (PR #4.2 Experiment E)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ia_mappo.multistep_mdp import evaluate_policy_exact, make_cooperative_mdp
from ia_mappo.multistep_temporal import (
    ADV_KINDS,
    ESTIMATORS,
    LAMBDA_NAMES,
    PRESETS,
    T2_DECAYS,
    batch_estimates,
    exact_temporal_pair_term,
    per_trajectory_statistics,
    ratio_tables,
    run_exact_temporal_check,
    run_temporal_finite_sample,
    sample_old_trajectories,
    second_order_decomposition,
    summarize_temporal_runs,
    trajectory_advantages,
)


def _mdp(rng, *, horizon=6, tau=0.7, coupling=0.8, mode="random_softmax", n_agents=3, n_states=4):
    return make_cooperative_mdp(n_agents, n_states, horizon, 0.95, tau, coupling, 0.0, rng, transition_mode=mode)


def _ray(p_old: np.ndarray, direction: np.ndarray, alpha: float) -> np.ndarray:
    logit = np.log(p_old / (1.0 - p_old)) + alpha * direction
    return 1.0 / (1.0 + np.exp(-logit))


def test_full_second_order_surrogate_has_third_order_residual():
    rng = np.random.default_rng(7)
    ratios = []
    for mode in ("random_softmax", "directional_chain"):
        for _ in range(4):
            mdp = _mdp(rng, mode=mode)
            p_old = rng.uniform(0.2, 0.8, size=(4, 3))
            eo = evaluate_policy_exact(mdp, p_old)
            direction = rng.normal(size=p_old.shape)
            resid = []
            for alpha in (0.04, 0.02):
                dec = second_order_decomposition(mdp, p_old, _ray(p_old, direction, alpha), eval_old=eo)
                resid.append(dec["delta_j_norm"] - dec["g2t_norm"])
                # Dropping either pair term leaves a second-order error that dominates the full residual
                assert abs(resid[-1]) < 0.2 * abs(dec["delta_j_norm"] - dec["g1_norm"])
            ratios.append(resid[0] / resid[1])
    # Halving the step divides a third-order residual by ~8 (a second-order one would give ~4)
    assert 6.5 < float(np.median(ratios)) < 9.5


def test_temporal_pair_term_vanishes_without_future_state_dependence():
    rng = np.random.default_rng(11)
    p_old = rng.uniform(0.2, 0.8, size=(4, 3))
    p_new = rng.uniform(0.2, 0.8, size=(4, 3))
    single_step = _mdp(rng, horizon=1)
    assert exact_temporal_pair_term(single_step, p_old, p_new) == 0.0
    no_steering = _mdp(rng, horizon=6, tau=0.0)
    dec = second_order_decomposition(no_steering, p_old, p_new)
    assert abs(dec["t2_norm"]) < 1e-14
    assert abs(dec["e_shift_norm"]) < 1e-14


def test_trajectory_estimators_are_unbiased_for_exact_terms():
    rng = np.random.default_rng(3)
    mdp = _mdp(rng, horizon=5)
    p_old = rng.uniform(0.25, 0.75, size=(4, 3))
    eo = evaluate_policy_exact(mdp, p_old)
    p_new = _ray(p_old, rng.normal(size=p_old.shape), 0.25)
    dec = second_order_decomposition(mdp, p_old, p_new, eval_old=eo)
    tables = ratio_tables(mdp, p_old, p_new)
    states, actions = sample_old_trajectories(mdp, p_old, 200_000, rng)
    targets = {"g1": dec["g1_norm"], "i2": dec["i2_norm"], "pdis": dec["delta_j_norm"]}
    targets.update({f"t2{suffix}": dec[f"t2{suffix}_norm"] for suffix, _ in T2_DECAYS})
    # Decay shortens the lookback, so the decayed terms are distinct estimands, not copies of T2
    assert abs(dec["t2_d50_norm"]) < abs(dec["t2_d90_norm"]) < abs(dec["t2_norm"])
    for adv_kind in ADV_KINDS:
        adv = trajectory_advantages(mdp, eo, states, actions, adv_kind)
        stats = per_trajectory_statistics(mdp, eo, tables, states, actions, adv)
        for name, target in targets.items():
            se = float(np.std(stats[name], ddof=1) / np.sqrt(stats[name].size))
            assert abs(float(np.mean(stats[name])) - target) < 4.5 * se, (adv_kind, name)
    # The T2 summand must carry real signal here, not be trivially zero
    assert abs(dec["t2_norm"]) > 1e-4


def test_batch_estimates_identities_and_shrinkage_bounds():
    rng = np.random.default_rng(5)
    stats = {k: rng.normal(size=1024) for k in ("g1", "i2", "t2", "t2_d90", "t2_d50", "pdis")}
    est, lam_arr = batch_estimates(stats, batch_size=64, max_chunks=8)
    assert est.shape == (len(ESTIMATORS), 8) and lam_arr.shape == (len(LAMBDA_NAMES), 8)
    row = {name: est[i] for i, name in enumerate(ESTIMATORS)}
    lam_named = {name: lam_arr[i] for i, name in enumerate(LAMBDA_NAMES)}
    lam = [lam_named["lam_i2"], lam_named["lam_s2"], lam_named["lam_t2"]]
    np.testing.assert_allclose(row["g1"][0], np.mean(stats["g1"][:64]))
    np.testing.assert_allclose(row["g2t"], row["g1"] + (row["g2"] - row["g1"]) + (row["g1t"] - row["g1"]))
    np.testing.assert_allclose(row["cov_i2"], row["g1"] + lam[0] * (row["g2"] - row["g1"]))
    np.testing.assert_allclose(row["cov_s2"], row["g1"] + lam[1] * (row["g2t"] - row["g1"]))
    np.testing.assert_allclose(row["cov_sep"], row["g1"] + lam[0] * (row["g2"] - row["g1"]) + lam[2] * (row["g1t"] - row["g1"]))
    np.testing.assert_allclose(row["g2t_d50"][0], np.mean((stats["g1"] + stats["i2"] + stats["t2_d50"])[:64]))
    np.testing.assert_allclose(row["cov_s2_d90"], row["g1"] + lam_named["lam_s2_d90"] * (row["g2t_d90"] - row["g1"]))
    assert np.all((lam_arr >= 0.0) & (lam_arr <= 1.0))


def test_exact_check_and_finite_sample_sweep_write_outputs(tmp_path: Path):
    exact = run_exact_temporal_check(tmp_path / "exact", seeds=(0, 1), n_mdps_per_cell=2, horizons=(4,), kls=(0.05,))
    assert Path(exact["report_path"]).exists()
    for row in exact["rows"]:
        assert row["max_identity_residual"] < 1e-12
        assert row["rmse_g2t"] < row["rmse_g1"]

    cfg = PRESETS["smoke"]
    run_dir = tmp_path / "run"
    for seed in (0, 1):
        meta = run_temporal_finite_sample(run_dir / f"seed_{seed}", seed=seed, config=cfg)
        expected = (
            len(cfg.sizes) * len(cfg.transition_modes) * len(cfg.horizons) * len(cfg.taus) * len(cfg.couplings)
            * cfg.n_mdps_per_cell * 2 * len(cfg.kls) * len(ADV_KINDS) * len(cfg.batch_sizes)
        )
        assert meta["n_rows"] == expected
    again = run_temporal_finite_sample(tmp_path / "repeat", seed=0, config=cfg)
    a = np.load(run_dir / "seed_0" / "trials.npz")
    b = np.load(tmp_path / "repeat" / "trials.npz")
    np.testing.assert_array_equal(a["mse_g2t"], b["mse_g2t"])
    assert again["n_rows"] == meta["n_rows"]

    res = summarize_temporal_runs(run_dir, tmp_path / "analysis", n_boot=50)
    assert res["n_seeds"] == 2
    assert (tmp_path / "analysis" / "temporal_summary_pooled.csv").exists()
    report = Path(res["report_path"]).read_text()
    assert "Pre-specified question" in report and "cov_i2" in report
    for row in res["pooled"]:
        assert row["rel_g1"] == 0.0 and row["relc_cov_i2"] == 0.0
        assert abs((1.0 + row["relc_g2t"]) * (1.0 + row["rel_cov_i2"]) - (1.0 + row["rel_g2t"])) < 1e-9
        # Clusters are MDPs: seeds x modes x taus x MDPs per cell, one coupling value per reward class here
        assert row["n_clusters"] == 2 * len(cfg.transition_modes) * len(cfg.taus) * cfg.n_mdps_per_cell
        assert row["rel_g2t_lo"] <= row["rel_g2t_hi"]
        assert row["rmse_g1"] > 0.0

    with pytest.raises(ValueError, match="Seed completeness check failed"):
        summarize_temporal_runs(run_dir, tmp_path / "analysis_incomplete", n_boot=10, expected_seeds=4)

    # Mismatched code_version across seeds fails fast unless allow_mixed_meta=True
    import json
    cfg1 = run_dir / "seed_1" / "config.json"
    meta1 = json.loads(cfg1.read_text())
    meta1["code_version"] = "different_sha"
    cfg1.write_text(json.dumps(meta1))
    with pytest.raises(ValueError, match="Inconsistent code_version"):
        summarize_temporal_runs(run_dir, tmp_path / "analysis_mixed", n_boot=10)
