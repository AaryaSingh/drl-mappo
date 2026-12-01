from argparse import Namespace
import hashlib
import json
from pathlib import Path
import numpy as np
import pytest

from ia_mappo.analysis import (
    TrialTable,
    analyze_stratum,
    build_candidate_table,
    compute_analytical_checks,
    compute_matched_kl_utility,
    load_summary,
    load_trials,
    make_bootstrap_weights,
    run_analysis,
    verify_summary_consistency,
)
from ia_mappo.sweep import run as run_sweep, summarize, write_csv


def _make_trial_table(rows_spec: list[dict]) -> TrialTable:
    n = len(rows_spec)
    return TrialTable(
        agents=np.array([r.get("agents", 4) for r in rows_spec], dtype=np.int64),
        topology=np.array([r.get("topology", "chain") for r in rows_spec], dtype=object),
        coupling=np.array([r.get("coupling", 1.0) for r in rows_spec], dtype=np.float64),
        triple=np.array([r.get("triple", 0.0) for r in rows_spec], dtype=np.float64),
        kl_target=np.array([r.get("kl_target", 0.05) for r in rows_spec], dtype=np.float64),
        direction=np.array([r.get("direction", "random") for r in rows_spec], dtype=object),
        trial=np.array([r["trial"] for r in rows_spec], dtype=np.int64),
        replicate=np.array([r["replicate"] for r in rows_spec], dtype=np.int64),
        team_kl=np.array([r.get("team_kl", r.get("kl_target", 0.05)) for r in rows_spec], dtype=np.float64),
        true_gain=np.array([r["true_gain"] for r in rows_spec], dtype=np.float64),
        oracle_g1=np.array([r["oracle_g1"] for r in rows_spec], dtype=np.float64),
        oracle_pair=np.array([r["oracle_pair"] for r in rows_spec], dtype=np.float64),
        oracle_g2=np.array([r["oracle_g2"] for r in rows_spec], dtype=np.float64),
        oracle_remainder=np.array([r.get("oracle_remainder", 0.0) for r in rows_spec], dtype=np.float64),
        g1=np.array([r["g1"] for r in rows_spec], dtype=np.float64),
        g1_se=np.array([r.get("g1_se", 0.01) for r in rows_spec], dtype=np.float64),
        pair=np.array([r["pair"] for r in rows_spec], dtype=np.float64),
        pair_se=np.array([r.get("pair_se", 0.005) for r in rows_spec], dtype=np.float64),
        g2=np.array([r["g2"] for r in rows_spec], dtype=np.float64),
        g2_se=np.array([r.get("g2_se", 0.012) for r in rows_spec], dtype=np.float64),
        joint_is=np.array([r.get("joint_is", r["g2"]) for r in rows_spec], dtype=np.float64),
        joint_is_se=np.array([r.get("joint_is_se", 0.012) for r in rows_spec], dtype=np.float64),
    )


def test_cluster_bootstrap_respects_candidate_unit():
    # 20 candidates, 3 identical MC replicates each: effective sample size is 20, not 60.
    rng = np.random.default_rng(42)
    cand_errs = rng.normal(0.0, 0.1, size=20)
    specs = []
    for t in range(20):
        for rep in range(3):
            specs.append({
                "trial": t,
                "replicate": rep,
                "true_gain": 0.1,
                "oracle_g1": 0.1,
                "oracle_pair": 0.0,
                "oracle_g2": 0.1,
                "g1": 0.1 + cand_errs[t],
                "pair": 0.0,
                "g2": 0.1 + cand_errs[t],
            })
    trials = _make_trial_table(specs)
    cand = build_candidate_table(trials)
    weights = make_bootstrap_weights(cand.cell_ids, n_boot=1000, seed=7, stratify_by_cell=True)
    assert np.all(weights.sum(axis=1) == 20)

    # Resample-level mean error SD should match candidate-level SD / sqrt(20), not / sqrt(60).
    boot_means = (weights @ cand.sum_err["g1"]) / (weights @ cand.n_batches)
    expected_se = np.std(cand_errs, ddof=0) / np.sqrt(20)
    naive_se = np.std(cand_errs, ddof=0) / np.sqrt(60)
    assert np.std(boot_means) == pytest.approx(expected_se, rel=0.12)
    assert np.std(boot_means) > 1.4 * naive_se


def test_paired_metrics_and_mcnemar_exact():
    # 4 candidates x 2 replicates = 8 rows using exact binary floats.
    specs = [
        # Candidate 0 (harmful): g1 falsely accepts both, g2 rejects both
        {"trial": 0, "replicate": 0, "true_gain": -0.25, "oracle_g1": 0.125, "oracle_pair": -0.375, "oracle_g2": -0.25, "g1": 0.125, "pair": -0.375, "g2": -0.25},
        {"trial": 0, "replicate": 1, "true_gain": -0.25, "oracle_g1": 0.125, "oracle_pair": -0.375, "oracle_g2": -0.25, "g1": 0.125, "pair": -0.375, "g2": -0.25},
        # Candidate 1 (harmful): rep 0 both accept, rep 1 g1 rejects & g2 falsely accepts
        {"trial": 1, "replicate": 0, "true_gain": -0.125, "oracle_g1": -0.125, "oracle_pair": 0.0, "oracle_g2": -0.125, "g1": 0.0625, "pair": 0.0, "g2": 0.0625},
        {"trial": 1, "replicate": 1, "true_gain": -0.125, "oracle_g1": -0.125, "oracle_pair": 0.0, "oracle_g2": -0.125, "g1": -0.0625, "pair": 0.125, "g2": 0.0625},
        # Candidate 2 (beneficial): g1 falsely rejects both, g2 accepts both
        {"trial": 2, "replicate": 0, "true_gain": 0.25, "oracle_g1": -0.125, "oracle_pair": 0.375, "oracle_g2": 0.25, "g1": -0.125, "pair": 0.375, "g2": 0.25},
        {"trial": 2, "replicate": 1, "true_gain": 0.25, "oracle_g1": -0.125, "oracle_pair": 0.375, "oracle_g2": 0.25, "g1": -0.125, "pair": 0.375, "g2": 0.25},
        # Candidate 3 (beneficial): both accept both, equal abs error
        {"trial": 3, "replicate": 0, "true_gain": 0.25, "oracle_g1": 0.25, "oracle_pair": 0.0, "oracle_g2": 0.25, "g1": 0.375, "pair": -0.25, "g2": 0.125},
        {"trial": 3, "replicate": 1, "true_gain": 0.25, "oracle_g1": 0.25, "oracle_pair": 0.0, "oracle_g2": 0.25, "g1": 0.125, "pair": 0.25, "g2": 0.375},
    ]
    trials = _make_trial_table(specs)
    cand = build_candidate_table(trials)
    weights = np.empty((0, cand.n_candidates), dtype=np.float64)
    m_rows, p_rows = analyze_stratum(
        "overall", "all", cand, np.ones(cand.n_candidates, dtype=bool), weights,
        trials=trials, row_mask=np.ones(trials.n_rows, dtype=bool),
    )
    by_m = {r["method"]: r for r in m_rows}
    by_p = {r["comparison"]: r for r in p_rows}
    p21 = by_p["g2_vs_g1"]

    # Harmful (4 batches): g1 accepts 3 (t0 r0,r1; t1 r0), g2 accepts 2 (t1 r0,r1)
    assert by_m["g1"]["far"] == pytest.approx(0.75)
    assert by_m["g2"]["far"] == pytest.approx(0.50)
    assert p21["d_far"] == pytest.approx(-0.25)
    assert p21["harm_both_fa"] == 1
    assert p21["harm_b_only_fa"] == 2
    assert p21["harm_a_only_fa"] == 1
    assert p21["harm_both_rej"] == 0

    # Beneficial (4 batches): g1 rejects 2 (t2 r0,r1), g2 rejects 0
    assert by_m["g1"]["frr"] == pytest.approx(0.50)
    assert by_m["g2"]["frr"] == pytest.approx(0.0)
    assert p21["d_frr"] == pytest.approx(-0.50)
    assert p21["ben_b_only_fr"] == 2
    assert p21["ben_a_only_fr"] == 0

    # Exact AE sums: |e1| sum = 2.0, |e2| sum = 0.625; SE sums: 162/256 vs 26/256
    assert p21["d_mae"] == pytest.approx((0.625 - 2.0) / 8.0)
    assert p21["d_mse"] == pytest.approx((26.0 - 162.0) / 2048.0)
    assert p21["d_rmse"] == pytest.approx(np.sqrt(26.0 / 2048.0) - np.sqrt(162.0 / 2048.0))
    assert p21["batch_win_rate_ae"] == pytest.approx(4 / 8)
    assert p21["candidate_win_rate_ae"] == pytest.approx(2 / 4)


def test_decomposition_and_matched_kl_utility():
    # Two cells with huge between-cell offset, where within-cell true_gain = g1 + pair exactly.
    rng = np.random.default_rng(123)
    specs = []
    tid = 0
    for kl, offset in [(0.01, -5.0), (0.20, +5.0)]:
        for _ in range(10):
            g1_base = offset + rng.normal(0, 0.2)
            pair_base = rng.normal(0, 0.15)
            true_g = g1_base + pair_base
            for rep in range(2):
                specs.append({
                    "kl_target": kl,
                    "trial": tid,
                    "replicate": rep,
                    "true_gain": true_g,
                    "oracle_g1": g1_base,
                    "oracle_pair": pair_base,
                    "oracle_g2": true_g,
                    "g1": g1_base,
                    "pair": pair_base,
                    "g2": true_g,
                })
            tid += 1

    trials = _make_trial_table(specs)
    checks = compute_analytical_checks(trials)
    for m in ("g1", "g2", "joint_is"):
        d = checks["mse_decomposition"][m]
        assert d["identity_abs_diff"] < 1e-12
    assert checks["mse_decomposition"]["g2"]["mse_oracle"] == pytest.approx(0.0, abs=1e-12)

    mk = compute_matched_kl_utility(trials, np.ones(trials.n_rows, dtype=bool))
    assert mk["within_cell_r2_g2"] == pytest.approx(1.0, abs=1e-12)
    assert mk["within_cell_partial_r_pair"] == pytest.approx(1.0, abs=1e-12)
    assert mk["within_cell_ols_slope_pair"] == pytest.approx(1.0, abs=1e-12)


def test_end_to_end_analysis_preserves_inputs(tmp_path: Path):
    exp_dir = tmp_path / "exp"
    exp_dir.mkdir()
    args = Namespace(
        seed=1,
        agents=[2, 4],
        topologies=["chain"],
        couplings=[0.0, 1.0],
        triple=[0.0, 1.0],
        kl=[0.02, 0.1],
        directions=["random", "gradient"],
        trials=3,
        repeats=2,
        samples=64,
        tol=1e-10,
    )
    rows = run_sweep(args)
    write_csv(exp_dir / "trials.csv", rows)
    write_csv(exp_dir / "summary.csv", summarize(rows, args.tol))
    (exp_dir / "config.json").write_text(json.dumps(vars(args), default=str) + "\n")

    trials_hash_before = hashlib.sha256((exp_dir / "trials.csv").read_bytes()).hexdigest()
    summary_hash_before = hashlib.sha256((exp_dir / "summary.csv").read_bytes()).hexdigest()

    # Cross-check summary loader directly as well
    t_obj = load_trials(exp_dir / "trials.csv")
    s_obj = load_summary(exp_dir / "summary.csv")
    sc = verify_summary_consistency(t_obj, s_obj)
    assert sc["max_abs_diff"] < 1e-12

    out_dir = tmp_path / "analysis"
    res = run_analysis(exp_dir, out_dir, n_boot=50, seed=0)

    assert hashlib.sha256((exp_dir / "trials.csv").read_bytes()).hexdigest() == trials_hash_before
    assert hashlib.sha256((exp_dir / "summary.csv").read_bytes()).hexdigest() == summary_hash_before

    for fname in ("stratified_metrics.csv", "paired_comparisons.csv", "cell_comparisons.csv", "validation.json", "report.md"):
        assert (out_dir / fname).is_file()
        assert (out_dir / fname).stat().st_size > 0

    assert len(res["figures"]) == 5
    for fig_info in res["figures"]:
        stem = fig_info["figure"]
        for ext in ("pdf", "png"):
            p = out_dir / "figures" / f"{stem}.{ext}"
            assert p.is_file()
            assert p.stat().st_size > 0
