from argparse import Namespace
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import pytest

from ia_mappo.analysis import (
    CANONICAL_PR3_SUITES,
    TARGET_TO_SE_COL,
    TrialTable,
    analyze_passive_mappo,
    analyze_stratum,
    benjamini_hochberg,
    build_candidate_table,
    compute_analytical_checks,
    compute_matched_kl_utility,
    evaluate_heldout_models,
    evaluate_shrinkage_split,
    load_summary,
    load_trials,
    make_bootstrap_weights,
    make_candidate_folds,
    paired_cluster_ttest_pvalue,
    render_pr3_report,
    render_report,
    resolve_target_se_col,
    run_analysis,
    run_pr3_all,
    run_pr3_analysis,
    validate_pr3_table,
    validate_trials,
    verify_summary_consistency,
)
from ia_mappo.analysis.pr3_stats import _load_suite_table
from ia_mappo.analysis.statistics import build_strata_specs, evaluate_cells
from ia_mappo.phase05 import build_arg_parser as build_p05_parser, run_phase05
from ia_mappo.pr3 import run_pr3_config
from ia_mappo.sweep import run as run_sweep, summarize, write_csv


def _make_trial_table(rows_spec: list[dict], **extra) -> TrialTable:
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
        samples=extra.get("samples"),
        split=extra.get("split"),
        suite=extra.get("suite"),
        group_id=extra.get("group_id"),
        min_old_p=extra.get("min_old_p"),
        max_old_p=extra.get("max_old_p"),
        min_new_p=extra.get("min_new_p"),
        max_new_p=extra.get("max_new_p"),
        reward_var_old=extra.get("reward_var_old"),
        reward_std=extra.get("reward_std"),
        scaled_reward_var_old=extra.get("scaled_reward_var_old"),
        norm_mode=extra.get("norm_mode"),
    )


def test_cluster_bootstrap_respects_candidate_unit():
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

    boot_means = (weights @ cand.sum_err["g1"]) / (weights @ cand.n_batches)
    expected_se = np.std(cand_errs, ddof=0) / np.sqrt(20)
    naive_se = np.std(cand_errs, ddof=0) / np.sqrt(60)
    assert np.std(boot_means) == pytest.approx(expected_se, rel=0.12)
    assert np.std(boot_means) > 1.4 * naive_se


def test_paired_metrics_and_mcnemar_exact():
    specs = [
        {"trial": 0, "replicate": 0, "true_gain": -0.25, "oracle_g1": 0.125, "oracle_pair": -0.375, "oracle_g2": -0.25, "g1": 0.125, "pair": -0.375, "g2": -0.25},
        {"trial": 0, "replicate": 1, "true_gain": -0.25, "oracle_g1": 0.125, "oracle_pair": -0.375, "oracle_g2": -0.25, "g1": 0.125, "pair": -0.375, "g2": -0.25},
        {"trial": 1, "replicate": 0, "true_gain": -0.125, "oracle_g1": -0.125, "oracle_pair": 0.0, "oracle_g2": -0.125, "g1": 0.0625, "pair": 0.0, "g2": 0.0625},
        {"trial": 1, "replicate": 1, "true_gain": -0.125, "oracle_g1": -0.125, "oracle_pair": 0.0, "oracle_g2": -0.125, "g1": -0.0625, "pair": 0.125, "g2": 0.0625},
        {"trial": 2, "replicate": 0, "true_gain": 0.25, "oracle_g1": -0.125, "oracle_pair": 0.375, "oracle_g2": 0.25, "g1": -0.125, "pair": 0.375, "g2": 0.25},
        {"trial": 2, "replicate": 1, "true_gain": 0.25, "oracle_g1": -0.125, "oracle_pair": 0.375, "oracle_g2": 0.25, "g1": -0.125, "pair": 0.375, "g2": 0.25},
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

    assert by_m["g1"]["harmful_candidates"] == 2
    assert by_m["g1"]["beneficial_candidates"] == 2
    assert by_m["g1"]["far_low_support"] is True
    assert by_m["g1"]["far"] == pytest.approx(0.75)
    assert by_m["g2"]["far"] == pytest.approx(0.50)
    assert p21["d_far"] == pytest.approx(-0.25)
    assert p21["harm_both_fa"] == 1
    assert p21["harm_b_only_fa"] == 2
    assert p21["harm_a_only_fa"] == 1
    assert p21["harm_both_rej"] == 0

    assert by_m["g1"]["frr"] == pytest.approx(0.50)
    assert by_m["g2"]["frr"] == pytest.approx(0.0)
    assert p21["d_frr"] == pytest.approx(-0.50)
    assert p21["ben_b_only_fr"] == 2
    assert p21["ben_a_only_fr"] == 0

    assert p21["d_mae"] == pytest.approx((0.625 - 2.0) / 8.0)
    assert p21["d_mse"] == pytest.approx((26.0 - 162.0) / 2048.0)
    assert p21["d_rmse"] == pytest.approx(np.sqrt(26.0 / 2048.0) - np.sqrt(162.0 / 2048.0))
    assert p21["batch_win_rate_ae"] == pytest.approx(4 / 8)
    assert p21["candidate_win_rate_ae"] == pytest.approx(2 / 4)


def test_fail_fast_validation_catches_corruption():
    base = [
        {"trial": 0, "replicate": 0, "coupling": 0.0, "triple": 0.0, "true_gain": 0.1, "oracle_g1": 0.1, "oracle_pair": 0.0, "oracle_g2": 0.1, "g1": 0.1, "pair": 0.0, "g2": 0.1},
        {"trial": 0, "replicate": 1, "coupling": 0.0, "triple": 0.0, "true_gain": 0.1, "oracle_g1": 0.1, "oracle_pair": 0.0, "oracle_g2": 0.1, "g1": 0.1, "pair": 0.0, "g2": 0.1},
    ]
    validate_trials(_make_trial_table(base), check_invariants=True)

    # Nonfinite value
    bad_nan = [dict(base[0], g1=np.nan), dict(base[1])]
    with pytest.raises(ValueError, match="Non-finite"):
        validate_trials(_make_trial_table(bad_nan), check_invariants=True)

    # Duplicate (trial, replicate)
    bad_dup = [dict(base[0]), dict(base[0])]
    with pytest.raises(ValueError, match="Duplicate"):
        validate_trials(_make_trial_table(bad_dup), check_invariants=True)

    # Inconsistent candidate metadata
    bad_meta = [dict(base[0]), dict(base[1], kl_target=0.2, team_kl=0.2)]
    with pytest.raises(ValueError, match="Inconsistent candidate metadata"):
        validate_trials(_make_trial_table(bad_meta), check_invariants=True)

    # Additive invariant violated
    bad_add = [
        dict(base[0], oracle_pair=0.05, oracle_g2=0.15, oracle_remainder=-0.05),
        dict(base[1], oracle_pair=0.05, oracle_g2=0.15, oracle_remainder=-0.05),
    ]
    with pytest.raises(ValueError, match="Additive game"):
        validate_trials(_make_trial_table(bad_add), check_invariants=True)

    # KL matching invariant violated
    bad_kl = [dict(base[0], team_kl=0.09), dict(base[1], team_kl=0.09)]
    with pytest.raises(ValueError, match="KL matching"):
        validate_trials(_make_trial_table(bad_kl), check_invariants=True)

    # Invalid sample counts (< 2)
    with pytest.raises(ValueError, match="Invalid sample counts"):
        validate_trials(_make_trial_table(base, samples=np.array([1, 1])), check_invariants=True)

    # Invalid policy probability bounds
    bad_prob = _make_trial_table(base)
    bad_prob_tbl = TrialTable(
        **{
            **bad_prob.__dict__,
            "min_old_p": np.array([0.0, 0.2]),
            "max_old_p": np.array([0.8, 0.8]),
        }
    )
    with pytest.raises(ValueError, match="Invalid policy probabilities"):
        validate_trials(bad_prob_tbl, check_invariants=True)

    # Partition / group leakage across split
    leaked_split = _make_trial_table(base, split=np.array(["train", "val"], dtype=object))
    with pytest.raises(ValueError, match="Inconsistent candidate metadata 'split'"):
        validate_trials(leaked_split, check_invariants=True)

    grp_leak_rows = [
        dict(base[0], trial=0, replicate=0),
        dict(base[1], trial=1, replicate=0),
    ]
    leaked_grp = _make_trial_table(
        grp_leak_rows,
        split=np.array(["train", "test"], dtype=object),
        group_id=np.array([10, 10], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="Group partition leakage"):
        validate_trials(leaked_grp, check_invariants=True)

    # Inconsistent unit_var normalization
    bad_norm = _make_trial_table(
        base,
        norm_mode=np.array(["unit_var", "unit_var"], dtype=object),
        scaled_reward_var_old=np.array([0.5, 0.5]),
    )
    with pytest.raises(ValueError, match="Var_old\\(A\\) == 1"):
        validate_trials(bad_norm, check_invariants=True)

    # Summary duplicate/missing checks
    t_valid = _make_trial_table(base)
    se_map = {"g1": 0.01, "g2": 0.012, "joint_is": 0.012, "oracle_g1": None, "oracle_g2": None}
    valid_sum = [
        {"agents": 4, "topology": "chain", "coupling": 0.0, "triple": 0.0, "kl_target": 0.05, "direction": "random", "method": m,
         "n_candidates": 1, "n_batches": 2, "harmful_batches": 0, "beneficial_batches": 2, "rmse": 0.0, "bias": 0.0, "mae": 0.0,
         "sign_error": 0.0, "false_accept_rate": None, "false_reject_rate": 0.0, "mean_sampling_se": se_map[m],
         "accept_rate": 1.0}
        for m in ("g1", "g2", "joint_is", "oracle_g1", "oracle_g2")
    ]
    assert verify_summary_consistency(t_valid, valid_sum)["checked_summary_rows"] == 5
    with pytest.raises(ValueError, match="Incomplete summary.csv"):
        verify_summary_consistency(t_valid, valid_sum[:-1])
    with pytest.raises(ValueError, match="Duplicate summary row"):
        verify_summary_consistency(t_valid, valid_sum + [valid_sum[0]])


def test_fdr_and_ttest_exactness():
    # Two-sample paired t with df=1 (2 clusters): exact Cauchy tail p = 1 - (2/pi) * arctan(|t|)
    diffs = np.array([3.0, 1.0])  # mean=2, sd=sqrt(2), SE=1 -> t=2
    p = paired_cluster_ttest_pvalue(diffs)
    expected_p = 1.0 - (2.0 / math.pi) * math.atan(2.0)
    assert p == pytest.approx(expected_p, abs=1e-10)

    q = benjamini_hochberg([0.001, None, 0.02, 0.04, 0.5])
    assert q[1] is None
    assert q[0] == pytest.approx(0.004)
    assert q[2] == pytest.approx(0.04)
    assert q[3] == pytest.approx(0.04 * 4 / 3)
    assert q[4] == pytest.approx(0.5)


def test_decomposition_and_matched_kl_and_heldout_cv():
    rng = np.random.default_rng(123)
    specs = []
    tid = 0
    for kl, offset in [(0.01, -0.4), (0.20, +0.4)]:
        for _ in range(15):
            g1_base = offset + rng.normal(0, 0.25)
            pair_base = rng.normal(0, 0.25)
            true_g = g1_base + pair_base
            for rep in range(3):
                specs.append({
                    "kl_target": kl,
                    "trial": tid,
                    "replicate": rep,
                    "true_gain": true_g,
                    "oracle_g1": g1_base,
                    "oracle_pair": pair_base,
                    "oracle_g2": true_g,
                    "g1": g1_base + rng.normal(0, 0.01),
                    "pair": pair_base + rng.normal(0, 0.01),
                    "g2": true_g + rng.normal(0, 0.014),
                })
            tid += 1

    trials = _make_trial_table(specs)
    checks = compute_analytical_checks(trials)
    for m in ("g1", "g2", "joint_is"):
        assert checks["mse_decomposition"][m]["identity_abs_diff"] < 1e-12

    mk = compute_matched_kl_utility(trials, np.ones(trials.n_rows, dtype=bool))
    assert mk["within_cell_skill_g2"] > 0.99
    assert mk["within_cell_partial_r_pair"] > 0.99

    cand = build_candidate_table(trials)
    folds = make_candidate_folds(cand.cell_ids, n_folds=5, seed=0)
    assert np.unique(folds).size == 5
    boot = make_bootstrap_weights(cand.cell_ids, n_boot=50, seed=0)
    strata_specs = build_strata_specs(cand, trials)
    ho_m, ho_p = evaluate_heldout_models(trials, cand, boot, strata_specs, n_folds=5, seed=0)
    hp_ov = [r for r in ho_p if r["fit_scope"] == "global" and r["stratum"] == "overall"][0]
    assert hp_ov["d_rmse"] < -0.10
    assert hp_ov["d_rmse_ci_hi"] < 0.0
    hm1 = [r for r in ho_m if r["fit_scope"] == "global" and r["stratum"] == "overall" and r["model"] == "m1_g1_kl"][0]
    hm2 = [r for r in ho_m if r["fit_scope"] == "global" and r["stratum"] == "overall" and r["model"] == "m2_g1_kl_pair"][0]
    assert hm2["auroc"] > hm1["auroc"]


def test_dynamic_report_adapts_when_g2_is_worse():
    # Adversarial dataset where G2 is strictly WORSE than G1 everywhere
    rng = np.random.default_rng(7)
    specs = []
    tid = 0
    for n in (2, 16):
        for direction in ("random", "gradient"):
            for _ in range(10):
                true_g = -0.2 if (tid % 3 == 0) else 0.2
                bad_pair = 0.5 if true_g < 0 else -0.5  # pushes G2 to wrong sign and larger error
                for rep in range(2):
                    specs.append({
                        "agents": n,
                        "coupling": 0.0,
                        "triple": 0.0,
                        "direction": direction,
                        "trial": tid,
                        "replicate": rep,
                        "true_gain": true_g,
                        "oracle_g1": true_g,
                        "oracle_pair": 0.0,
                        "oracle_g2": true_g,
                        "g1": true_g + rng.normal(0, 0.005),
                        "pair": bad_pair,
                        "g2": true_g + bad_pair,
                    })
                tid += 1
    trials = _make_trial_table(specs)
    checks = compute_analytical_checks(trials)
    cand = build_candidate_table(trials)
    boot = make_bootstrap_weights(cand.cell_ids, n_boot=40, seed=0)
    strata_specs = build_strata_specs(cand, trials)
    s_rows, p_rows = [], []
    for sn, sv, cm, rm in strata_specs:
        mr, pr = analyze_stratum(sn, sv, cand, cm, boot, trials=trials, row_mask=rm)
        s_rows.extend(mr)
        p_rows.extend(pr)
    c_rows = evaluate_cells(cand, trials, boot)
    report = render_report(None, checks, {"checked_summary_rows": 0, "max_abs_diff": 0.0}, s_rows, p_rows, c_rows, 40)

    assert "replacing `G1` with `G2` increases overall RMSE" in report
    assert "LOW SUPPORT" in report
    assert "3,456" not in report
    assert "PASS**" not in report or "Overall paired `G2 - G1` RMSE CI strictly < 0: **FAIL**" in report


def test_shrinkage_adaptive_beats_both_g1_and_g2_on_mixed_regimes():
    # Mixed dataset: half pure noise (c=0, large pair_se -> G1 optimal), half strong signal (c=2, small pair_se -> G2 optimal)
    rng = np.random.default_rng(99)
    specs, splits, samples_col, suites = [], [], [], []
    tid = 0
    for split_name in ("train", "eval"):
        for regime, c_val, op_sd, p_se in [("noise", 0.0, 0.0, 0.15), ("signal", 2.0, 0.35, 0.02)]:
            for _ in range(30):
                og1 = rng.normal(0, 0.2)
                opair = rng.normal(0, op_sd) if op_sd > 0 else 0.0
                true_g = og1 + opair
                for rep in range(2):
                    g1_val = og1 + rng.normal(0, 0.01)
                    pair_val = opair + rng.normal(0, p_se)
                    specs.append({
                        "agents": 4 if regime == "signal" else 16,
                        "coupling": c_val,
                        "trial": tid,
                        "replicate": rep,
                        "true_gain": true_g,
                        "oracle_g1": og1,
                        "oracle_pair": opair,
                        "oracle_g2": true_g,
                        "g1": g1_val,
                        "g1_se": 0.01,
                        "pair": pair_val,
                        "pair_se": p_se,
                        "g2": g1_val + pair_val,
                        "g2_se": 0.02,
                    })
                    splits.append(split_name)
                    samples_col.append(1024)
                    suites.append("sample_sweep")
                tid += 1
    trials = _make_trial_table(
        specs,
        split=np.array(splits, dtype=object),
        samples=np.array(samples_col, dtype=np.int64),
        suite=np.array(suites, dtype=object),
    )
    rows, meta = evaluate_shrinkage_split(trials, trials.split == "train", trials.split == "eval", n_boot=50, seed=0)
    ov = {r["estimator"]: r for r in rows if r["stratum"] == "overall"}
    assert meta["n_train_candidates"] == 60
    assert meta["n_eval_candidates"] == 60
    assert ov["adaptive_eb"]["rmse"] < ov["g1"]["rmse"]
    assert ov["adaptive_eb"]["rmse"] < ov["g2"]["rmse"]
    assert ov["adaptive_learned"]["rmse"] < ov["g1"]["rmse"]
    assert ov["adaptive_learned"]["rmse"] < ov["g2"]["rmse"]


def test_end_to_end_analysis_and_phase05_preserves_inputs(tmp_path: Path):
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

    p05_dir = tmp_path / "p05"
    p05_dir.mkdir()
    p05_args = build_p05_parser().parse_args([
        "--agents-core", "2", "4",
        "--agents-large", "8",
        "--overshoot-agents", "2",
        "--topologies", "chain",
        "--couplings", "0.0", "2.0",
        "--overshoot-couplings", "2.0",
        "--triple", "0.0",
        "--kl", "0.1",
        "--samples", "64", "128",
        "--overshoot-samples", "64",
        "--core-train-trials", "2",
        "--core-eval-trials", "2",
        "--large-train-trials", "1",
        "--large-eval-trials", "1",
        "--overshoot-base-train", "2",
        "--overshoot-base-eval", "2",
        "--overshoot-high-train", "2",
        "--overshoot-high-eval", "2",
        "--output", str(p05_dir),
    ])
    p05_rows = run_phase05(p05_args)
    write_csv(p05_dir / "trials.csv", p05_rows)

    trials_hash_before = hashlib.sha256((exp_dir / "trials.csv").read_bytes()).hexdigest()
    summary_hash_before = hashlib.sha256((exp_dir / "summary.csv").read_bytes()).hexdigest()
    p05_hash_before = hashlib.sha256((p05_dir / "trials.csv").read_bytes()).hexdigest()

    t_obj = load_trials(exp_dir / "trials.csv")
    s_obj = load_summary(exp_dir / "summary.csv")
    assert verify_summary_consistency(t_obj, s_obj)["max_abs_diff"] < 1e-12

    out_dir = tmp_path / "analysis"
    res = run_analysis(exp_dir, out_dir, n_boot=30, n_folds=3, seed=0, phase05_dir=p05_dir)

    assert hashlib.sha256((exp_dir / "trials.csv").read_bytes()).hexdigest() == trials_hash_before
    assert hashlib.sha256((exp_dir / "summary.csv").read_bytes()).hexdigest() == summary_hash_before
    assert hashlib.sha256((p05_dir / "trials.csv").read_bytes()).hexdigest() == p05_hash_before

    for fname in (
        "stratified_metrics.csv",
        "paired_comparisons.csv",
        "cell_comparisons.csv",
        "heldout_metrics.csv",
        "heldout_paired.csv",
        "phase05_shrinkage.csv",
        "phase05_overshoot.csv",
        "validation.json",
        "report.md",
    ):
        assert (out_dir / fname).is_file()
        assert (out_dir / fname).stat().st_size > 0

    assert len(res["figures"]) == 7
    for fig_info in res["figures"]:
        stem = fig_info["figure"]
        for ext in ("pdf", "png"):
            p = out_dir / "figures" / f"{stem}.{ext}"
            assert p.is_file()
            assert p.stat().st_size > 0


def test_pr3_pipeline_reproducibility_and_validation(tmp_path: Path):
    base_cfg = {
        "name": "mini_pr3",
        "seed": 111,
        "output": str(tmp_path / "run1"),
        "tol": 1e-10,
        "ref_oracle_samples": 256,
        "bootstrap_trans_reps": 10,
        "additive_covariance": {
            "enabled": True,
            "agents": [4],
            "kl_targets": [0.05],
            "samples": [32, 64],
            "regimes": ["uniform", "reward_aligned", "reward_opposed", "mixed"],
            "candidates_per_cell": 3,
            "repeats": 1,
            "norm_modes": ["coeff", "unit_var"],
        },
        "factorial": {
            "enabled": True,
            "agents": [4],
            "topologies": ["chain"],
            "coupling_triple_pairs": [[0.0, 0.0], [1.0, 1.5]],
            "kl_targets": [0.05, 0.2],
            "directions": ["random", "gradient"],
            "norm_modes": ["unit_var"],
            "kl_regime": "fixed_team",
            "reference_n": 4,
            "samples": [32, 64],
            "train_trials": 2,
            "val_trials": 1,
            "test_trials": 2,
            "repeats": 1,
        },
        "team_scaling": {
            "enabled": True,
            "agents": [4, 8],
            "topologies": ["chain"],
            "coupling_triple_pairs": [[1.0, 0.0]],
            "kl_alphas": [0.0, 1.0],
            "reference_n": 4,
            "reference_kl": 0.05,
            "directions": ["gradient"],
            "norm_modes": ["coeff", "unit_var"],
            "samples": [32],
            "train_trials": 1,
            "val_trials": 1,
            "test_trials": 1,
            "repeats": 1,
        },
        "benchmarks": {
            "enabled": True,
            "agents": [4, 8],
            "samples": [32, 64],
            "repeats": 2,
        },
    }
    res1 = run_pr3_config(base_cfg)
    assert res1["n_trial_rows"] > 0
    assert res1["n_add_cov_rows"] > 0
    assert res1["n_bench_rows"] == 4

    # Reproducibility across repeated executions with identical seed
    cfg2 = dict(base_cfg, output=str(tmp_path / "run2"))
    run_pr3_config(cfg2)
    assert (tmp_path / "run1" / "trials.csv").read_bytes() == (tmp_path / "run2" / "trials.csv").read_bytes()
    assert (tmp_path / "run1" / "additive_cov.csv").read_bytes() == (tmp_path / "run2" / "additive_cov.csv").read_bytes()

    # Negative validation check on PR #3 table
    t_loaded = _load_suite_table(tmp_path / "run1" / "trials.csv")
    bad_rel = dict(t_loaded)
    bad_rel["rel_trunc_err_r3_over_i2"] = np.zeros_like(t_loaded["rel_trunc_err_r3_over_i2"])
    with pytest.raises(ValueError, match="zero-I2"):
        validate_pr3_table(bad_rel)

    # Deliberately violated functional ANOVA bound must cause validate_pr3_table to fail fast
    bad_flag = dict(t_loaded)
    bad_flag["anova_bound_satisfied"] = t_loaded["anova_bound_satisfied"].copy()
    bad_flag["anova_bound_satisfied"][0] = False
    with pytest.raises(ValueError, match="ANOVA"):
        validate_pr3_table(bad_flag)

    bad_bound = dict(t_loaded)
    bad_bound["oracle_remainder"] = t_loaded["oracle_remainder"].copy()
    bad_bound["true_gain"] = t_loaded["true_gain"].copy()
    bad_bound["oracle_remainder"][0] = float(bad_bound["anova_r3_bound"][0]) + 0.05
    bad_bound["true_gain"][0] = float(bad_bound["oracle_g2"][0]) + float(bad_bound["oracle_remainder"][0])
    with pytest.raises(ValueError, match="ANOVA"):
        validate_pr3_table(bad_bound)

    # Requested missing suite fails fast unless allow_partial=True
    with pytest.raises(FileNotFoundError, match="sample_scaling"):
        run_pr3_all(
            suite_dirs={"pilot": tmp_path / "run1", "sample_scaling": tmp_path / "missing_suite"},
            output_dir=tmp_path / "pr3_fail_missing",
            n_boot=10,
            seed=0,
        )

    # Partial pilot-only analysis succeeds and explicitly flags missing canonical suites & partial gate
    out_dir = tmp_path / "pr3_analysis"
    ana = run_pr3_all(
        suite_dirs={"pilot": tmp_path / "run1", "sample_scaling": tmp_path / "missing_suite"},
        output_dir=out_dir,
        n_boot=25,
        seed=0,
        allow_partial=True,
    )
    assert len(ana["figures"]) == 6
    for finfo in ana["figures"]:
        for ext in ("pdf", "png"):
            assert (out_dir / "figures" / f"{finfo['figure']}.{ext}").is_file()
    report_md = (out_dir / "report.md").read_text()
    assert "## 14. Programmatic Research Decision Gates (Non-Prescriptive)" in report_md
    assert "INCOMPLETE_SUITES_PARTIAL_ONLY" in report_md
    assert "Partial Suite Coverage" in report_md
    for missing_suite in ("additive_covariance", "sample_scaling", "higher_order", "team_scaling"):
        assert missing_suite in ana["meta"]["suite_coverage"]["missing_canonical_suites"]
        assert missing_suite in report_md
    assert (out_dir / "pr3_matched_coverage.csv").is_file()
    assert (out_dir / "pr3_decision_penalties.csv").is_file()
    assert (out_dir / "pr3_paired_contrasts.csv").is_file()
    assert (out_dir / "pr3_interval_coverage.csv").is_file()


def test_pr3_report_gate_stops_when_cov_pp_fails(tmp_path: Path):
    base_cfg = {
        "name": "mini_gate",
        "seed": 17,
        "output": str(tmp_path / "run_gate"),
        "tol": 1e-10,
        "ref_oracle_samples": 128,
        "bootstrap_trans_reps": 0,
        "factorial": {
            "enabled": True,
            "agents": [4],
            "topologies": ["chain"],
            "coupling_triple_pairs": [[1.0, 0.0]],
            "kl_targets": [0.05],
            "directions": ["gradient"],
            "norm_modes": ["unit_var"],
            "kl_regime": "fixed_team",
            "reference_n": 4,
            "samples": [64],
            "train_trials": 2,
            "val_trials": 1,
            "test_trials": 2,
            "repeats": 1,
        },
    }
    run_pr3_config(base_cfg)
    raw_res = run_pr3_analysis({"pilot": tmp_path / "run_gate"}, tmp_path / "ana_gate", n_boot=15, seed=0)

    # Simulate complete suites where cov_pp degrades vs G2
    raw_res["meta"]["suite_coverage"] = {
        "canonical_suites": list(CANONICAL_PR3_SUITES),
        "requested_suites": list(CANONICAL_PR3_SUITES),
        "present_suites": list(CANONICAL_PR3_SUITES),
        "missing_requested_suites": [],
        "missing_canonical_suites": [],
        "is_complete_phase05": True,
        "allow_partial": False,
    }
    for r in raw_res["stratified"]:
        if r["stratum"] == "overall" and r["estimator"] == "cov_pp":
            r["d_rmse_vs_g2"] = 0.015
            r["d_rmse_vs_g2_ci_lo"] = 0.005
            r["d_rmse_vs_g2_ci_hi"] = 0.025
    neg_md = render_pr3_report(raw_res)
    assert "STOP_ESTIMATION_GATE_FAILED" in neg_md
    assert "Do NOT proceed to downstream MAPPO instrumentation" in neg_md
    assert "ALL_GATES_PASSED" not in neg_md


def test_analyze_passive_mappo_run_grouped_cv(tmp_path: Path):
    rng = np.random.default_rng(7)
    rows = []
    for grp_idx in range(6):
        gid = f"mpe_demo__seed{grp_idx}"
        for step in range(8):
            g1 = float(rng.normal(0.1, 0.2))
            i2 = float(rng.normal(0.0, 0.15))
            kl = float(rng.uniform(0.01, 0.2))
            y = g1 + 0.8 * i2 - 0.1 * kl + float(rng.normal(0.0, 0.02))
            rows.append({
                "run_id": "mpe_demo",
                "group_id": gid,
                "regime": "nominal",
                "env_name": "MPE_simple_spread_v3",
                "old_logp_replay_max_diff": 1e-7,
                "diag_runtime_ms": 5.0,
                "team_kl_mean": kl,
                "eval_diff_step_return": y,
                "eval_diff_step_se": 0.01,
                "eval_diff_disc_ep_return": y * 4.0,
                "eval_diff_disc_ep_se": 0.04,
                "train_seed": grp_idx % 3,
                "env_steps_so_far": (step + 1) * 1024,
                "actor_epoch": step % 4,
                "raw_env_g1": g1,
                "raw_env_pair": i2,
                "raw_env_g2": g1 + i2,
                "raw_env_g_pp": g1 + 0.7 * i2,
                "raw_env_g_cov_pp": g1 + 0.8 * i2,
                "raw_env_g_cf_full_cov": g1 + 0.75 * i2,
                "raw_env_sigma2_sq": 0.01,
                "raw_env_sigma12": -0.002,
                "raw_env_g1_se": 0.02,
                "raw_env_g2_se": 0.025,
                "raw_env_se_cov_pp": 0.022,
                "raw_trans_g1_se": 0.01,
                "raw_trans_g2_se": 0.012,
                "raw_trans_se_cov_pp": 0.011,
                "norm_env_g1": g1 * 2.0,
                "norm_env_pair": i2 * 2.0,
                "norm_env_g2": (g1 + i2) * 2.0,
                "norm_env_g_pp": (g1 + 0.7 * i2) * 2.0,
                "norm_env_g_cov_pp": (g1 + 0.8 * i2) * 2.0,
                "norm_env_g_cf_full_cov": (g1 + 0.75 * i2) * 2.0,
                "norm_env_sigma2_sq": 0.04,
                "norm_env_sigma12": -0.008,
                "norm_trans_g1_se": 0.02,
                "norm_trans_g2_se": 0.024,
                "oracle_matrix_gain": "",
            })
    in_dir = tmp_path / "mappo_in"
    in_dir.mkdir()
    write_csv(in_dir / "checkpoints.csv", rows)
    out = analyze_passive_mappo(in_dir, tmp_path / "mappo_out", n_boot=40, seed=0)
    assert out["meta"]["n_groups"] == 6
    assert out["meta"]["target_se_col"] == "eval_diff_step_se"
    pred_map = {(r["cv_scheme"], r["slice"], r["adv_scale"], r["model"]): r for r in out["predictive"]}
    assert pred_map[("run_grouped", "all_marl", "raw", "m2_kl_g1_i2")]["d_rmse_vs_m1_ci_hi"] < 0.0
    for req_model in (
        "m0_intercept",
        "m0_kl",
        "m1_kl_g1",
        "m2a_kl_g2",
        "m2_kl_g1_i2",
        "m3a_kl_cov_pp",
        "m3b_kl_cov_pp_var",
        "m4_kl_g1_var",
        "baseline_stage",
    ):
        assert ("run_grouped", "all_marl", "raw", req_model) in pred_map
        assert ("leave_one_seed_out", "all_marl", "raw", req_model) in pred_map
    assert (tmp_path / "mappo_out" / "mappo_report.md").is_file()
    assert (tmp_path / "mappo_out" / "mappo_oos_intervals.csv").is_file()
    assert (tmp_path / "mappo_out" / "mappo_eval_reliability.csv").is_file()

    # Discounted return auto-pairs eval_diff_disc_ep_se and strictly rejects mismatched step SE
    disc_out = analyze_passive_mappo(
        in_dir, tmp_path / "mappo_disc", n_boot=20, seed=0, target_col="eval_diff_disc_ep_return"
    )
    assert disc_out["meta"]["target_se_col"] == TARGET_TO_SE_COL["eval_diff_disc_ep_return"]
    assert resolve_target_se_col("eval_diff_disc_ep_return") == "eval_diff_disc_ep_se"
    with pytest.raises(ValueError, match="must pair with SE column"):
        analyze_passive_mappo(
            in_dir,
            tmp_path / "mappo_bad",
            n_boot=20,
            seed=0,
            target_col="eval_diff_disc_ep_return",
            target_se_col="eval_diff_step_se",
        )

    # Held-out GAE/MC gap columns produce non-causal decomposition summaries & report headers
    ho_rows = []
    for r in rows:
        rr = dict(r)
        for pfx_src, pfx_dst, mult in (
            ("raw_env_", "raw_ep_", 1.0),
            ("norm_env_", "norm_ep_", 1.0),
            ("raw_env_", "ho_gae_ep_", 0.9),
            ("raw_env_", "ho_mc_ep_", 0.85),
        ):
            for suf in ("g1", "pair", "g2", "g_pp", "g_cov_pp", "g_cf_full_cov", "sigma2_sq", "sigma12"):
                rr[f"{pfx_dst}{suf}"] = float(r[f"{pfx_src}{suf}"]) * mult
            rr[f"{pfx_dst}g1_se"] = float(r["raw_env_g1_se"]) * mult
            rr[f"{pfx_dst}g2_se"] = float(r["raw_env_g2_se"]) * mult
            rr[f"{pfx_dst}se_cov_pp"] = float(r["raw_env_se_cov_pp"]) * mult
        rr.update({
            "ho_team_kl_mean": rr["team_kl_mean"],
            "train_heldout_surrogate_gap_g1": float(rr["raw_env_g1"]) * 0.1,
            "train_heldout_surrogate_gap_g2": float(rr["raw_env_g2"]) * 0.1,
            "gae_mc_surrogate_gap_g1": float(rr["raw_env_g1"]) * 0.05,
            "gae_mc_surrogate_gap_g2": float(rr["raw_env_g2"]) * 0.05,
            "return_surrogate_residual_g2": float(rr["eval_diff_step_return"]) - float(rr["raw_env_g2"]) * 0.85,
            "return_surrogate_residual_jis": float(rr["eval_diff_step_return"]) - float(rr["raw_env_g2"]) * 0.85,
            "ho_completed_step_frac": 0.9,
            "n_episode_segments": 4,
            "ho_n_episode_segments": 4,
            "chi2_sum_mean": 0.04,
        })
        ho_rows.append(rr)
    ho_in = tmp_path / "mappo_ho_in"
    ho_in.mkdir()
    write_csv(ho_in / "checkpoints.csv", ho_rows)
    ho_an = analyze_passive_mappo(ho_in, tmp_path / "mappo_ho_out", n_boot=20, refit_boot=10, seed=0)
    assert ho_an["meta"]["primary_scale"] == "ho_gae"
    assert (tmp_path / "mappo_ho_out" / "mappo_decomposition.csv").is_file()
    rep = (tmp_path / "mappo_ho_out" / "mappo_report.md").read_text()
    assert "Empirical Surrogate-Gap & Return-Residual Summary (Non-Causal Diagnostic)" in rep
    assert "Mean Overfit" not in rep
