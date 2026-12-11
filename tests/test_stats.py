"""Tests for small-sample Student's t inference, paired seed contrasts, Holm adjustment, and claim guards."""
from __future__ import annotations

import math

import numpy as np
import pytest

from ia_mappo.mappo.stats import (
    PRIMARY_ENDPOINTS,
    holm_bonferroni_adjust,
    paired_seed_comparison,
    student_t_ppf,
    student_t_two_sided_p,
    summarize_seed_values,
)


def test_student_t_critical_and_p_match_scipy_or_exact() -> None:
    st = pytest.importorskip("scipy.stats")
    for df in (1, 2, 4, 9, 25):
        assert student_t_ppf(0.975, df) == pytest.approx(float(st.t.ppf(0.975, df=df)), rel=1e-6)
        for t_abs in (0.5, 1.8, 3.2):
            expected_p = float(2.0 * st.t.sf(t_abs, df=df))
            assert student_t_two_sided_p(t_abs, df) == pytest.approx(expected_p, abs=1e-7)


def test_paired_seed_comparison_and_holm_and_equivalence_guard() -> None:
    # Check 3-seed Student's t CI uses df=2 critical ~4.303 rather than 1.96 normal approximation
    a = np.array([10.0, 12.0, 14.0])
    b = np.array([8.0, 10.5, 11.5])
    sa = summarize_seed_values(a)
    assert sa["n_seeds"] == 3
    assert sa["t_crit"] == pytest.approx(4.3026527, rel=1e-5)
    assert sa["t_ci_high"] - sa["mean"] > 1.96 * sa["se"]

    # Marginal CIs overlap cleanly ([5.0, 19.0] vs ~), whereas paired diff [2.0, 1.5, 2.5] has SE ~ 0.289
    comp = paired_seed_comparison(a, b, seed=0)
    assert comp["mean_diff"] == pytest.approx(2.0)
    assert comp["t_ci_low"] > 0.0
    assert comp["claim_status"] == "treatment_greater"
    assert comp["bootstrap_small_n_warning"] is True

    # Zero-crossing difference WITHOUT pre-specified margin MUST say inconclusive_under_null (not equivalent!)
    inc = paired_seed_comparison([1.0, 0.0, -0.5, 0.2, -0.1], [0.0, 0.0, 0.0, 0.0, 0.0], seed=0)
    assert inc["claim_status"] == "inconclusive_under_null"

    # WITH explicit equivalence margin covering the CI
    eq = paired_seed_comparison(
        [0.01, -0.01, 0.005, -0.005, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0],
        equivalence_margin=0.1,
        seed=0,
    )
    assert eq["claim_status"] == "equivalent_within_margin"

    # Holm-Bonferroni adjustment
    adj = holm_bonferroni_adjust([0.01, 0.04, 0.03, float("nan")])
    assert adj[0] == pytest.approx(0.03)
    assert adj[2] == pytest.approx(0.06)
    assert adj[1] == pytest.approx(0.06)
    assert math.isnan(adj[3])
    assert PRIMARY_ENDPOINTS["smax"] == "eval_win_rate"
    assert PRIMARY_ENDPOINTS["hanabi"] == "eval_score"
