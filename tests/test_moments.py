from itertools import combinations, product
import math
import numpy as np
import pytest

from ia_mappo.estimators import ratio_terms
from ia_mappo.games import make_game
from ia_mappo.moments import (
    bernoulli_chi_squared,
    higher_order_exp_bound,
    joint_is_diagnostics,
    pairwise_u_quad,
    ratio_moments_recurrence,
)
from ia_mappo.normalization import exact_orders_general, game_moments_old, make_higher_order_game
from ia_mappo.policies import log_probs, matched_candidate


def _enum_ratio_moments(chi2: np.ndarray) -> tuple[float, float, float]:
    n = chi2.size
    e1 = float(np.sum(chi2))
    e2 = 0.0
    for i, j in combinations(range(n), 2):
        e2 += float(chi2[i] * chi2[j])
    higher = 0.0
    for r in range(3, n + 1):
        for comb in combinations(range(n), r):
            prod = 1.0
            for idx in comb:
                prod *= float(chi2[idx])
            higher += prod
    return e1, e2, higher


def test_prefix_sum_and_quad_and_joint_is_diagnostics():
    rng = np.random.default_rng(17)
    old = rng.uniform(0.15, 0.85, size=8)
    new = matched_candidate(old, rng.normal(size=8), 0.1)
    actions = rng.random((128, 8)) < old
    old_lp = log_probs(actions, old)
    new_lp = log_probs(actions, new)
    u = np.expm1(new_lp - old_lp)
    terms = ratio_terms(old_lp, new_lp, np.ones(128))
    np.testing.assert_allclose(terms["pair"], pairwise_u_quad(u), atol=1e-12)

    diag = joint_is_diagnostics(old_lp, new_lp, np.ones(128))
    assert diag["joint_is_valid"] is True
    assert 0.0 < diag["ess_fraction"] <= 1.0

    # Intentional extreme overflow detection
    huge_new = np.full((4, 8), 0.0)
    huge_old = np.full((4, 8), -200.0)
    diag_ov = joint_is_diagnostics(huge_old, huge_new, np.ones(4))
    assert diag_ov["joint_is_valid"] is False
    assert diag_ov["n_invalid"] == 4


def test_ratio_moments_recurrence_and_exp_bound():
    rng = np.random.default_rng(29)
    for n in (2, 4, 7):
        p = rng.uniform(0.2, 0.8, size=n)
        q = rng.uniform(0.2, 0.8, size=n)
        c = bernoulli_chi_squared(p, q)
        s, e2, hi = ratio_moments_recurrence(c)
        s_ref, e2_ref, hi_ref = _enum_ratio_moments(c)
        assert s == pytest.approx(s_ref, rel=1e-12, abs=1e-13)
        assert e2 == pytest.approx(e2_ref, rel=1e-12, abs=1e-13)
        assert hi == pytest.approx(hi_ref, rel=1e-12, abs=1e-13)
        assert hi >= 0.0
        assert hi <= higher_order_exp_bound(s) + 1e-15

    # Small-shift numerical stability check: S = 1e-7 -> exp(S) - 1 - S - S^2/2 = 1e-21 / 6
    s_small = 1e-7
    bnd = higher_order_exp_bound(s_small)
    assert bnd == pytest.approx((s_small ** 3) / 6.0, rel=1e-6)
    assert higher_order_exp_bound(0.0) == 0.0
    assert math.isinf(higher_order_exp_bound(800.0))


def test_functional_anova_remainder_bound_satisfied():
    rng = np.random.default_rng(41)
    for triple, fourway in [(0.0, 0.0), (2.0, 0.0), (1.5, 1.0)]:
        game = make_higher_order_game(6, "dense", coupling=1.5, triple=triple, rng=rng, fourway=fourway)
        old = rng.uniform(0.15, 0.85, size=6)
        new = matched_candidate(old, rng.normal(size=6), 0.15)
        orders = exact_orders_general(game, old, new)
        r3 = float(np.sum(orders[3:]))
        chi2 = bernoulli_chi_squared(old, new)
        _, _, higher = ratio_moments_recurrence(chi2)
        moms = game_moments_old(game, old)
        rhs = moms.anova_norm_ge3 * math.sqrt(higher)
        if triple == 0.0 and fourway == 0.0:
            assert abs(r3) == pytest.approx(0.0, abs=1e-12)
            assert rhs == pytest.approx(0.0, abs=1e-12)
        else:
            assert abs(r3) <= rhs + 1e-12
            assert rhs > 0.0
