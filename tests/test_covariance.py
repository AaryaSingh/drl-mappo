from itertools import product
import numpy as np
import pytest

from ia_mappo.estimators import ratio_terms
from ia_mappo.games import Game
from ia_mappo.moments import (
    PairedRunningStats,
    additive_covariance,
    additive_covariance_naive,
    batch_moments,
    spin_to_action_weights,
)
from ia_mappo.normalization import normalize_game_unit_variance
from ia_mappo.policies import log_probs


def _enumerate_additive_cov(p: np.ndarray, q: np.ndarray, w: np.ndarray) -> float:
    n = p.size
    a = np.array(list(product([0, 1], repeat=n)))
    log_old = log_probs(a, p)
    log_new = log_probs(a, q)
    probs_old = np.exp(np.sum(log_old, axis=1))
    adv = (a - p) @ w
    terms = ratio_terms(log_old, log_new, adv)
    x = terms["g1"]
    y = terms["pair"]
    ex = float(probs_old @ x)
    ey = float(probs_old @ y)
    return float(probs_old @ ((x - ex) * (y - ey)))


def test_batch_and_streaming_covariance_exact():
    rng = np.random.default_rng(5)
    x = 1e5 + rng.normal(0.0, 0.3, size=300)
    y = -2e4 + 0.5 * (x - 1e5) + rng.normal(0.0, 0.4, size=300)
    mom = batch_moments(x, y)
    cov_mat = np.cov(x, y, ddof=1)
    b = 300
    assert mom.batch_size == b
    assert mom.v1 == pytest.approx(cov_mat[0, 0], rel=1e-12)
    assert mom.v2 == pytest.approx(cov_mat[1, 1], rel=1e-12)
    assert mom.c12 == pytest.approx(cov_mat[0, 1], rel=1e-12)
    assert mom.sigma12_hat == pytest.approx(cov_mat[0, 1] / b, rel=1e-12)

    acc = PairedRunningStats()
    for sl in (slice(0, 73), slice(73, 190), slice(190, 300)):
        acc.update(x[sl], y[sl])
    mom_stream = acc.finalize()
    assert mom_stream.g1_hat == pytest.approx(mom.g1_hat, rel=1e-12)
    assert mom_stream.i2_hat == pytest.approx(mom.i2_hat, rel=1e-12)
    assert mom_stream.v2 == pytest.approx(mom.v2, rel=1e-11)
    assert mom_stream.c12 == pytest.approx(mom.c12, rel=1e-11)


def test_analytical_additive_cov_matches_double_sum_and_enumeration():
    rng = np.random.default_rng(14)
    for n in (2, 4, 5):
        p = rng.uniform(0.15, 0.85, size=n)
        q = np.clip(p + rng.uniform(-0.12, 0.12, size=n), 0.05, 0.95)
        w = rng.normal(0.0, 1.5, size=n)
        cov_on = additive_covariance(p, q, w)
        cov_quad = additive_covariance_naive(p, q, w)
        cov_enum = _enumerate_additive_cov(p, q, w)
        assert cov_on == pytest.approx(cov_quad, abs=1e-12)
        assert cov_on == pytest.approx(cov_enum, abs=1e-12)


def test_additive_covariance_four_regimes_and_norm_scaling():
    rng = np.random.default_rng(21)
    n = 16
    c_spin = rng.choice([-1.0, 1.0], size=n) * rng.uniform(0.5, 1.5, size=n)
    w = spin_to_action_weights(c_spin)

    # 1. Uniform old policies -> exact 0
    p_unif = np.full(n, 0.5)
    q_unif = np.clip(p_unif + 0.05 * np.sign(w), 0.1, 0.9)
    assert additive_covariance(p_unif, q_unif, w) == pytest.approx(0.0, abs=1e-14)

    # 2. Reward-aligned skewed policies with strictly improving updates -> strictly negative
    p_aligned = np.where(w > 0.0, rng.uniform(0.7, 0.9, size=n), rng.uniform(0.1, 0.3, size=n))
    q_aligned = np.clip(p_aligned + rng.uniform(0.02, 0.06, size=n) * np.sign(w), 0.05, 0.95)
    assert np.all(w * (q_aligned - p_aligned) > 0.0)
    cov_aligned = additive_covariance(p_aligned, q_aligned, w)
    assert cov_aligned < -1e-6

    # 3. Reward-opposed skewed policies with strictly improving updates -> strictly positive
    p_opposed = np.where(w > 0.0, rng.uniform(0.1, 0.3, size=n), rng.uniform(0.7, 0.9, size=n))
    q_opposed = np.clip(p_opposed + rng.uniform(0.02, 0.06, size=n) * np.sign(w), 0.05, 0.95)
    assert np.all(w * (q_opposed - p_opposed) > 0.0)
    cov_opposed = additive_covariance(p_opposed, q_opposed, w)
    assert cov_opposed > 1e-6

    # 4. Normalization scaling law: Cov scales by 1 / Var_old(R) = 1 / reward_std^2
    game = Game(n, tuple(((i,), float(c_spin[i])) for i in range(n)))
    norm_game, moms, _ = normalize_game_unit_variance(game, p_aligned)
    w_norm = spin_to_action_weights(c_spin, reward_std=moms.std)
    cov_norm = additive_covariance(p_aligned, q_aligned, w_norm)
    assert cov_norm == pytest.approx(cov_aligned / (moms.std ** 2), rel=1e-12)
    # Also check via Monte Carlo at modest N=4 against analytical covariance
    p4 = p_aligned[:4]
    q4 = q_aligned[:4]
    w4 = w[:4]
    actions = rng.random((40_000, 4)) < p4
    adv4 = (actions - p4) @ w4
    terms = ratio_terms(log_probs(actions, p4), log_probs(actions, q4), adv4)
    emp_cov = batch_moments(terms["g1"], terms["pair"]).c12
    assert emp_cov == pytest.approx(additive_covariance(p4, q4, w4), rel=0.08, abs=0.05)
