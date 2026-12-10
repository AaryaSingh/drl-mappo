import numpy as np
import pytest

from ia_mappo.crossfit import (
    adaptive_bootstrap_se,
    crossfit_from_split_moments,
    crossfit_shrinkage,
    shrinkage_from_fold_moments,
)
from ia_mappo.moments import BatchMoments, batch_moments


def test_adaptive_bootstrap_se_positive_and_finite():
    rng = np.random.default_rng(77)
    x = rng.normal(0.1, 0.4, size=128)
    y = -0.2 * x + rng.normal(0.05, 0.3, size=128)
    for m in ("pp", "cov_pp", "cf_half", "cf_full"):
        se = adaptive_bootstrap_se(x, y, mode=m, n_boot=60, seed=5)
        assert np.isfinite(se) and se > 0.0


def test_crossfit_fold_sizes_and_same_batch_recovery():
    # Analytical check of B_fold vs B_target in shrinkage_from_fold_moments
    i2 = 0.25
    v2 = 4.0
    c12 = -1.0
    # With B_fold=64, sigma2_fold = 4/64 = 0.0625, I2^2 = 0.0625 -> signal2 = 0 (exact float64)
    # Non-cov cf_half gives 0; cov-aware targets B_target=100 -> -(-1/100)/(4/100) = 0.25
    assert shrinkage_from_fold_moments(i2, v2, c12, b_fold=64, b_target=100, cov_aware=False) == 0.0
    assert shrinkage_from_fold_moments(i2, v2, c12, b_fold=64, b_target=100, cov_aware=True) == pytest.approx(0.25)

    # With B_fold=100, v2=2.0 -> sigma2_fold = 0.02, I2=0.20 -> signal2 ≈ 0.02
    i2_b = 0.20
    v2_b = 2.0
    lam_half = shrinkage_from_fold_moments(i2_b, v2_b, c12=0.0, b_fold=100, b_target=100, cov_aware=False)
    lam_full = shrinkage_from_fold_moments(i2_b, v2_b, c12=0.0, b_fold=100, b_target=200, cov_aware=False)
    # 0.02 / (0.02 + 0.02) = 0.50 vs 0.02 / (0.02 + 0.01) = 2/3
    assert lam_half == pytest.approx(0.5)
    assert lam_full == pytest.approx(2.0 / 3.0)

    # Verify CF-half and CF-full on unequal folds target exact evaluation/combined sizes
    mom_a = BatchMoments(30, 0.5, 0.2, 1.0, 2.0, -0.4, 1.0 / 30, 2.0 / 30, -0.4 / 30)
    mom_b = BatchMoments(70, 0.4, 0.25, 1.0, 2.0, -0.4, 1.0 / 70, 2.0 / 70, -0.4 / 70)
    res_h = crossfit_from_split_moments(mom_a, mom_b, mode="cf_half", cov_aware=True)
    res_f = crossfit_from_split_moments(mom_a, mom_b, mode="cf_full", cov_aware=True)
    expected_la_h = shrinkage_from_fold_moments(0.25, 2.0, -0.4, b_fold=70, b_target=30, cov_aware=True)
    expected_la_f = shrinkage_from_fold_moments(0.25, 2.0, -0.4, b_fold=70, b_target=100, cov_aware=True)
    assert res_h.lam_on_a == pytest.approx(expected_la_h)
    assert res_f.lam_on_a == pytest.approx(expected_la_f)


def test_crossfit_unequal_weighting_fixed_endpoint_and_no_leakage():
    rng = np.random.default_rng(33)
    x = rng.normal(0.3, 0.2, size=100)
    y = rng.normal(0.15, 0.25, size=100)

    # Fixed coefficient on unequal split equals full-batch fixed estimator
    for frac in (0.2, 0.5, 0.75):
        res_fixed = crossfit_shrinkage(x, y, mode="fixed", fixed_lambda=0.4, frac_a=frac)
        full_val = float(np.mean(x + 0.4 * y))
        assert res_fixed.gain_hat == pytest.approx(full_val, abs=1e-13)

    # Unequal fold weighting differs from unweighted average (G_A + G_B)/2
    res_cf = crossfit_shrinkage(x, y, mode="cf_full", cov_aware=True, frac_a=0.2)
    mom_a = batch_moments(x[:20], y[:20])
    mom_b = batch_moments(x[20:], y[20:])
    g_a = mom_a.g1_hat + res_cf.lam_on_a * mom_a.i2_hat
    g_b = mom_b.g1_hat + res_cf.lam_on_b * mom_b.i2_hat
    weighted = 0.2 * g_a + 0.8 * g_b
    unweighted = 0.5 * (g_a + g_b)
    assert res_cf.gain_hat == pytest.approx(weighted, abs=1e-14)
    assert abs(weighted - unweighted) > 1e-4

    # Zero leakage: modifying fold A does NOT alter lam_on_a (computed strictly from fold B),
    # and modifying fold B does NOT alter lam_on_b (computed strictly from fold A).
    x_mod_a = x.copy()
    y_mod_a = y.copy()
    x_mod_a[:20] += 5.0
    y_mod_a[:20] -= 3.0
    res_mod_a = crossfit_shrinkage(x_mod_a, y_mod_a, mode="cf_full", cov_aware=True, frac_a=0.2)
    assert res_mod_a.lam_on_a == pytest.approx(res_cf.lam_on_a, abs=1e-15)
    assert res_mod_a.lam_on_b != pytest.approx(res_cf.lam_on_b, abs=1e-6)
