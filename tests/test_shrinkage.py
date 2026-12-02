import math
import inspect
import numpy as np
import pytest

from ia_mappo.crossfit import crossfit_shrinkage
from ia_mappo.moments import batch_moments
from ia_mappo.shrinkage import (
    build_practical_gate_features,
    lambda_cov_positive_part,
    lambda_fixed,
    lambda_naive,
    lambda_positive_part,
    oracle_lambda_population,
    oracle_mse_theoretical,
    predict_practical_shrinkage,
)


def test_shrinkage_bounds_zero_denom_and_invalid_inputs():
    assert lambda_naive(0.0, 0.0) == 0.0
    assert lambda_positive_part(0.0, 0.0) == 0.0
    assert lambda_cov_positive_part(0.0, 0.0, 0.0) == 0.0
    assert lambda_fixed(0.0) == 0.0
    assert lambda_fixed(1.0) == 1.0

    for i2 in (-2.0, -0.05, 0.0, 0.05, 2.0):
        for s2 in (0.0, 1e-6, 0.1, 10.0):
            for s12 in (-0.5, 0.0, 0.5):
                for val in (
                    lambda_naive(i2, s2),
                    lambda_positive_part(i2, s2),
                    lambda_cov_positive_part(i2, s2, s12),
                ):
                    assert 0.0 <= val <= 1.0

    with pytest.raises(ValueError):
        lambda_fixed(-0.1)
    with pytest.raises(ValueError):
        lambda_fixed(1.1)
    with pytest.raises(ValueError):
        lambda_positive_part(float("nan"), 0.1)
    with pytest.raises(ValueError):
        lambda_cov_positive_part(0.1, -1e-3, 0.0)


def test_positive_part_threshold_and_equivalence():
    s2 = 0.0625  # exact in IEEE-754 float64 (0.25^2)
    # Exactly at and below threshold |I2| <= sqrt(s2) = 0.25 -> lambda_pp == 0
    assert lambda_positive_part(0.24, s2) == 0.0
    assert lambda_positive_part(0.25, s2) == 0.0
    assert lambda_positive_part(0.20, 0.04) == pytest.approx(0.0, abs=1e-15)
    # Above threshold, two algebraic forms agree
    for i2 in (0.26, 0.35, -0.5, 1.2):
        expected = max(0.0, 1.0 - s2 / (i2 * i2))
        assert lambda_positive_part(i2, s2) == pytest.approx(expected, abs=1e-14)
        assert lambda_positive_part(i2, s2) > 0.0


def test_naive_noise_expectation_and_endpoints():
    rng = np.random.default_rng(7)
    z = rng.normal(0.0, 1.0, size=50_000)
    vals = np.array([lambda_naive(zi, 1.0) for zi in z])
    # Exact expectation under Z ~ N(0, 1) of Z^2 / (Z^2 + 1) is ~ 0.34432
    assert float(np.mean(vals)) == pytest.approx(0.34432, abs=0.008)

    est0 = predict_practical_shrinkage(0.3, -0.1, 0.01, 0.02, -0.005, method="fixed", fixed_val=0.0)
    est1 = predict_practical_shrinkage(0.3, -0.1, 0.01, 0.02, -0.005, method="fixed", fixed_val=1.0)
    assert est0.gain_hat == pytest.approx(0.3)
    assert est1.gain_hat == pytest.approx(0.2)


def test_same_batch_cov_pp_equivalence():
    rng = np.random.default_rng(11)
    x = 0.2 + rng.normal(0.0, 0.4, size=256)
    y = -0.15 * (x - 0.2) + 0.08 + rng.normal(0.0, 0.2, size=256)
    mom = batch_moments(x, y)
    p_est = predict_practical_shrinkage(
        mom.g1_hat, mom.i2_hat, mom.sigma1_sq_hat, mom.sigma2_sq_hat, mom.sigma12_hat, method="cov_pp"
    )
    cf_same = crossfit_shrinkage(x, y, mode="same_batch", cov_aware=True)
    assert cf_same.gain_hat == pytest.approx(p_est.gain_hat, abs=1e-14)
    assert cf_same.lam_eff == pytest.approx(p_est.lam, abs=1e-14)
    assert cf_same.se_plug_in == pytest.approx(p_est.se_hat, abs=1e-14)


def test_oracle_coefficient_matches_bruteforce_mse_min():
    grid = np.linspace(0.0, 1.0, 2001)
    cases = [
        (0.25, 0.0, 0.05, 0.03, 0.0),          # pure SNR^2 / (1 + SNR^2)
        (0.25, -0.15, 0.05, 0.03, -0.01),      # constructive/destructive interference + cov
        (0.0, 0.0, 0.04, 0.02, -0.012),        # pure control-variate regime (I2=R3=0)
        (-0.3, -0.1, 0.02, 0.01, 0.02),        # hits upper clamp 1.0 or lower clamp 0.0
        (0.1, -0.35, 0.05, 0.04, 0.015),       # I2*(I2+R3) < 0 -> pushes below 0 -> clamp 0.0
        (0.0, 0.1, 0.02, 0.0, 0.0),            # zero denominator
    ]
    for i2, r3, s1_sq, s2_sq, s12 in cases:
        lam_opt = oracle_lambda_population(i2, r3, s2_sq, s12)
        mses = [oracle_mse_theoretical(i2, r3, s1_sq, s2_sq, s12, float(l)) for l in grid]
        best_mse = min(mses)
        assert oracle_mse_theoretical(i2, r3, s1_sq, s2_sq, s12, lam_opt) <= best_mse + 1e-6


def test_practical_inference_isolation_from_oracle_fields():
    sig_pred = inspect.signature(predict_practical_shrinkage)
    sig_feat = inspect.signature(build_practical_gate_features)
    forbidden = {"true_gain", "oracle_g1", "oracle_pair", "oracle_g2", "oracle_remainder", "r3", "game"}
    assert not (set(sig_pred.parameters) & forbidden)
    assert not (set(sig_feat.parameters) & forbidden)
