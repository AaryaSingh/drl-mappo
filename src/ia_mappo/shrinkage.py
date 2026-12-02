"""Adaptive, covariance-aware, fitted, and oracle interaction shrinkage estimators.

Practical inference code paths never access oracle quantities (`true_gain`,
`oracle_pair`, `oracle_remainder`, game parameters, or test labels). Oracle
reference coefficients live in dedicated explicitly labeled functions.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any
import numpy as np


@dataclass(frozen=True)
class PracticalShrinkageEstimate:
    """Inference-time estimate G_lambda = G1_hat + lambda * I2_hat with variance estimate."""

    gain_hat: float
    lam: float
    variance_hat: float
    se_hat: float


# ---- Practical shrinkage coefficients (inference-time safe; zero oracle inputs) ----


def lambda_fixed(val: float) -> float:
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        raise ValueError(f"Fixed lambda must lie in [0, 1], got {val}")
    return float(val)


def lambda_naive(i2_hat: float, sigma2_sq_hat: float) -> float:
    """Naive plug-in baseline: I2_hat^2 / (I2_hat^2 + sigma2_sq_hat)."""
    i2 = float(i2_hat)
    s2 = float(sigma2_sq_hat)
    if not (math.isfinite(i2) and math.isfinite(s2)) or s2 < 0.0:
        raise ValueError(f"Invalid inputs to lambda_naive: i2={i2}, sigma2_sq={s2}")
    denom = i2 * i2 + s2
    if denom <= 1e-30:
        return 0.0
    return float(np.clip((i2 * i2) / denom, 0.0, 1.0))


def lambda_positive_part(i2_hat: float, sigma2_sq_hat: float) -> float:
    """Positive-part moment shrinkage: signal2 / (signal2 + sigma2_sq_hat) == max(0, 1 - s2 / I2^2)."""
    i2 = float(i2_hat)
    s2 = float(sigma2_sq_hat)
    if not (math.isfinite(i2) and math.isfinite(s2)) or s2 < 0.0:
        raise ValueError(f"Invalid inputs to lambda_positive_part: i2={i2}, sigma2_sq={s2}")
    signal2 = max(0.0, i2 * i2 - s2)
    denom = signal2 + s2
    if denom <= 1e-30 or signal2 == 0.0:
        return 0.0
    return float(np.clip(signal2 / denom, 0.0, 1.0))


def lambda_cov_positive_part(i2_hat: float, sigma2_sq_hat: float, sigma12_hat: float) -> float:
    """Covariance-aware positive-part shrinkage: clip((signal2 - sigma12_hat) / (signal2 + sigma2_sq_hat), 0, 1)."""
    i2 = float(i2_hat)
    s2 = float(sigma2_sq_hat)
    s12 = float(sigma12_hat)
    if not (math.isfinite(i2) and math.isfinite(s2) and math.isfinite(s12)) or s2 < 0.0:
        raise ValueError(f"Invalid inputs to lambda_cov_positive_part: i2={i2}, s2={s2}, s12={s12}")
    signal2 = max(0.0, i2 * i2 - s2)
    denom = signal2 + s2
    if denom <= 1e-30:
        return 0.0
    return float(np.clip((signal2 - s12) / denom, 0.0, 1.0))


def vectorized_lambda_naive(i2_hat: np.ndarray, sigma2_sq_hat: np.ndarray) -> np.ndarray:
    i2 = np.asarray(i2_hat, dtype=np.float64)
    s2 = np.asarray(sigma2_sq_hat, dtype=np.float64)
    if not (np.isfinite(i2).all() and np.isfinite(s2).all()) or np.any(s2 < 0.0):
        raise ValueError("Invalid non-finite or negative variance inputs")
    num = i2 * i2
    denom = num + s2
    out = np.zeros_like(num, dtype=np.float64)
    mask = denom > 1e-30
    out[mask] = np.clip(num[mask] / denom[mask], 0.0, 1.0)
    return out


def vectorized_lambda_pp(i2_hat: np.ndarray, sigma2_sq_hat: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Vectorized positive-part moment shrinkage (alpha=1 is standard positive-part)."""
    i2 = np.asarray(i2_hat, dtype=np.float64)
    s2 = np.asarray(sigma2_sq_hat, dtype=np.float64)
    if not (np.isfinite(i2).all() and np.isfinite(s2).all()) or np.any(s2 < 0.0):
        raise ValueError("Invalid non-finite or negative variance inputs")
    if not math.isfinite(alpha) or alpha < 0.0:
        raise ValueError("alpha must be finite and non-negative")
    signal2 = np.maximum(0.0, i2 * i2 - alpha * s2)
    denom = signal2 + alpha * s2
    out = np.zeros_like(i2, dtype=np.float64)
    mask = (denom > 1e-30) & (signal2 > 0.0)
    out[mask] = np.clip(signal2[mask] / denom[mask], 0.0, 1.0)
    return out


def vectorized_lambda_cov_pp(
    i2_hat: np.ndarray,
    sigma2_sq_hat: np.ndarray,
    sigma12_hat: np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    """Vectorized covariance-aware positive-part shrinkage."""
    i2 = np.asarray(i2_hat, dtype=np.float64)
    s2 = np.asarray(sigma2_sq_hat, dtype=np.float64)
    s12 = np.asarray(sigma12_hat, dtype=np.float64)
    if not (np.isfinite(i2).all() and np.isfinite(s2).all() and np.isfinite(s12).all()) or np.any(s2 < 0.0):
        raise ValueError("Invalid non-finite or negative variance inputs")
    if not math.isfinite(alpha) or alpha < 0.0:
        raise ValueError("alpha must be finite and non-negative")
    signal2 = np.maximum(0.0, i2 * i2 - alpha * s2)
    denom = signal2 + s2
    out = np.zeros_like(i2, dtype=np.float64)
    mask = denom > 1e-30
    out[mask] = np.clip((signal2[mask] - s12[mask]) / denom[mask], 0.0, 1.0)
    return out


def estimated_combined_variance(
    sigma1_sq_hat: np.ndarray | float,
    sigma2_sq_hat: np.ndarray | float,
    sigma12_hat: np.ndarray | float,
    lam: np.ndarray | float,
) -> np.ndarray | float:
    """Plug-in variance estimate: sigma1_sq_hat + lambda^2 * sigma2_sq_hat + 2 * lambda * sigma12_hat."""
    var = np.asarray(sigma1_sq_hat, dtype=np.float64) + (np.asarray(lam, dtype=np.float64) ** 2) * np.asarray(
        sigma2_sq_hat, dtype=np.float64
    ) + 2.0 * np.asarray(lam, dtype=np.float64) * np.asarray(sigma12_hat, dtype=np.float64)
    clamped = np.maximum(0.0, var)
    if np.ndim(clamped) == 0:
        return float(clamped)
    return clamped


def predict_practical_shrinkage(
    g1_hat: float,
    i2_hat: float,
    sigma1_sq_hat: float,
    sigma2_sq_hat: float,
    sigma12_hat: float,
    method: str = "cov_pp",
    fixed_val: float = 1.0,
) -> PracticalShrinkageEstimate:
    """Inference-time shrinkage estimator with zero access to oracle/game/test quantities."""
    if not (math.isfinite(g1_hat) and math.isfinite(i2_hat) and math.isfinite(sigma1_sq_hat) and math.isfinite(sigma2_sq_hat) and math.isfinite(sigma12_hat)):
        raise ValueError("All estimator moment inputs must be finite")
    if sigma1_sq_hat < 0.0 or sigma2_sq_hat < 0.0:
        raise ValueError("Variances must be non-negative")

    if method == "fixed":
        lam = lambda_fixed(fixed_val)
    elif method == "naive":
        lam = lambda_naive(i2_hat, sigma2_sq_hat)
    elif method == "pp":
        lam = lambda_positive_part(i2_hat, sigma2_sq_hat)
    elif method == "cov_pp":
        lam = lambda_cov_positive_part(i2_hat, sigma2_sq_hat, sigma12_hat)
    else:
        raise ValueError(f"Unknown practical shrinkage method '{method}'")

    gain_hat = float(g1_hat + lam * i2_hat)
    var_hat = float(estimated_combined_variance(sigma1_sq_hat, sigma2_sq_hat, sigma12_hat, lam))
    return PracticalShrinkageEstimate(
        gain_hat=gain_hat,
        lam=lam,
        variance_hat=var_hat,
        se_hat=math.sqrt(var_hat),
    )


# ---- Training-set fitted shrinkage & inference-time adaptive gate ----


def fit_global_lambda(g1_hat: np.ndarray, i2_hat: np.ndarray, true_gain: np.ndarray) -> float:
    """Fit global fixed lambda* = clip(-mean((g1 - y) * i2) / mean(i2^2), 0, 1) on training data."""
    g1 = np.asarray(g1_hat, dtype=np.float64)
    i2 = np.asarray(i2_hat, dtype=np.float64)
    y = np.asarray(true_gain, dtype=np.float64)
    e1 = g1 - y
    denom = float(np.mean(i2 * i2))
    if denom <= 1e-30:
        return 0.0
    return float(np.clip(-np.mean(e1 * i2) / denom, 0.0, 1.0))


def fit_stratum_lambda(
    strata_keys: list[tuple[Any, ...]],
    g1_hat: np.ndarray,
    i2_hat: np.ndarray,
    true_gain: np.ndarray,
    min_rows: int = 4,
) -> tuple[dict[tuple[Any, ...], float], float]:
    """Fit stratum-specific lambda on training candidates (uses simulator-known metadata)."""
    g1 = np.asarray(g1_hat, dtype=np.float64)
    i2 = np.asarray(i2_hat, dtype=np.float64)
    y = np.asarray(true_gain, dtype=np.float64)
    global_lam = fit_global_lambda(g1, i2, y)

    grouped: dict[tuple[Any, ...], list[int]] = {}
    for idx, k in enumerate(strata_keys):
        grouped.setdefault(k, []).append(idx)

    out: dict[tuple[Any, ...], float] = {}
    for k, idxs in grouped.items():
        if len(idxs) < min_rows:
            out[k] = global_lam
        else:
            arr = np.asarray(idxs, dtype=np.int64)
            out[k] = fit_global_lambda(g1[arr], i2[arr], y[arr])
    return out, global_lam


def build_practical_gate_features(
    g1_hat: np.ndarray,
    i2_hat: np.ndarray,
    sigma1_sq_hat: np.ndarray,
    sigma2_sq_hat: np.ndarray,
    sigma12_hat: np.ndarray,
    team_kl: np.ndarray,
    agents: np.ndarray,
) -> np.ndarray:
    """Observable-only feature matrix for inference-time adaptive gate (zero oracle inputs)."""
    eps = 1e-18
    pp = vectorized_lambda_pp(i2_hat, sigma2_sq_hat, alpha=1.0)
    cpp = vectorized_lambda_cov_pp(i2_hat, sigma2_sq_hat, sigma12_hat, alpha=1.0)
    z2 = (i2_hat * i2_hat) / (sigma2_sq_hat + eps)
    denom_cov = np.sqrt(np.maximum(sigma1_sq_hat * sigma2_sq_hat, 0.0)) + eps
    corr12 = np.clip(sigma12_hat / denom_cov, -1.0, 1.0)
    return np.column_stack([
        np.ones_like(g1_hat, dtype=np.float64),
        pp,
        cpp,
        np.log1p(np.minimum(z2, 1e6)),
        corr12,
        np.log1p(np.maximum(team_kl, 0.0)),
        np.log(np.maximum(agents.astype(np.float64), 2.0)),
        np.sqrt(np.maximum(sigma2_sq_hat, 0.0)),
        np.abs(g1_hat),
    ])


# ---- Explicit Oracle Shrinkage Reference (NOT deployable; requires ground-truth moments) ----


def oracle_lambda_population(
    i2: float,
    r3: float,
    sigma2_sq: float,
    sigma12: float,
) -> float:
    """Exact constrained MSE-optimal oracle lambda: clip((I2*(I2+R3) - sigma12)/(I2^2 + sigma2_sq), 0, 1)."""
    i2_f = float(i2)
    r3_f = float(r3)
    s2_f = float(sigma2_sq)
    s12_f = float(sigma12)
    if s2_f < 0.0:
        raise ValueError("sigma2_sq must be non-negative")
    denom = i2_f * i2_f + s2_f
    if denom <= 1e-30:
        return 0.0
    num = i2_f * (i2_f + r3_f) - s12_f
    return float(np.clip(num / denom, 0.0, 1.0))


def oracle_mse_theoretical(
    i2: float,
    r3: float,
    sigma1_sq: float,
    sigma2_sq: float,
    sigma12: float,
    lam: float,
) -> float:
    """Exact theoretical conditional MSE(lambda) = ((1-lam)*I2 + R3)^2 + s1_sq + lam^2*s2_sq + 2*lam*s12."""
    bias = (1.0 - float(lam)) * float(i2) + float(r3)
    var = float(sigma1_sq) + (float(lam) ** 2) * float(sigma2_sq) + 2.0 * float(lam) * float(sigma12)
    return float(bias * bias + var)
