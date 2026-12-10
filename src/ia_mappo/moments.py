"""Numerically stable batch/streaming covariance, additive covariance oracle, and ratio moments."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class BatchMoments:
    """First-order and pairwise transition sample statistics for a batch of size B."""

    batch_size: int
    g1_hat: float
    i2_hat: float
    v1: float
    v2: float
    c12: float
    sigma1_sq_hat: float
    sigma2_sq_hat: float
    sigma12_hat: float


class PairedRunningStats:
    """Chan's parallel generalized Welford accumulator for paired (X, Y) transitions."""

    def __init__(self) -> None:
        self.n: int = 0
        self.mean_x: float = 0.0
        self.mean_y: float = 0.0
        self.m2_x: float = 0.0
        self.m2_y: float = 0.0
        self.c_xy: float = 0.0

    def update(self, x: np.ndarray, y: np.ndarray) -> None:
        x_arr = np.asarray(x, dtype=np.float64).ravel()
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        if x_arr.shape != y_arr.shape:
            raise ValueError("Paired arrays x and y must have identical shapes")
        nb = int(x_arr.size)
        if nb == 0:
            return
        if not (np.isfinite(x_arr).all() and np.isfinite(y_arr).all()):
            raise ValueError("Non-finite values passed to PairedRunningStats")

        mxb = float(np.mean(x_arr))
        myb = float(np.mean(y_arr))
        dxb = x_arr - mxb
        dyb = y_arr - myb
        m2xb = float(np.dot(dxb, dxb))
        m2yb = float(np.dot(dyb, dyb))
        cb = float(np.dot(dxb, dyb))

        if self.n == 0:
            self.n = nb
            self.mean_x = mxb
            self.mean_y = myb
            self.m2_x = m2xb
            self.m2_y = m2yb
            self.c_xy = cb
            return

        na = self.n
        n_tot = na + nb
        dx = mxb - self.mean_x
        dy = myb - self.mean_y
        scale = (na * nb) / float(n_tot)

        self.mean_x += dx * (nb / float(n_tot))
        self.mean_y += dy * (nb / float(n_tot))
        self.m2_x += m2xb + dx * dx * scale
        self.m2_y += m2yb + dy * dy * scale
        self.c_xy += cb + dx * dy * scale
        self.n = n_tot

    def finalize(self) -> BatchMoments:
        if self.n < 2:
            raise ValueError("At least 2 transitions are required to estimate ddof=1 sample variance/covariance")
        b = self.n
        denom = float(b - 1)
        v1_raw = self.m2_x / denom
        v2_raw = self.m2_y / denom
        c12_raw = self.c_xy / denom
        if v1_raw < -1e-12 or v2_raw < -1e-12:
            raise ValueError(f"Invalid negative sum-of-squares encountered: v1={v1_raw}, v2={v2_raw}")
        v1 = max(0.0, v1_raw)
        v2 = max(0.0, v2_raw)
        max_cov = math.sqrt(v1 * v2)
        if abs(c12_raw) > max_cov:
            if abs(c12_raw) - max_cov > 1e-10 * max(1.0, max_cov):
                raise ValueError(f"Sample covariance exceeds Cauchy-Schwarz bound: |{c12_raw}| > {max_cov}")
            c12 = math.copysign(max_cov, c12_raw)
        else:
            c12 = c12_raw
        return BatchMoments(
            batch_size=b,
            g1_hat=self.mean_x,
            i2_hat=self.mean_y,
            v1=v1,
            v2=v2,
            c12=c12,
            sigma1_sq_hat=v1 / float(b),
            sigma2_sq_hat=v2 / float(b),
            sigma12_hat=c12 / float(b),
        )


def batch_moments(g1_vals: np.ndarray, pair_vals: np.ndarray) -> BatchMoments:
    """Compute sample means, per-transition variances/covariance (ddof=1), and mean variances."""
    acc = PairedRunningStats()
    acc.update(g1_vals, pair_vals)
    return acc.finalize()


def pairwise_u_quad(u: np.ndarray) -> np.ndarray:
    """Quadratic-difference pairwise ratio sum 0.5 * (sum(u)^2 - sum(u^2)) for cross-checking prefix sum."""
    u_arr = np.asarray(u, dtype=np.float64)
    s1 = np.sum(u_arr, axis=-1)
    s2 = np.sum(u_arr * u_arr, axis=-1)
    return 0.5 * (s1 * s1 - s2)


def joint_is_diagnostics(
    old_logp: np.ndarray,
    new_logp: np.ndarray,
    advantage: np.ndarray,
    extreme_weight_threshold: float = 1e4,
) -> dict[str, float | int | bool]:
    """Monitor full joint importance-sampling weights for overflow, extreme weights, and ESS."""
    old = np.asarray(old_logp, dtype=np.float64)
    new = np.asarray(new_logp, dtype=np.float64)
    adv = np.asarray(advantage, dtype=np.float64)
    log_joint = np.sum(new - old, axis=-1)
    max_log_r = float(np.max(log_joint))
    with np.errstate(over="ignore", invalid="ignore"):
        r_joint = np.exp(log_joint)
        joint_vals = adv * (r_joint - 1.0)
    finite_mask = np.isfinite(r_joint) & np.isfinite(joint_vals)
    n_tot = int(log_joint.size)
    n_invalid = int((~finite_mask).sum())
    if n_invalid > 0:
        return {
            "joint_is_valid": False,
            "joint_is_mean": float("nan"),
            "joint_is_se": float("nan"),
            "max_log_joint_ratio": max_log_r,
            "max_joint_ratio": float("inf") if max_log_r > 709.0 else float(np.max(r_joint[finite_mask])) if finite_mask.any() else float("nan"),
            "extreme_weight_frac": float(np.mean((log_joint > math.log(extreme_weight_threshold)))),
            "ess_fraction": 0.0,
            "n_invalid": n_invalid,
        }
    sum_w = float(np.sum(r_joint))
    sum_w2 = float(np.sum(r_joint * r_joint))
    ess = (sum_w * sum_w / sum_w2) if sum_w2 > 0.0 and np.isfinite(sum_w2) else 0.0
    se = float(np.std(joint_vals, ddof=1) / math.sqrt(n_tot)) if n_tot >= 2 else 0.0
    return {
        "joint_is_valid": True,
        "joint_is_mean": float(np.mean(joint_vals)),
        "joint_is_se": se,
        "max_log_joint_ratio": max_log_r,
        "max_joint_ratio": float(np.max(r_joint)),
        "extreme_weight_frac": float(np.mean(r_joint > extreme_weight_threshold)),
        "ess_fraction": float(ess / n_tot) if n_tot > 0 else 0.0,
        "n_invalid": 0,
    }


def _validate_additive_inputs(p: np.ndarray, q: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p_arr = np.asarray(p, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    w_arr = np.asarray(w, dtype=np.float64)
    if p_arr.ndim != 1 or q_arr.shape != p_arr.shape or w_arr.shape != p_arr.shape:
        raise ValueError("p, q, and w must be 1D arrays of equal length")
    if p_arr.size < 1:
        raise ValueError("Need at least 1 agent")
    if not (np.isfinite(p_arr).all() and np.isfinite(q_arr).all() and np.isfinite(w_arr).all()):
        raise ValueError("Non-finite inputs to additive_covariance")
    if np.any((p_arr <= 0.0) | (p_arr >= 1.0)):
        raise ValueError("Old probabilities p must lie strictly in (0, 1)")
    if np.any((q_arr < 0.0) | (q_arr > 1.0)):
        raise ValueError("New probabilities q must lie in [0, 1]")
    return p_arr, q_arr, w_arr


def spin_to_action_weights(spin_coeffs: np.ndarray, reward_std: float = 1.0) -> np.ndarray:
    """Convert spin s_i = 2 a_i - 1 additive coefficients c_i to Bernoulli action gaps w_i = 2 c_i / reward_std."""
    c_arr = np.asarray(spin_coeffs, dtype=np.float64)
    if not np.isfinite(c_arr).all() or not np.isfinite(reward_std) or reward_std <= 0.0:
        raise ValueError("spin_coeffs must be finite and reward_std must be > 0")
    return (2.0 / float(reward_std)) * c_arr


def additive_covariance(p: np.ndarray, q: np.ndarray, w: np.ndarray) -> float:
    """Exact O(N) analytical per-transition Cov_old(A * U1, A * U2) for additive Bernoulli games."""
    p_arr, q_arr, w_arr = _validate_additive_inputs(p, q, w)
    delta = q_arr - p_arr
    x = (delta ** 2) / (p_arr * (1.0 - p_arr))
    y = (w_arr ** 2) * delta * (1.0 - 2.0 * p_arr)
    z = w_arr * (1.0 - 2.0 * p_arr)
    t = w_arr * delta
    return float(np.sum(x * ((y.sum() - y) + 2.0 * z * (t.sum() - t))))


def additive_covariance_naive(p: np.ndarray, q: np.ndarray, w: np.ndarray) -> float:
    """Explicit O(N^2) double-sum reference for Cov_old(A * U1, A * U2) in additive Bernoulli games."""
    p_arr, q_arr, w_arr = _validate_additive_inputs(p, q, w)
    delta = q_arr - p_arr
    n = p_arr.size
    total = 0.0
    for i in range(n):
        xi = (delta[i] ** 2) / (p_arr[i] * (1.0 - p_arr[i]))
        zi = w_arr[i] * (1.0 - 2.0 * p_arr[i])
        for j in range(n):
            if i == j:
                continue
            yj = (w_arr[j] ** 2) * delta[j] * (1.0 - 2.0 * p_arr[j])
            tj = w_arr[j] * delta[j]
            total += xi * (yj + 2.0 * zi * tj)
    return float(total)


def bernoulli_chi_squared(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Exact per-agent chi-squared divergence chi^2(q_i || p_i) = (q_i - p_i)^2 / (p_i (1 - p_i))."""
    p_arr = np.asarray(p, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    if p_arr.shape != q_arr.shape or not (np.isfinite(p_arr).all() and np.isfinite(q_arr).all()):
        raise ValueError("p and q must be finite arrays of identical shape")
    if np.any((p_arr <= 0.0) | (p_arr >= 1.0)) or np.any((q_arr < 0.0) | (q_arr > 1.0)):
        raise ValueError("Old probabilities must lie strictly in (0, 1) and new probabilities in [0, 1]")
    return ((q_arr - p_arr) ** 2) / (p_arr * (1.0 - p_arr))


def ratio_moments_recurrence(chi_squared: np.ndarray) -> tuple[float, float, float]:
    """Exact O(N) cancellation-free recurrence returning (S = sum c_i, E[U2^2], E[U>=3^2])."""
    arr = np.asarray(chi_squared, dtype=np.float64).ravel()
    if not np.isfinite(arr).all():
        raise ValueError("chi_squared must contain only finite values")
    if np.any(arr < -1e-15):
        raise ValueError("chi_squared values must be non-negative")
    e1 = 0.0
    e2 = 0.0
    higher = 0.0
    for c_raw in arr:
        c = max(0.0, float(c_raw))
        higher = (1.0 + c) * higher + c * e2
        e2 += c * e1
        e1 += c
    return float(e1), float(e2), float(max(0.0, higher))


def higher_order_exp_bound(s_total: float) -> float:
    """Numerically stable evaluation of exp(S) - 1 - S - S^2 / 2."""
    s = float(s_total)
    if not math.isfinite(s) or s < 0.0:
        raise ValueError(f"S must be finite and non-negative, got {s_total}")
    if s == 0.0:
        return 0.0
    if s > 709.0:
        return float("inf")
    if s < 0.1:
        # Taylor series sum_{k>=3} S^k / k! avoids catastrophic cancellation near 0
        term = (s ** 3) / 6.0
        total = term
        k = 4
        while abs(term) > 1e-18 * max(1.0, total) and k <= 64:
            term *= s / float(k)
            total += term
            k += 1
        return float(max(0.0, total))
    return float(max(0.0, math.expm1(s) - s - 0.5 * s * s))
