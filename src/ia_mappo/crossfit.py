"""Fold-size-aware two-fold cross-fitting and resampling SE helpers."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .moments import BatchMoments, batch_moments
from .shrinkage import (
    estimated_combined_variance,
    lambda_fixed,
    vectorized_lambda_cov_pp,
    vectorized_lambda_pp,
)


@dataclass(frozen=True)
class CrossFitResult:
    """Two-fold cross-fitted or same-batch shrinkage estimate."""

    gain_hat: float
    lam_eff: float
    lam_on_a: float
    lam_on_b: float
    b_a: int
    b_b: int
    se_plug_in: float


def shrinkage_from_fold_moments(
    i2_hat: float,
    v2: float,
    c12: float,
    b_fold: int,
    b_target: int,
    cov_aware: bool = True,
) -> float:
    """Section 8 cross-fitted shrinkage coefficient targeting sample size b_target from source b_fold."""
    if b_fold < 2 or b_target < 2:
        raise ValueError(f"Fold sample sizes must be >= 2, got b_fold={b_fold}, b_target={b_target}")
    if v2 < 0.0:
        raise ValueError("Per-transition variance v2 must be non-negative")
    sig2_fold = float(v2) / float(b_fold)
    sig2_target = float(v2) / float(b_target)
    sig12_target = (float(c12) / float(b_target)) if cov_aware else 0.0
    signal2 = max(0.0, float(i2_hat) ** 2 - sig2_fold)
    denom = signal2 + sig2_target
    if denom <= 1e-30:
        return 0.0
    if not cov_aware and signal2 == 0.0:
        return 0.0
    return float(np.clip((signal2 - sig12_target) / denom, 0.0, 1.0))


def crossfit_from_split_moments(
    mom_a: BatchMoments,
    mom_b: BatchMoments,
    mom_all: BatchMoments | None = None,
    mode: str = "cf_full",
    cov_aware: bool = True,
    fixed_lambda: float | None = None,
) -> CrossFitResult:
    """Evaluate same_batch, cf_half, cf_full, or fixed estimation from paired fold sufficient stats."""
    ba = mom_a.batch_size
    bb = mom_b.batch_size
    btot = ba + bb
    if ba < 2 or bb < 2:
        raise ValueError("Each fold must have at least 2 samples")

    if mode == "fixed":
        if fixed_lambda is None:
            raise ValueError("fixed_lambda must be provided when mode='fixed'")
        lam = lambda_fixed(fixed_lambda)
        lam_on_a = lam
        lam_on_b = lam
    elif mode == "same_batch":
        if mom_all is None:
            raise ValueError("mom_all must be provided for mode='same_batch'")
        lam_all = shrinkage_from_fold_moments(
            mom_all.i2_hat, mom_all.v2, mom_all.c12, b_fold=btot, b_target=btot, cov_aware=cov_aware
        )
        lam_on_a = lam_all
        lam_on_b = lam_all
    elif mode == "cf_half":
        # Lambda applied to fold A is estimated on fold B targeting B_A; reverse for fold B
        lam_on_a = shrinkage_from_fold_moments(
            mom_b.i2_hat, mom_b.v2, mom_b.c12, b_fold=bb, b_target=ba, cov_aware=cov_aware
        )
        lam_on_b = shrinkage_from_fold_moments(
            mom_a.i2_hat, mom_a.v2, mom_a.c12, b_fold=ba, b_target=bb, cov_aware=cov_aware
        )
    elif mode == "cf_full":
        # Lambda applied to fold A is estimated on fold B targeting combined B_A + B_B
        lam_on_a = shrinkage_from_fold_moments(
            mom_b.i2_hat, mom_b.v2, mom_b.c12, b_fold=bb, b_target=btot, cov_aware=cov_aware
        )
        lam_on_b = shrinkage_from_fold_moments(
            mom_a.i2_hat, mom_a.v2, mom_a.c12, b_fold=ba, b_target=btot, cov_aware=cov_aware
        )
    else:
        raise ValueError(f"Unknown cross-fitting mode '{mode}'")

    g_a = mom_a.g1_hat + lam_on_a * mom_a.i2_hat
    g_b = mom_b.g1_hat + lam_on_b * mom_b.i2_hat
    wa = float(ba) / float(btot)
    wb = float(bb) / float(btot)
    g_hat = wa * g_a + wb * g_b
    lam_eff = wa * lam_on_a + wb * lam_on_b

    if mode in ("fixed", "same_batch") and mom_all is not None:
        var_hat = float(
            estimated_combined_variance(
                mom_all.sigma1_sq_hat, mom_all.sigma2_sq_hat, mom_all.sigma12_hat, lam_eff
            )
        )
    else:
        var_a = float(
            estimated_combined_variance(mom_a.sigma1_sq_hat, mom_a.sigma2_sq_hat, mom_a.sigma12_hat, lam_on_a)
        )
        var_b = float(
            estimated_combined_variance(mom_b.sigma1_sq_hat, mom_b.sigma2_sq_hat, mom_b.sigma12_hat, lam_on_b)
        )
        var_hat = max(0.0, (wa * wa) * var_a + (wb * wb) * var_b)

    return CrossFitResult(
        gain_hat=float(g_hat),
        lam_eff=float(lam_eff),
        lam_on_a=float(lam_on_a),
        lam_on_b=float(lam_on_b),
        b_a=ba,
        b_b=bb,
        se_plug_in=math.sqrt(var_hat),
    )


def crossfit_shrinkage(
    x: np.ndarray,
    y: np.ndarray,
    mode: str = "cf_full",
    cov_aware: bool = True,
    fixed_lambda: float | None = None,
    frac_a: float = 0.5,
) -> CrossFitResult:
    """Split aligned IID transition arrays (X=A*U1, Y=A*U2) into disjoint folds and cross-fit."""
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    if x_arr.shape != y_arr.shape:
        raise ValueError("x and y must have identical shapes")
    b = int(x_arr.size)
    if b < 4:
        raise ValueError(f"Need at least 4 samples for two-fold cross-fitting, got {b}")
    if not (0.0 < frac_a < 1.0):
        raise ValueError(f"frac_a must lie strictly in (0, 1), got {frac_a}")

    b_a = int(round(frac_a * b))
    b_a = max(2, min(b - 2, b_a))
    mom_a = batch_moments(x_arr[:b_a], y_arr[:b_a])
    mom_b = batch_moments(x_arr[b_a:], y_arr[b_a:])
    mom_all = batch_moments(x_arr, y_arr)
    return crossfit_from_split_moments(
        mom_a=mom_a,
        mom_b=mom_b,
        mom_all=mom_all,
        mode=mode,
        cov_aware=cov_aware,
        fixed_lambda=fixed_lambda,
    )


def _vec_moments(xb: np.ndarray, yb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized mean/variance/covariance across axis=1 for bootstrap batch (K, B)."""
    b = float(xb.shape[1])
    mx = np.mean(xb, axis=1)
    my = np.mean(yb, axis=1)
    dx = xb - mx[:, None]
    dy = yb - my[:, None]
    denom = b - 1.0
    v2 = np.maximum(0.0, np.sum(dy * dy, axis=1) / denom)
    c12 = np.sum(dx * dy, axis=1) / denom
    return mx, my, v2, c12


def _vec_shrinkage_from_moments(
    i2_hat: np.ndarray,
    v2: np.ndarray,
    c12: np.ndarray,
    b_fold: int,
    b_target: int,
    cov_aware: bool,
) -> np.ndarray:
    sig2_fold = v2 / float(b_fold)
    sig2_tgt = v2 / float(b_target)
    sig12_tgt = (c12 / float(b_target)) if cov_aware else np.zeros_like(v2)
    signal2 = np.maximum(0.0, i2_hat * i2_hat - sig2_fold)
    denom = signal2 + sig2_tgt
    out = np.zeros_like(i2_hat, dtype=np.float64)
    mask = (denom > 1e-30) & ((signal2 > 0.0) if not cov_aware else np.ones_like(denom, dtype=bool))
    out[mask] = np.clip((signal2[mask] - sig12_tgt[mask]) / denom[mask], 0.0, 1.0)
    return out


def adaptive_bootstrap_se(
    x: np.ndarray,
    y: np.ndarray,
    mode: str = "cov_pp",
    n_boot: int = 200,
    seed: int = 0,
    frac_a: float = 0.5,
) -> float:
    """Vectorized transition-level bootstrap SE recomputing adaptive/cross-fitted lambda."""
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    if x_arr.shape != y_arr.shape or x_arr.size < 4:
        raise ValueError("Aligned x, y arrays with length >= 4 required")
    if mode not in ("pp", "cov_pp", "cf_half", "cf_full"):
        raise ValueError(f"Unsupported adaptive bootstrap mode '{mode}'")

    rng = np.random.default_rng(seed)
    n = int(x_arr.size)
    # Chunk bootstrap rows so memory stays bounded for large B=16384
    chunk = max(1, min(n_boot, 250_000 // max(n, 1)))
    vals = np.empty(n_boot, dtype=np.float64)
    b_a = max(2, min(n - 2, int(round(frac_a * n))))
    b_b = n - b_a
    wa = float(b_a) / float(n)
    wb = float(b_b) / float(n)

    pos = 0
    while pos < n_boot:
        k = min(chunk, n_boot - pos)
        idx = rng.integers(0, n, size=(k, n))
        xb = x_arr[idx]
        yb = y_arr[idx]
        if mode in ("pp", "cov_pp"):
            mx, my, v2, c12 = _vec_moments(xb, yb)
            s2 = v2 / float(n)
            if mode == "pp":
                lam = vectorized_lambda_pp(my, s2, alpha=1.0)
            else:
                lam = vectorized_lambda_cov_pp(my, s2, c12 / float(n), alpha=1.0)
            vals[pos : pos + k] = mx + lam * my
        else:
            mxa, mya, v2a, c12a = _vec_moments(xb[:, :b_a], yb[:, :b_a])
            mxb, myb, v2b, c12b = _vec_moments(xb[:, b_a:], yb[:, b_a:])
            b_tgt_a = b_a if mode == "cf_half" else n
            b_tgt_b = b_b if mode == "cf_half" else n
            lam_a = _vec_shrinkage_from_moments(myb, v2b, c12b, b_fold=b_b, b_target=b_tgt_a, cov_aware=True)
            lam_b = _vec_shrinkage_from_moments(mya, v2a, c12a, b_fold=b_a, b_target=b_tgt_b, cov_aware=True)
            vals[pos : pos + k] = wa * (mxa + lam_a * mya) + wb * (mxb + lam_b * myb)
        pos += k
    return float(np.std(vals, ddof=1))
