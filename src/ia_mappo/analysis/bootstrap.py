"""Candidate-cluster bootstrap utilities."""
from __future__ import annotations

import numpy as np


def make_bootstrap_weights(
    cell_ids: np.ndarray,
    n_boot: int,
    seed: int = 0,
    stratify_by_cell: bool = True,
) -> np.ndarray:
    """Draw candidate-cluster bootstrap multiplicities of shape (n_boot, n_candidates)."""
    n_cand = int(cell_ids.shape[0])
    rng = np.random.default_rng(seed)
    weights = np.zeros((n_boot, n_cand), dtype=np.float64)
    if n_boot <= 0:
        return weights

    groups = (
        [np.flatnonzero(cell_ids == c) for c in np.unique(cell_ids)]
        if stratify_by_cell
        else [np.arange(n_cand, dtype=np.int64)]
    )
    for idx in groups:
        k = int(idx.size)
        probs = np.full(k, 1.0 / k, dtype=np.float64)
        weights[:, idx] = rng.multinomial(k, probs, size=n_boot).astype(np.float64)
    return weights


def ci_bounds(samples: np.ndarray) -> tuple[float | None, float | None]:
    """Compute 95% percentile bootstrap interval ignoring undefined draws."""
    valid = samples[np.isfinite(samples)]
    if valid.size == 0:
        return None, None
    lo, hi = np.percentile(valid, [2.5, 97.5])
    return float(lo), float(hi)


def safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """Elementwise division returning NaN where denominator <= 0."""
    out = np.full_like(num, np.nan, dtype=np.float64)
    mask = den > 0
    out[mask] = num[mask] / den[mask]
    return out
