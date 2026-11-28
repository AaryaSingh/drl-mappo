"""Bernoulli policies and KL-matched candidate construction."""
import numpy as np


def sigmoid(x):
    return np.exp(-np.logaddexp(0.0, -np.asarray(x)))


def team_kl(old, new):
    old, new = np.asarray(old), np.asarray(new)
    if old.shape != new.shape or not ((old > 0).all() and (old < 1).all()
                                     and (new > 0).all() and (new < 1).all()):
        raise ValueError("matching strictly interior probabilities required")
    return float(np.sum(old * (np.log(old) - np.log(new)) +
                        (1-old) * (np.log1p(-old) - np.log1p(-new))))


def matched_candidate(old, direction, budget):
    """Move in logit space, bisect to match KL(old || candidate)."""
    old = np.asarray(old, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)
    if old.shape != direction.shape or not np.isfinite(direction).all() or not np.isfinite(budget) or budget < 0:
        raise ValueError("invalid direction or budget")
    team_kl(old, old)
    if budget == 0:
        return old.copy()
    norm = np.linalg.norm(direction)
    if norm == 0:
        raise ValueError("zero direction")
    direction = direction / norm
    logits = np.log(old) - np.log1p(-old)

    def candidate(step):
        return np.clip(sigmoid(logits + step * direction), 1e-12, 1 - 1e-12)

    lo, hi = 0.0, 1.0
    while team_kl(old, candidate(hi)) < budget:
        hi *= 2
        if hi > 1e6:
            raise ValueError("KL budget unattainable")
    for _ in range(60):
        mid = (lo + hi) / 2
        if team_kl(old, candidate(mid)) < budget:
            lo = mid
        else:
            hi = mid
    return candidate((lo + hi) / 2)


def log_probs(actions, p):
    return np.where(actions == 1, np.log(p), np.log1p(-p))
