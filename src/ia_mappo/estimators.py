"""Importance-ratio diagnostics on aligned joint transitions."""
import numpy as np


def ratio_terms(old_logp, new_logp, advantage, active=None):
    """Return per-transition G1, pairwise correction, G2 and exact joint IS.

    Log probabilities: (..., agents); advantage: (...) shared team value.
    Inactive agents contribute identity ratios. No clipping or normalization.
    Exact means exact *ratio*, not zero-variance estimated expectation.
    """
    old = np.asarray(old_logp, dtype=np.float64)
    new = np.asarray(new_logp, dtype=np.float64)
    adv = np.asarray(advantage, dtype=np.float64)
    if old.shape != new.shape or old.ndim < 1 or old.shape[:-1] != adv.shape:
        raise ValueError("expected aligned (..., agents) logp and (...) advantage")
    if active is None:
        active = np.ones(old.shape, dtype=bool)
    active = np.asarray(active, dtype=bool)
    if active.shape != old.shape:
        raise ValueError("active mask shape mismatch")
    if not (np.isfinite(old[active]).all() and np.isfinite(new[active]).all()
            and np.isfinite(adv).all()):
        raise ValueError("active log probabilities and advantages must be finite")
    log_r = np.zeros_like(old)
    np.subtract(new, old, out=log_r, where=active)
    with np.errstate(over="raise", invalid="raise"):
        u = np.expm1(log_r)
        # Prefix sums avoid subtracting nearly equal squared sums.
        prefix = np.cumsum(u, axis=-1)[..., :-1]
        first = adv * np.sum(u, axis=-1)
        pair = adv * np.sum(prefix * u[..., 1:], axis=-1)
        joint = adv * np.expm1(np.sum(log_r, axis=-1))
    return {"g1": first, "pair": pair, "g2": first + pair, "joint_is": joint}
