"""Small-sample statistical inference, Holm-Bonferroni correction, and compute accounting helpers."""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

PRIMARY_ENDPOINTS: dict[str, str] = {
    "smax": "eval_win_rate",
    "hanabi": "eval_score",
    "mpe": "eval_return",
}


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluate continued fraction for regularized incomplete beta I_x(a, b)."""
    max_iter = 200
    eps = 3.0e-14
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_two_sided_p(t_abs: float, df: int) -> float:
    """Return exact two-sided p-value for |T| >= t_abs with `df` degrees of freedom."""
    if df <= 0 or not math.isfinite(t_abs):
        return float("nan")
    x = float(df) / (float(df) + float(t_abs) * float(t_abs))
    return float(min(1.0, max(0.0, _betainc(0.5 * float(df), 0.5, x))))


def student_t_ppf(prob: float, df: int) -> float:
    """Return critical value t such that P(T <= t) = prob for df >= 1."""
    if df <= 0 or not (0.0 < prob < 1.0):
        return float("nan")
    try:
        from scipy.stats import t as _scipy_t  # type: ignore

        return float(_scipy_t.ppf(prob, df=df))
    except Exception:
        pass
    if prob == 0.5:
        return 0.0
    if prob < 0.5:
        return -student_t_ppf(1.0 - prob, df)
    target_p = 2.0 * (1.0 - prob)  # two-sided tail
    lo, hi = 0.0, 1.0
    while student_t_two_sided_p(hi, df) > target_p and hi < 1e8:
        hi *= 2.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if student_t_two_sided_p(mid, df) > target_p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def summarize_seed_values(values: Sequence[float] | np.ndarray, *, confidence: float = 0.95) -> dict[str, Any]:
    """Summarize independent seed-level values with Student's t CI and individual seed list."""
    arr = np.asarray(list(values), dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    n = int(fin.size)
    if n == 0:
        return {
            "n_seeds": 0,
            "seed_values": [],
            "mean": float("nan"),
            "std": float("nan"),
            "se": float("nan"),
            "ci_level": confidence,
            "t_crit": float("nan"),
            "t_ci_low": float("nan"),
            "t_ci_high": float("nan"),
        }
    mean_v = float(np.mean(fin))
    if n == 1:
        return {
            "n_seeds": 1,
            "seed_values": [float(fin[0])],
            "mean": mean_v,
            "std": float("nan"),
            "se": float("nan"),
            "ci_level": confidence,
            "t_crit": float("nan"),
            "t_ci_low": float("nan"),
            "t_ci_high": float("nan"),
        }
    std_v = float(np.std(fin, ddof=1))
    se_v = float(std_v / math.sqrt(float(n)))
    t_crit = student_t_ppf(0.5 + 0.5 * confidence, df=n - 1)
    half = t_crit * se_v
    return {
        "n_seeds": n,
        "seed_values": [float(x) for x in fin],
        "mean": mean_v,
        "std": std_v,
        "se": se_v,
        "ci_level": confidence,
        "t_crit": t_crit,
        "t_ci_low": float(mean_v - half),
        "t_ci_high": float(mean_v + half),
    }


def bootstrap_paired_ci(
    diffs: Sequence[float] | np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Descriptive paired-difference percentile bootstrap with explicit small-sample caveat."""
    arr = np.asarray(list(diffs), dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    n = int(fin.size)
    if n < 2 or n_boot <= 0:
        return {
            "boot_ci_low": float("nan"),
            "boot_ci_high": float("nan"),
            "bootstrap_small_n_warning": True,
        }
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = np.mean(fin[idx], axis=1)
    alpha = 1.0 - confidence
    lo, hi = np.percentile(boot_means, [100.0 * 0.5 * alpha, 100.0 * (1.0 - 0.5 * alpha)])
    return {
        "boot_ci_low": float(lo),
        "boot_ci_high": float(hi),
        "bootstrap_small_n_warning": bool(n < 5),
    }


def paired_seed_comparison(
    treatment: Sequence[float] | np.ndarray,
    control: Sequence[float] | np.ndarray,
    *,
    confidence: float = 0.95,
    n_boot: int = 2000,
    seed: int = 0,
    equivalence_margin: float | None = None,
) -> dict[str, Any]:
    """Compute paired seed-difference Student's t inference, supplementary bootstrap, and claim guard."""
    a = np.asarray(list(treatment), dtype=np.float64)
    b = np.asarray(list(control), dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Mismatched paired lengths: {a.shape} vs {b.shape}")
    mask = np.isfinite(a) & np.isfinite(b)
    diffs = a[mask] - b[mask]
    summ = summarize_seed_values(diffs, confidence=confidence)
    boot = bootstrap_paired_ci(diffs, n_boot=n_boot, seed=seed, confidence=confidence)

    n = summ["n_seeds"]
    se = summ["se"]
    mean_d = summ["mean"]
    if n >= 2 and np.isfinite(se):
        if se == 0.0:
            t_stat = 0.0 if mean_d == 0.0 else math.copysign(float("inf"), mean_d)
            p_val = 1.0 if mean_d == 0.0 else 0.0
        else:
            t_stat = float(mean_d / se)
            p_val = student_t_two_sided_p(abs(t_stat), df=n - 1)
    else:
        t_stat = float("nan")
        p_val = float("nan")

    lo_t, hi_t = summ["t_ci_low"], summ["t_ci_high"]
    if not np.isfinite(lo_t) or not np.isfinite(hi_t):
        decision = "insufficient_seeds"
    elif lo_t > 0.0:
        decision = "treatment_greater"
    elif hi_t < 0.0:
        decision = "control_greater"
    elif equivalence_margin is not None and abs(lo_t) <= equivalence_margin and abs(hi_t) <= equivalence_margin:
        decision = "equivalent_within_margin"
    else:
        decision = "inconclusive_under_null"

    return {
        "n_paired": n,
        "paired_diffs": [float(x) for x in diffs],
        "mean_diff": mean_d,
        "std_diff": summ["std"],
        "se_diff": se,
        "t_stat": t_stat,
        "p_value": p_val,
        "t_ci_low": lo_t,
        "t_ci_high": hi_t,
        "boot_ci_low": boot["boot_ci_low"],
        "boot_ci_high": boot["boot_ci_high"],
        "bootstrap_small_n_warning": boot["bootstrap_small_n_warning"],
        "equivalence_margin": equivalence_margin,
        "claim_status": decision,
    }


def holm_bonferroni_adjust(p_values: Sequence[float]) -> list[float]:
    """Return Holm step-down adjusted p-values preserving original index order (NaNs preserved)."""
    n_total = len(p_values)
    adjusted = [float("nan")] * n_total
    valid = [(idx, float(p)) for idx, p in enumerate(p_values) if np.isfinite(p)]
    if not valid:
        return adjusted
    valid.sort(key=lambda pair: pair[1])
    m = len(valid)
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(valid):
        scaled = min(1.0, max(0.0, p_val * float(m - rank)))
        running_max = max(running_max, scaled)
        adjusted[orig_idx] = running_max
    return adjusted
