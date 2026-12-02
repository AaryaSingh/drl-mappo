"""Polynomial-time centered-spin expansion, exact reward normalization, and functional ANOVA moments."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable
import numpy as np

from .games import Game, make_game


class ZeroVarianceGameError(ValueError):
    """Raised when unit-variance normalization is requested on a degenerate zero-variance game."""


@dataclass(frozen=True)
class GameMomentsOld:
    """Exact old-policy moments and functional ANOVA decomposition for a multilinear spin game."""

    mean: float
    variance: float
    std: float
    zero_variance: bool
    anova_var_by_order: dict[int, float]
    anova_norm_ge3: float


def _validate_old_probs(n: int, old: np.ndarray) -> np.ndarray:
    p = np.asarray(old, dtype=np.float64)
    if p.shape != (n,):
        raise ValueError(f"Expected policy shape ({n},), got {p.shape}")
    if not np.isfinite(p).all() or np.any((p <= 0.0) | (p >= 1.0)):
        raise ValueError("Old policy probabilities must be finite and strictly in (0, 1)")
    return p


def centered_spin_expansion(game: Game, old: np.ndarray) -> dict[tuple[int, ...], float]:
    """Expand multilinear spin game into centered variables z_i = s_i - (2*p_i - 1) in poly time.

    Each factor of order k expands into at most 2^k subsets; identical subsets across
    overlapping factors are aggregated before computing squared norms.
    """
    p = _validate_old_probs(game.n, old)
    m = 2.0 * p - 1.0
    coeffs: dict[tuple[int, ...], float] = {}

    for ids, weight in game.terms:
        sub: dict[tuple[int, ...], float] = {(): float(weight)}
        for idx in ids:
            mi = float(m[idx])
            nxt: dict[tuple[int, ...], float] = {}
            for key, coeff in sub.items():
                nxt[key] = nxt.get(key, 0.0) + coeff * mi
                key_with = tuple(sorted((*key, idx)))
                nxt[key_with] = nxt.get(key_with, 0.0) + coeff
            sub = nxt
        for key, coeff in sub.items():
            coeffs[key] = coeffs.get(key, 0.0) + coeff
    return coeffs


def game_moments_old(game: Game, old: np.ndarray, tol: float = 1e-14) -> GameMomentsOld:
    """Compute exact E_old[R], Var_old(R), and ANOVA order variances without 2^N enumeration."""
    p = _validate_old_probs(game.n, old)
    var_z = 4.0 * p * (1.0 - p)
    coeffs = centered_spin_expansion(game, p)
    mean = float(coeffs.get((), 0.0))

    anova_var: dict[int, float] = {}
    for subset, alpha in coeffs.items():
        if not subset or abs(alpha) == 0.0:
            continue
        order = len(subset)
        prod_var = 1.0
        for idx in subset:
            prod_var *= float(var_z[idx])
        anova_var[order] = anova_var.get(order, 0.0) + float((alpha * alpha) * prod_var)

    total_var = float(sum(anova_var.values()))
    zero_var = total_var <= tol
    std = math.sqrt(total_var) if total_var > 0.0 else 0.0
    ge3_var = float(sum(v for k, v in anova_var.items() if k >= 3))
    return GameMomentsOld(
        mean=mean,
        variance=total_var,
        std=std,
        zero_variance=zero_var,
        anova_var_by_order=anova_var,
        anova_norm_ge3=math.sqrt(max(0.0, ge3_var)),
    )


def normalize_game_unit_variance(
    game: Game,
    old: np.ndarray,
    tol: float = 1e-14,
    allow_zero_variance: bool = False,
) -> tuple[Game, GameMomentsOld, bool]:
    """Scale game rewards by 1 / sqrt(Var_old(R)) so Var_old(A) == 1 identically."""
    moments = game_moments_old(game, old, tol=tol)
    if moments.zero_variance:
        if not allow_zero_variance:
            raise ZeroVarianceGameError("Cannot normalize zero-variance game to unit variance")
        return game, moments, False
    scale = 1.0 / moments.std
    scaled_terms = tuple((ids, float(w) * scale) for ids, w in game.terms)
    return Game(game.n, scaled_terms), moments, True


def exact_orders_general(game: Game, old: np.ndarray, new: np.ndarray) -> np.ndarray:
    """Compute exact coefficient of t^k in J(old + t*(new - old)) for arbitrary term order."""
    p_old = np.asarray(old, dtype=np.float64)
    p_new = np.asarray(new, dtype=np.float64)
    m = 2.0 * p_old - 1.0
    d = 2.0 * (p_new - p_old)
    max_deg = max((len(ids) for ids, _ in game.terms), default=0)
    result = np.zeros(max(4, max_deg + 1), dtype=np.float64)
    for ids, w in game.terms:
        poly = np.array([1.0], dtype=np.float64)
        for i in ids:
            poly = np.convolve(poly, [m[i], d[i]])
        result[: len(poly)] += float(w) * poly
    return result


def make_higher_order_game(
    n: int,
    topology: str,
    coupling: float,
    triple: float,
    rng: np.random.Generator,
    fourway: float = 0.0,
) -> Game:
    """Reuse exact base Game factory and optionally add Rademacher 4-agent synergy cliques."""
    if fourway < 0.0:
        raise ValueError("fourway must be non-negative")
    base = make_game(n, topology, coupling, triple, rng)
    if fourway == 0.0 or n < 4:
        return base
    quads = [(i, i + 1, i + 2, i + 3) for i in range(n - 3)]
    weights = rng.choice([-1.0, 1.0], size=len(quads)) * fourway / math.sqrt(len(quads))
    return Game(n, base.terms + tuple(zip(quads, weights)))
