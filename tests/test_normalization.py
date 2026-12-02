from itertools import product
import time
import numpy as np
import pytest

from ia_mappo.games import Game, make_game
from ia_mappo.normalization import (
    ZeroVarianceGameError,
    centered_spin_expansion,
    exact_orders_general,
    game_moments_old,
    make_higher_order_game,
    normalize_game_unit_variance,
)
from ia_mappo.pr3 import fast_game_reward


def _enumerated_mean_var(game: Game, old: np.ndarray) -> tuple[float, float]:
    a = np.array(list(product([0, 1], repeat=game.n)))
    p = np.asarray(old, dtype=np.float64)
    probs = np.prod(np.where(a == 1, p, 1.0 - p), axis=1)
    r = game.reward(a)
    mean = float(probs @ r)
    var = float(probs @ ((r - mean) ** 2))
    return mean, var


def test_centered_expansion_and_moments_match_enumeration_including_overlaps():
    rng = np.random.default_rng(101)
    # Construct game with overlapping factors, constant offset, and 4-way clique
    terms = [
        ((), 0.75),
        ((0,), 0.4),
        ((0,), -0.15),       # overlaps (0,)
        ((0, 1), 0.6),
        ((1, 0), -0.2),      # unsorted overlap (0, 1)
        ((0, 1, 2), -0.5),
        ((1, 2, 3), 0.35),
        ((0, 1, 2, 3), 0.8),
    ]
    game = Game(4, tuple(terms))
    old = np.array([0.2, 0.35, 0.65, 0.8])
    new = np.array([0.3, 0.45, 0.55, 0.85])

    coeffs = centered_spin_expansion(game, old)
    assert tuple(sorted(coeffs.keys(), key=lambda x: (len(x), x)))[0] == ()
    moms = game_moments_old(game, old)
    mean_enum, var_enum = _enumerated_mean_var(game, old)
    assert moms.mean == pytest.approx(mean_enum, abs=1e-12)
    assert moms.variance == pytest.approx(var_enum, abs=1e-12)
    assert sum(moms.anova_var_by_order.values()) == pytest.approx(var_enum, abs=1e-12)
    assert moms.anova_norm_ge3 == pytest.approx(
        np.sqrt(sum(v for k, v in moms.anova_var_by_order.items() if k >= 3)), abs=1e-12
    )

    # Check exact_orders_general for 4-way game against J(old + t(new-old))
    orders = exact_orders_general(game, old, new)
    assert orders.shape[0] == 5
    assert orders[0] == pytest.approx(game.expected(old), abs=1e-12)
    for t in (0.0, 0.3, 0.7, 1.0):
        delta_val = sum(orders[k] * (t ** k) for k in range(1, 5))
        full_val = sum(orders[k] * (t ** k) for k in range(5))
        assert delta_val == pytest.approx(game.expected(old + t * (new - old)) - game.expected(old), abs=1e-12)
        assert full_val == pytest.approx(game.expected(old + t * (new - old)), abs=1e-12)

    # Check multiple N=6, 8 random hypergraph games
    for n, topo in [(6, "clusters"), (8, "dense")]:
        g2 = make_higher_order_game(n, topo, coupling=1.5, triple=1.2, rng=rng, fourway=0.8)
        p2 = rng.uniform(0.15, 0.85, size=n)
        m2 = game_moments_old(g2, p2)
        em2, ev2 = _enumerated_mean_var(g2, p2)
        assert m2.mean == pytest.approx(em2, abs=1e-11)
        assert m2.variance == pytest.approx(ev2, abs=1e-11)


def test_unit_variance_normalization_and_zero_variance_handling():
    rng = np.random.default_rng(77)
    game = make_game(6, "dense", coupling=2.0, triple=1.0, rng=rng)
    old = rng.uniform(0.15, 0.85, size=6)
    norm_game, raw_moms, ok = normalize_game_unit_variance(game, old)
    assert ok is True
    norm_moms = game_moments_old(norm_game, old)
    assert norm_moms.variance == pytest.approx(1.0, abs=1e-12)
    _, enum_var = _enumerated_mean_var(norm_game, old)
    assert enum_var == pytest.approx(1.0, abs=1e-12)

    # Degenerate zero-variance game (canceling overlapping terms)
    zero_game = Game(3, (((0,), 1.0), ((0,), -1.0)))
    with pytest.raises(ZeroVarianceGameError):
        normalize_game_unit_variance(zero_game, np.full(3, 0.4))
    g_out, zm, ok_zero = normalize_game_unit_variance(zero_game, np.full(3, 0.4), allow_zero_variance=True)
    assert ok_zero is False
    assert zm.zero_variance is True
    assert g_out == zero_game


def test_large_team_moments_polytime_n64():
    rng = np.random.default_rng(9)
    game = make_game(64, "dense", coupling=2.0, triple=1.0, rng=rng)
    old = rng.uniform(0.15, 0.85, size=64)
    t0 = time.perf_counter()
    norm_game, moms, ok = normalize_game_unit_variance(game, old)
    elapsed = time.perf_counter() - t0
    assert ok is True
    assert moms.variance > 0.0
    assert game_moments_old(norm_game, old).variance == pytest.approx(1.0, abs=1e-11)
    assert elapsed < 2.0

    actions = rng.random((16, 64)) < old
    np.testing.assert_allclose(fast_game_reward(norm_game, actions), norm_game.reward(actions), atol=1e-12)
