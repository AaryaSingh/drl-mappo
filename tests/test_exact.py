from itertools import product
import numpy as np
import pytest

from ia_mappo.estimators import ratio_terms
from ia_mappo.games import Game, make_game
from ia_mappo.policies import log_probs, matched_candidate, team_kl
from ia_mappo.sweep import run, summarize
from argparse import Namespace


def test_known_conflict():
    # R(a,b)=a+b-3ab = 0.25-0.25(s1+s2)-0.75*s1*s2
    game = Game(2, (((0,), -.25), ((1,), -.25), ((0,1), -.75)))
    orders = game.exact_orders(np.array([.3,.3]), np.array([.4,.4]))
    np.testing.assert_allclose(orders[1:], [.02,-.03,0], atol=1e-12)


@pytest.mark.parametrize("triple", [0., 1.])
def test_enumerated_importance_expansion(triple):
    rng = np.random.default_rng(7)
    game = make_game(4, "dense", 2., triple, rng)
    old = np.array([.2,.4,.7,.8])
    new = np.array([.3,.6,.5,.85])
    a = np.array(list(product([0,1], repeat=4)))
    log_old = log_probs(a, old)
    w = np.exp(log_old.sum(axis=1))
    terms = ratio_terms(log_old, log_probs(a, new), game.reward(a)-game.expected(old))
    exact = game.exact_orders(old, new)
    np.testing.assert_allclose(w @ terms["g1"], exact[1], atol=1e-12)
    np.testing.assert_allclose(w @ terms["pair"], exact[2], atol=1e-12)
    np.testing.assert_allclose(w @ terms["g2"], exact[1:3].sum(), atol=1e-12)
    np.testing.assert_allclose(w @ terms["joint_is"], game.expected(new)-game.expected(old), atol=1e-12)
    if triple == 0:
        assert exact[3] == 0
    else:
        assert abs(exact[3]) > 1e-5


def test_additive():
    game = make_game(8, "chain", 0., 0., np.random.default_rng(0))
    orders = game.exact_orders(np.full(8,.4), np.full(8,.6))
    np.testing.assert_array_equal(orders[2:], [0.,0.])


def test_kl_and_gradient():
    rng = np.random.default_rng(2)
    old = rng.uniform(.15,.85, 8)
    game = make_game(8, "dense", 2., 1., rng)
    direction = rng.normal(size=8)
    new = matched_candidate(old, direction, .05)
    assert team_kl(old, new) == pytest.approx(.05, abs=1e-11)
    eps = 1e-6
    approx = (game.expected(old + eps*direction)-game.expected(old - eps*direction))/(2*eps)
    assert game.gradient(old) @ direction == pytest.approx(approx, abs=1e-8)


def test_active_mask_and_identity():
    old = np.array([[-1., -np.inf, -2.]])
    new = np.array([[-.8, -np.inf, -2.1]])
    mask = np.array([[True,False,True]])
    terms = ratio_terms(old, new, np.array([2.]), mask)
    clean = ratio_terms(old[:,[0,2]], new[:,[0,2]], np.array([2.]))
    for key in terms:
        np.testing.assert_allclose(terms[key], clean[key])
    zeros = ratio_terms(old, old, np.array([2.]), mask)
    assert all(np.all(v==0) for v in zeros.values())


def test_sweep_reproducibility():
    args = Namespace(seed=0, agents=[2,4], topologies=["chain"],
                     couplings=[0.,1.], triple=[0.], kl=[.05],
                     directions=["random","gradient"], trials=2,
                     repeats=2, samples=32)
    rows = run(args)
    assert rows == run(args)
    assert len(rows) == 32
    assert len(summarize(rows, 1e-10)) == 40
    assert all(abs(r["oracle_g2"]-r["true_gain"]) < 1e-10 for r in rows)
