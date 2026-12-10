"""Exact multilinear binary-action games, with spins s_i = 2 a_i - 1."""
from dataclasses import dataclass
from itertools import combinations
import numpy as np


@dataclass(frozen=True)
class Game:
    n: int
    terms: tuple  # (tuple of unique agent indices, scalar coefficient)

    def reward(self, actions):
        actions = np.asarray(actions)
        if actions.shape[-1] != self.n:
            raise ValueError("incorrect agent axis")
        s = 2.0 * actions - 1.0
        out = np.zeros(actions.shape[:-1], dtype=np.float64)
        # Chunk-free accumulation: memory linear in batch size.
        for ids, weight in self.terms:
            out += weight * np.prod(s[..., list(ids)], axis=-1)
        return out

    def expected(self, p):
        p = np.asarray(p, dtype=np.float64)
        if p.shape != (self.n,):
            raise ValueError("incorrect policy shape")
        m = 2 * p - 1
        return float(sum(w * np.prod(m[list(ids)]) for ids, w in self.terms))

    def exact_orders(self, old, new):
        """Coefficient of t^k in J(old + t*(new-old)); k<=3 by construction.

        For a product policy this is exactly the expected order-k
        centered-ratio term under the old policy. Constant terms cancel.
        """
        m = 2 * np.asarray(old, dtype=np.float64) - 1
        d = 2 * (np.asarray(new, dtype=np.float64) - old)
        result = np.zeros(4)
        for ids, w in self.terms:
            poly = np.array([1.0])
            for i in ids:
                poly = np.convolve(poly, [m[i], d[i]])
            result[:len(poly)] += w * poly
        return result

    def gradient(self, p):
        """Exact derivative of expected reward with respect to Bernoulli p."""
        m = 2 * np.asarray(p, dtype=np.float64) - 1
        grad = np.zeros(self.n)
        for ids, w in self.terms:
            for i in ids:
                grad[i] += 2 * w * np.prod([m[j] for j in ids if j != i])
        return grad


def make_game(n, topology, coupling, triple, rng):
    if n < 2 or coupling < 0 or triple < 0:
        raise ValueError("n>=2 and nonnegative coupling required")
    if topology == "chain":
        edges = [(i, i + 1) for i in range(n - 1)]
    elif topology == "dense":
        edges = list(combinations(range(n), 2))
    elif topology == "clusters":
        edges = [(i, j) for i, j in combinations(range(n), 2) if i // 4 == j // 4]
    else:
        raise ValueError("unknown topology")
    triples = [(i, i + 1, i + 2) for i in range(n - 2)]
    terms = []
    # Rademacher coefficients; sqrt normalization avoids trivial edge-count
    # reward-scale changes across graphs under uniform independent actions.
    for group, scale in [([(i,) for i in range(n)], 1.0),
                         (edges, coupling), (triples, triple)]:
        if group and scale:
            weights = rng.choice([-1.0, 1.0], size=len(group)) * scale / np.sqrt(len(group))
            terms.extend(zip(group, weights))
    return Game(n, tuple(terms))
