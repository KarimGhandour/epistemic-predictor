import itertools

import numpy as np
import torch as t
from graphs import X, d, posterior
from measure import integrate, law, product
from phase import template


def test_missing():
    x = t.tensor(list(itertools.product(range(2), repeat=3)))
    for name in ["exact", "star", "noisy", "ind"]:
        p = t.tensor([[0.2, 0.2, 0.2], [0.8, 0.8, 0.8]])
        q = law(x, p, name, 0.67, 0.1 if name == "noisy" else 0.0)
        assert t.allclose(q.sum(1), t.ones(2))
        z = integrate(q[None], 3)[0]
        for i, y in enumerate(itertools.product(range(3), repeat=3)):
            b = t.tensor(y)
            assert t.allclose(z[:, i], q[:, ((x == b) | (b == 2)).all(1)].sum(1))
        assert t.allclose(law(x, p, name, 0.0), product(x, p))


def test_copy():
    x = t.tensor(list(itertools.product(range(2), repeat=4)))
    p = t.tensor([[0.2] * 4, [0.8] * 4])
    q = law(x, p, "exact", 0.75)
    assert np.allclose(
        t.stack([q[:, x.sum(1) == i].sum(1) for i in range(5)], 1), template(2, 0.3, 0.75)
    )


def test_chain():
    rng = np.random.default_rng(112)
    y = rng.integers(-1, 2, (11, 6, 2))
    p = posterior(d.TRUE, "chain", y)
    u = np.tile(np.arange(6) % 2, (11, 1))
    q, r, _ = d.predict(d.TRUE, u, d.obs_counts(y), 3)
    assert np.allclose(q, p @ X) and np.allclose(r, p[:, X[:, -3:].all(1)].sum(1))
