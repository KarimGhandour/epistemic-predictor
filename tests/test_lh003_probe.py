import numpy as np
import pytest
from scipy.stats import binom

from epistemic.oversight.verification import (
    BASE,
    bernstein,
    bound,
    ceiling,
    error,
    integrated,
    optimize,
    power,
    root,
    shock,
    simple,
)


def test_mimic_and_marginals():
    for n in (2, 5, 10):
        k = np.arange(n + 1)
        for c in [0, 0.04, 0.4, 0.75, 0.95, 1]:
            law = integrated(n, c)
            assert law @ k == pytest.approx(n * 0.2)
            assert np.allclose(binom.pmf(k, n, c) @ bernstein(n), law)
        assert np.allclose(shock(n, 0.75)[1], binom.pmf(k, n, 0.8))
    assert 0.2 * BASE.v + 0.8 * 0.05 == pytest.approx(BASE.u)


def test_continuum_extremum():
    where, lower, upper = bound(np.array([0.0, 1.0, 0.0]))
    assert where == pytest.approx(0.5)
    assert lower == pytest.approx(0.5)
    assert upper == pytest.approx(0.5)


def test_frontier_and_shared_probe():
    assert ceiling(0.05, 0) == 0.25
    assert ceiling(0.05, 0.5) == pytest.approx(0.55)
    assert ceiling(0.05, 1) == pytest.approx(0.8125)
    for budget in [0, 0.5, 1.0]:
        rule, res = optimize(5, budget)
        assert res["upper"] - res["power"] < 1e-7
        assert res["cost1"] <= budget + 1e-9
        assert np.all(rule.sum(0) <= 1 + 1e-10)
        assert res["power"] >= power(simple(5, budget)) - 1e-7
        assert max(error(rule, c) for c in np.linspace(0, 1, 101)) <= 0.05 + 1e-9
        if budget:
            assert error(rule, 0.75, True) > 0.10
    assert root(5, True) > root(5, False)
