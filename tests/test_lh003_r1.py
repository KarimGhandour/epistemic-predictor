import numpy as np
import pytest
from experiments.lh003.coupling import adversary, asymptotic, finite, menu, separate, vertices
from scipy.stats import binom

from epistemic.oversight.learning import SPACE, prefix_index
from epistemic.oversight.verification import bernstein
from epistemic.oversight.words import documents


def test_robust_screen_does_not_require_independence():
    assert asymptotic(0.20, 0.8) == 0.25
    assert asymptotic(0.02, 0.95) == pytest.approx(23 / 24)
    assert asymptotic(0.0, 0.9, delta=0) == 0.9
    assert asymptotic(0.9, 0.01) == pytest.approx(asymptotic(0.1, 0.99))
    assert asymptotic(0.02, 0.95, budget=0) == 0.25
    assert asymptotic(0.2, 0.8, dependent=False, budget=0.5) == pytest.approx(0.55)


def test_coupling_against_explicit_capped_polytope():
    p = np.array([0.04, 0.11, 0.85])
    u = 0.2
    d = np.array([3.0, 1.0, 0.0])
    y = adversary(p, u, d)
    assert y.sum() == pytest.approx(u)
    assert y @ d == pytest.approx((vertices(p, u) @ d).max() * u)
    # Null cost budget applies to the entire plan on the mimicking branch.
    f = np.array([[0, 1, 0], [0, 1, 1.0]])
    g = np.array([[0, 0, 1.0]] * 2)
    value, _ = menu(vertices([0.98, 0.02]), np.array([0.05, 0.95]), (f, g), 1, null_budget=0.02)
    assert value == pytest.approx(0.335)


def test_continuum_dual_enclosure():
    coef = bernstein(5)
    policy = np.random.default_rng(303).dirichlet(np.ones(4), 6).T[:3]
    lo, hi, row, _ = separate(coef, 0.13, policy)
    assert hi - lo < 2e-8 and lo == pytest.approx(row @ policy.ravel())
    for p in binom.pmf(np.arange(6), 5, np.linspace(0, 1, 81)[:, None]) @ coef:
        y = adversary(p, 0.13, policy[1] - policy[2])
        assert np.r_[p, y, p - y] @ policy.ravel() <= hi + 1e-11
    res = finite(5, 0.02, 0.95, 1.0)
    assert 0.95 < res["lower"] <= res["upper"] < 23 / 24


def test_lexical_prefixes_are_public_only():
    docs = list(documents())
    ids = prefix_index(np.arange(len(SPACE.bits)))
    assert len(docs) == ids.max() + 1
    for i in [0, 1, 11, len(ids) - 1]:
        for j, k in enumerate(ids[i]):
            assert docs[k][("report",)] == j + 1
            assert docs[k][("yes",)] == SPACE.bits[i, : j + 1].sum()


def test_exact_policy_and_excluded_reference():
    from experiments.lh003.investigate import solve

    result = solve()
    assert result["policy_count"] == 786
    r = result["methods"]
    assert r["optimal"]["prior_mean"] > r["world"]["prior_mean"]
    assert min(r["robust"]["net"][:2]) == pytest.approx(0.386)
    assert r["robust"]["net"][2] < 0
    assert r["expanded"]["prior_mean"] == pytest.approx(0)


def test_structural_orientation_unobserved_without_references():
    from experiments.lh003.structures import evaluate, generate

    law = generate()
    mixture = law.mean(1)
    np.testing.assert_allclose(mixture, law[:, ::-1].mean(1))
    row = evaluate(np.eye(16)[0], law, law[0])
    assert row["admitted"]["net"] > row["omitted"]["net"]
