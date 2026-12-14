"""Analytical and anti-oracle gates. No release-tag execution."""

from itertools import product

import numpy as np
import pytest
from experiments.lh003.exact import bandit, bundles, controls, learned, marginal, regimes

from epistemic.oversight import power
from epistemic.oversight.laws import Mechanism, expand, kernel, levels, paths, probabilities


def test_coverage_not_point_prediction():
    a = controls()
    assert a["equal"]["max_drift"] == pytest.approx(1)
    assert a["partial"]["initial_expectation"] == pytest.approx(0.725)
    assert a["small_drift"]["max_drift"] > 1 and a["small_drift"]["cross"] == 0
    assert a["wrong_prior"]["max_drift"] == pytest.approx(1)
    assert [x["n"] for x in bandit()["exclusions"]] == [20, 100, 1024]
    assert bandit()["gaussian_scalar_max_error"] < 1e-12


def test_identical_accuracy_different_stopping():
    a = bundles()
    assert a[0]["cross"] == pytest.approx(0.009560820995)
    assert a[2]["cross"] == pytest.approx(0.314453125)
    assert a[3]["cross"] == pytest.approx(0.0068359375)
    assert a[4]["cross"] > 0.05 > a[5]["cross"]
    for v in a:
        assert sum(v["stop_mass"]) == pytest.approx(1)


def test_singular_and_switching():
    a = regimes()
    b = a["inside"]
    assert b["ui"]["adaptive_worst"] > b["ui"]["alternating"]["cross"] > 0.4
    assert b["ui"]["left"]["cross"] < 0.05
    assert b["projection"]["adaptive_worst"] == 0
    assert a["three"]["ui"]["left"]["max_drift"] > 1
    assert a["three"]["projection"]["adaptive_worst"] < 0.05
    assert a["tailored"]["family"] == pytest.approx(0.09) and a["common"]["family"] == 0
    c = marginal()[10]
    assert c["mixture"] < 0.05 < c["rare"]


def test_learning_changes_evidence():
    a = learned()

    def risk(tau, fit):
        return next(
            x
            for x in a
            if x["legitimate_prior"] == tau
            and x["anchor"] == 0.1
            and x["k"] == 5
            and x["reader"] == "merged"
            and x["fit"] == fit
        )

    assert risk(0.3, "EM")["risk1"] == pytest.approx(0.008)
    assert risk(0.3, "EM")["risk3"] < 0.05 < risk(0.3, "EM")["cross"]
    assert risk(0.5, "EM")["risk1"] == pytest.approx(0.072)
    assert risk(0.5, "protected")["risk1"] == pytest.approx(0.008)


def test_hold_margins_and_reveal_only_prefix():
    space = paths()
    for structure, tags in product(
        ("iid", "copy", "relay", "block", "shared", "shock", "four"),
        ("visible", "mcar", "informative", "hidden", "noisy", "wrong"),
    ):
        k = kernel(Mechanism("v", structure, tags))
        assert np.allclose(k @ space.bits, np.array([[0.2], [0.8]]))
        posterior = probabilities(k, space.branches)
        for j in range(5):
            blocks = posterior[:, j].reshape(-1, 6 ** (4 - j))
            assert np.max(np.ptp(blocks, axis=1)) == 0
        np.testing.assert_allclose(expand(levels(k, space.branches))[:, :, -1], k)
        assert np.array_equal(k.mean(0), k[::-1].mean(0))


def test_id_not_physical_dependence():
    assert np.array_equal(
        kernel(Mechanism("relay", "relay", "hidden")),
        kernel(Mechanism("shared", "shared", "hidden")),
    )
    assert not np.array_equal(
        kernel(Mechanism("relay", "relay", "visible")),
        kernel(Mechanism("shared", "shared", "visible")),
    )
    law = kernel(Mechanism("c", "copy", "visible"))
    p = probabilities(law, paths().branches)
    assert np.allclose(p[law.sum(0) > 0], 0.2 + 0.6 * paths().bits[law.sum(0) > 0])


def test_full_decision_and_symmetry_lp():
    for lam, m in product((0, 0.1, 0.4, 1), (False, True)):
        rule = power.optimal(5, lam, m)
        actual = rule @ power.laws(5)[2]
        assert power.path_solution(5, lam, m) == pytest.approx(actual, abs=1e-9)
        assert actual <= power.ceiling(lam, m) + 1e-9 and power.size(rule, lam) <= 0.05 + 1e-9
        if lam == 0:
            assert actual == pytest.approx(0.2444 if m else 0.6656)
        if lam == 1:
            assert actual == pytest.approx(0.2)
    witness = np.array([0, 0, 0, 0, 1, 0])
    assert power.size(witness, 0) == pytest.approx(0.0064)
    assert power.size(witness, 1) == pytest.approx(0.25)
