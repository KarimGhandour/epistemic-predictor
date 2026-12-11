"""Contracts for identification, calibration, acquisition and preservation."""

import json
from hashlib import sha256

import numpy as np
import pytest
from experiments.ear002.ea006d_shared import fingerprint
from experiments.ear002.ea007e_acquisition import acquire, plan
from experiments.ear002.ea007e_controls import diagnosis
from experiments.ear002.run_ea007e import CONFIG, ROOT, config

from epistemic.ear002.ea007e import CHECKS, alarms, modular, ratings, stream
from epistemic.ear002.ea007e_cube import SPECS, Design, execute, pay


def test_selected_release():
    h = json.loads((ROOT / "history/replay.json").read_text())
    assert h["strict_gate"] == 6635
    assert h["inclusive"] == 5205
    dist = h["card"]["annotation_distribution"]
    assert dist["0.75"] + dist["1.0"] == 4171
    assert h["card"]["missing_fields"]["GPT-5"] == 4301
    assert all(v > 0 for v in h["correlations"])
    assert h["scores"]["original"][2] == pytest.approx(0.241253, abs=1e-5)


def test_source_digest(tmp_path):
    path = tmp_path / "sample"
    path.write_bytes(b"different release")
    with pytest.raises(ValueError, match="digest"):
        ratings(path, config(CONFIG)["ratings"])


def test_budget_group_and_evaluation_isolation():
    with np.load(ROOT / "prospective/measurement/raw.npz") as r:
        assert not np.intersect1d(r["train"], r["eval"]).size
        for i in range(32):
            assert set(r[f"order{i}"]) == set(r["train"])
            for n in (12, 36, 96):
                assert len(set(r[f"order{i}"][:n])) == n
                assert r[f"p{i}_{n}"].shape == (13, 100)


def test_cut_feedback_and_test_isolation():
    labels = np.array([0, 1])
    v = np.ones((16, 4))
    v[0] = 0
    v[-1] = 0
    p, means = modular(v, labels, 14)
    assert means[0] > means[1] > means[2]
    assert means[2] == pytest.approx(0.5)
    assert (p[:, 0] > p[:, 1]).all()
    v[-1] = np.nan
    z, a = modular(v, labels, 14)
    np.testing.assert_allclose(means, a)
    np.testing.assert_allclose(z[:, 1], a)
    _, b = modular(v, labels, 14, 100)
    assert b[2] == pytest.approx(a[2])
    assert b[0] != pytest.approx(a[0])


def test_symmetric_likelihood():
    p, _ = modular(np.array([[1, 1], [0, 0], [1, 0], [1, 1], [0, 0]]), np.array([1, 0]), 2)
    np.testing.assert_allclose(p[:, 0], 0.5)
    np.testing.assert_allclose(p[:, 1] + p[:, 2], 1)


def test_null_hull_and_equivalence():
    for accuracy in (0.1, 0.51, 0.9):
        assert 0.8 * accuracy + 0.2 * (1 - accuracy) - 0.6 * accuracy == pytest.approx(0.2)
    for targeted in (False, True):
        left, right = [stream(np.random.default_rng(10), k, 64, targeted) for k in (0, 4)]
        np.testing.assert_array_equal(left, right)
    assert all(diagnosis()[str(n)][p] <= 0.0125 for n in (16, 32, 64, 128) for p in ("0.1", "0.9"))


def test_no_lookahead():
    x = stream(np.random.default_rng(91), 2, 32)
    a = alarms(x)
    x[:, 64:] = True
    b = alarms(x)
    np.testing.assert_array_equal(a <= 64, b <= 64)
    assert max(a[CHECKS.index("active")]) <= 64


def test_no_access_after_stop():
    policy = plan(np.zeros((6, 7), int), np.arange(6) % 2, 1)
    assert acquire(policy, lambda _: pytest.fail("query after STOP"))[-1] == 0


def test_persistent_tree_and_stop():
    tree = Design()
    for level, mass in enumerate(tree.mass[1:]):
        parent, _ = tree.arcs[level]
        np.testing.assert_allclose(mass.reshape(-1, 2, 2, 8).sum(1), tree.mass[level][parent])
    spec = SPECS["expensive"]
    policy = tree.solve(spec, 0.7)
    np.testing.assert_allclose(policy[0], 0.18)
    assert (execute(policy, np.zeros((3, 11), bool))[:, :3] == -1).all()
    hard = tree.solve(spec, 0.7, True)
    cheap = tree.solve(SPECS["base"], 0.7, True)
    np.testing.assert_allclose(cheap[0] - hard[0], 3 * (0.14 - 0.045))
    assert np.all(pay(SPECS["limited"])[:, 6:8] == -1)


def test_minimax_dual_small_exact():
    tree = Design(1)
    s = SPECS["base"]
    a, b, p, w = tree.minimax(s, True)
    # Equal mixing makes a single sign uninformative. Default is optimal.
    np.testing.assert_allclose(p * a[0] + (1 - p) * b[0], 0.18 - 0.045)
    assert 0 <= w <= 1


def test_seed_and_configuration():
    for file in (ROOT / "prospective").glob("*/protocol.json"):
        spec = json.loads(file.read_text())
        assert spec.pop("implementation_revision").startswith("7fd0d7d")
        assert spec.pop("sha256") == fingerprint(spec)
    cfg = config(CONFIG)
    assert (
        cfg["development"]["seed"] + 110000
        < cfg["prospective"]["seed"]
        < cfg["seeds"]["statistics"] - 110000
    )


def test_tapes_and_utility_gate():
    record = json.loads((ROOT / "reconstruction.json").read_text())
    for key, digest in record["archived_sha256"].items():
        assert sha256((ROOT / key).read_bytes()).hexdigest() == digest
    p = json.loads((ROOT / "prospective/statistics.json").read_text())["primary"]
    assert p["P2"]["pass_alarm_gate"]
    u = p["P4"]["utility"]
    assert u["all_supported"] and max(map(abs, u["ci"])) < u["margin"]
