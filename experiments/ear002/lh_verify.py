"""Independent arithmetic and deterministic spot replay on archived data."""

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from experiments.ear002.lh2 import a1, a2, run
from experiments.ear002.lh_analyze import load, root
from experiments.ear002.lh_aux import a3, b1, b2, b4, exact, recurrent


def verify(folder):
    for f, s, path in [
        (a1, 13000000, "A0"),
        (a2, 13100000, "A0"),
        (b1, 14000000, "B"),
        (b2, 14100000, "B"),
        (recurrent, 14100000, "B"),
        (exact, 0, "B"),
        (b4, 0, "B"),
    ]:
        a = np.load(root / path / (f.__name__ + "-0.npz"))
        for key, x in f(s).items():
            np.testing.assert_allclose(x, a[key], atol=1e-10)
    for key, x in a3(folder).items():
        np.testing.assert_allclose(x, np.load(root / "external/external-0.npz")[key])
    # Simultaneous weighted contrasts over all archived pairs
    factors = load("a1", "loss")[:, 1, 1, :, 0] @ np.array([1, -1, 0, 0, -1, 1, 0, 0])
    points = load("a2", "points")
    diff = (points[:, 1, 0, :, 0] - points[:, 0, 0, :, 0]) @ np.eye(11)[[8, 10]].T
    op = diff[:, 0] - diff[:, 1]
    assert np.array_equal(points[:, 0], points[:, 6])
    np.testing.assert_allclose(
        points[..., 2] - points[..., 1] - points[..., 6], points[..., 4], atol=1e-6
    )
    # Minimize severe event rate at expected depth 2.25 via ex ante randomized cap
    front = np.load(root / "B/b4-0.npz")["frontiers"]
    risks = []
    for p in front[1]:
        res = linprog(p[:, 4], A_eq=[p[:, 0], np.ones(7)], b_eq=[2.25, 1])
        risks.append(res.fun if res.success else -1)
    # Persistent Bernoulli frailty versus newly redrawn law
    t = np.arange(101)
    surv = 0.99 + 0.01 * 0.99**t
    return dict(
        factors=factors,
        operation=op,
        matched=risks,
        survival=surv,
        redrawn=0.9999**t,
        first=-np.diff(surv),
        zero95=-np.expm1(np.log(0.05) / 10000),
    )


def replay(s):
    return verify(Path(sys.argv[1]))


if __name__ == "__main__":
    run(replay, 0, 1, root / "replay")
