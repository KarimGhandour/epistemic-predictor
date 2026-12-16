import numpy as np
from bench import A, B, a, b, out, update
from rare import bounds


def test_fixture():
    assert np.array_equal(A.sum(0), B.sum(0))
    assert A[1, 0] == 100 * B[1, 0]
    assert np.all(A.sum(1) == 40000) and np.all(B.sum(1) == 40000)


def test_zero():
    assert np.isclose(bounds(np.array([0]), 128, 0.05, False)[1], 1 - 0.05 ** (1 / 128))


def test_timing():
    for w in range(6):
        for k in [26, 128]:
            d = np.load(out / f"{w}-{k}.npz")
            take = d["take"]
            assert np.all(take.sum(2) == k)
            p = d["p"].astype(float)
            assert np.allclose(p[:, :, 0], 0.005)
            nxt = update(p, d["x"], d["y"], take)
            assert np.allclose(0.005 + 0.99 * nxt[:, :, :-1], p[:, :, 1:], atol=2e-6)
            assert np.allclose(nxt[:, :, -1], d["end"], atol=2e-6)


def test_selection():
    for x in range(4):
        assert np.isclose(update(0.5, x, True, True), b[x] / (a[x] + b[x]))
