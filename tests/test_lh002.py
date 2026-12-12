import numpy as np
from experiments.ear002.lh2 import factorial, mix, sample
from experiments.ear002.lh_aux import boundary, game, robust, seq


def test_hidden_labels_and_anchor_order():
    tr = sample(77, 1, 400)
    te = sample(78, 1, 64)
    ids = np.random.default_rng(32).choice(400, 64, replace=False)

    # Permute all columns together, with both permutations selecting same anchors
    def ordered(a):
        return tuple(v[np.r_[a, np.setdiff1d(np.arange(400), a)]] for v in tr)

    a = ordered(ids)
    b = ordered(np.sort(ids))
    b[1][64:] ^= 1
    p = factorial(a, te, 64)
    te[1][:] ^= 1
    np.testing.assert_allclose(p, factorial(b, te, 64), atol=1e-7)


def test_policy_and_alias():
    g = game()
    w = robust(g[:, :2])
    np.testing.assert_allclose(w @ g, [0.17, 0.17, -0.25])
    assert abs((robust(g) @ g).min()) < 1e-8
    assert np.isnan(mix(np.zeros((2, 4, 12)), np.zeros((2, 4, 12)))).all()


def test_recovery():
    for cap in range(7):
        assert boundary("shift", "recover", cap)[1] == 0
    assert boundary("biased", "recover", 6)[1] > 0.99
    x, _ = seq(np.random.default_rng(0), 32, 8, 1)
    assert not np.diff(x).any()
