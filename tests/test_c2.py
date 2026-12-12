"""Numerical invariants for the retrospective cross-checks."""

from itertools import product

import numpy as np
from experiments.ear002.c2 import cross
from experiments.ear002.c2_binary import oracle, replay
from experiments.ear002.c2_controls import gaussian


def test_shared_bit_reference():
    x = np.array(list(product((0, 1), repeat=7)))
    p = oracle(x)
    assert np.all((p > 0) & (p < 1))
    np.testing.assert_allclose(oracle(x[:, [0, 3, 1, 2, 4, 5, 6]]), p)
    assert (
        oracle(np.array([[1, 0, 0, 0, 0, 0, 0]]))[0] > oracle(np.array([[0, 1, 0, 0, 0, 0, 0]]))[0]
    )
    # Independently sum over the shared bit and recover the prior.
    mass = np.zeros(len(x))
    for h, b in product([0, 1], repeat=2):
        prob = 0.75 * b + 0.25 * (0.74 if h else 0.26)
        mass += (
            (0.35 if h else 0.65)
            * (0.74 if h == b else 0.26)
            * np.where(x[:, 0] == h, 0.74, 0.26)
            * np.prod(np.where(x[:, 1:], prob, 1 - prob), axis=1)
        )
    np.testing.assert_allclose([mass.sum(), mass @ p], [1, 0.35])


def test_anchor_order_does_not_change_oracle():
    a, b = replay(0, False), replay(0, True)
    assert a[-1] == b[-1] and a[0] != b[0]


def test_independence_and_paired_resampling():
    losses = gaussian(0, 0, 32)
    assert losses[0] == losses[2]
    np.testing.assert_allclose(cross(np.ones((3, 5)), 77), 1)
