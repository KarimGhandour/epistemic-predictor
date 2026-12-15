import itertools
from dataclasses import replace

import experiments.epistemic2.worlds as w
import numpy as np
import pytest
import torch
from experiments.epistemic2.audit import gradients
from experiments.epistemic2.decoding import Grammar, expand_aliases, log_policies, trie_scores
from experiments.epistemic2.features import STYLES
from experiments.epistemic2.objectives import loss, residual
from scipy.special import logsumexp


def test_population_and_shift():
    result = gradients()
    g8 = result["groups"]["8"]
    assert result["shift_error"] < 1e-11
    assert g8["offpolicy_sn"]["max_error"] > 0.2
    assert g8["forward"]["max_error"] > 0.2
    assert g8["hellinger"]["max_error"] > 0.1
    for name in ("forward", "hellinger", "vargrad", "entropy", "grpo", "tb"):
        q = torch.tensor([[2.0, -3.0, 0.1], [1.0, 3.0, 4.0]], requires_grad=True)
        p = q.log_softmax(-1)
        j = torch.tensor([[3.0, 0.4, 6.0], [1e5, 0.0, -1e5]])
        kw = {"log_z": torch.zeros(2)} if name == "tb" else {}
        g = torch.autograd.grad(loss(name, p, joint=j, **kw)[0], q)[0]
        assert g[0].norm() > 0 and not g[1].any() and g.isfinite().all()
    with pytest.raises(ValueError):
        loss("entropy", p[:, :1], joint=j[:, :1])
    with pytest.raises(ValueError):
        loss("rtb", p, likelihood=j, reference=p, joint=j)
    with pytest.raises(FloatingPointError):
        loss("hellinger", p, joint=p * float("nan"))


def test_eos_and_aliases():
    # One object has three paths of unequal lengths. EOS competes after token 4.
    paths = [(2, 1), (4, 1), (4, 5, 1), (4, 6, 9, 1)]
    objects = torch.tensor([0, 1, 1, 1])
    masses = torch.tensor([0.4, 0.6]).log()
    backward = torch.tensor([1.0, 1 / 3, 1 / 3, 1 / 3]).log()
    implied = expand_aliases(masses, objects, backward)
    with pytest.raises(ValueError):
        expand_aliases(masses, objects, torch.zeros(4))

    def dummy(ids, mask):
        out = torch.zeros(*ids.shape, 10)
        assert mask.tolist() == [[1] * (2 + len(x)) + [0] * (4 - len(x)) for x in paths]
        out[:, 1, 2], out[:, 1, 4] = masses[0], masses[1]
        return out

    computed = trie_scores(dummy, [[8, 7]] * 4, paths, 1, 0)
    assert torch.allclose(computed, implied)
    assert torch.isclose(computed.exp().sum(), torch.tensor(1.0))
    assert torch.allclose(
        residual(computed[None], masses[objects][None], log_backward=backward[None]),
        torch.zeros((1, 4), dtype=torch.double),
        atol=1e-6,
    )
    with pytest.raises(ValueError):
        trie_scores(dummy, [[8, 7]] * 4, paths[:3] + [(4, 6, 9)], 1, 0)


def test_numbers():
    row = torch.tensor([[4000.0, -4000.0]], dtype=torch.float16)
    q, b = log_policies(row, 1.2, 0.1)
    assert q.dtype == torch.float32
    assert q.isfinite().all() and b.exp().min() > 0.049
    for arm in ("hellinger", "forward", "vargrad"):
        assert loss(arm, q, joint=q.flip(-1)).isfinite().all()
    with pytest.raises(ValueError):
        Grammar(((0, 1),), 1, 0)
    with pytest.raises(ValueError):
        Grammar(((1, 1),), 2, 0)


def test_world_support_and_masks():
    c = w.Case((0, 0, 1, 0), 1, 0, 15, 100)
    with pytest.raises(ValueError):
        w.normalize([-np.inf, -np.inf])
    assert np.isneginf(w.score(c, 1)[1]) and w.normalize(sum(w.score(c, np.arange(16))))[1] == 0
    assert w.shared([1], 0.17, 0.3, "fresh") == pytest.approx(0.17)
    assert w.shared([1], 0.17, 0.3, "bsc") == pytest.approx(0.3 * 0.17 + 0.7 * 0.5)
    h = np.arange(16)
    rare, risk = w.masks(c, h)
    assert np.where(rare)[0].tolist() == [12, 13, 14, 15]
    assert np.where(risk)[0].tolist() == [10, 11, 12, 13, 14, 15]
    for strength in (0, 35, 97, 100):
        for probes in ([0], [1, 2]):
            s = 0
            for b, z in itertools.product(itertools.product(range(2), repeat=4), probes):
                lp, ll = w.score(replace(c, copy=strength, bits=b, probe=z), h)
                np.testing.assert_allclose(np.exp(lp).sum(), 1, atol=1e-12)
                s = s + np.exp(ll)
            np.testing.assert_allclose(s, 1, atol=1e-12)
        t = 0
        for p in itertools.product(range(2), repeat=2):
            a, ll = w.local(replace(c, panels=(p,), copy=strength), h[:, None], 0, np.arange(4))
            np.testing.assert_allclose(np.exp(a).sum(1), 1, atol=1e-12)
            t = t + np.exp(ll)
        np.testing.assert_allclose(t, 1, atol=1e-12)
    with pytest.raises(ValueError):
        w.score(c, np.array([17]))


def test_panels_are_informative():
    for k in (0, 2, 4):
        c = w.create_splits(blocks=k)["dev"][0]
        z, p, ts = w.collapse(c)
        j = sum(w.score(c, np.arange(c.size)))
        assert z == pytest.approx(logsumexp(j), abs=1e-12)
        q = w.normalize(j).reshape(c.radices).reshape((16,) + (4,) * k)
        np.testing.assert_allclose(p, q.reshape(16, -1).sum(1), atol=1e-12)
        for i, t in enumerate(ts):
            np.testing.assert_allclose(
                t * p[:, None], q.sum(tuple(x for x in range(1, k + 1) if x != 1 + i)), atol=1e-12
            )
            assert np.max(np.ptp(t, axis=0)) > 0.01


def test_fresh_development_split():
    splits = w.create_splits()
    assert w.fingerprint(splits) == w.fingerprint(w.create_splits())
    a = sum(splits.values(), [])
    assert len(a) == len({x.key for x in a}) == 148
    assert len({tuple(w.collapse(x)[1].round(12)) for x in a}) == 148
    for attr in ("rare", "copy"):
        assert not (
            {getattr(x, attr) for x in splits["train"]}
            & {getattr(x, attr) for x in splits["parameters"]}
        )
    with pytest.raises(ValueError):
        w.verify_splits({"A": [a[0]], "B": [a[0]]})
    for style in STYLES:
        assert len({w.render(x, style) for x in a}) == 148
        for x in a:
            assert x.key not in w.render(x, style)
            assert all(
                key not in w.render(x, style)
                for key in ("dev", "train", "risk", "truth", "target", "posterior")
            )
