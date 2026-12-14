"""Chronology, budget and statistical alignment."""

import numpy as np
import pytest

from epistemic.oversight.intervene import (
    batch_experiment,
    batch_scores,
    early,
    fit_anchors,
    heldout,
    rank_gate,
)
from epistemic.oversight.learning import (
    SPACE,
    all_prefixes,
    averaged,
    full_scores,
    history,
    pack,
    prefix_batch,
    prefix_index,
    sample,
    structural_scores,
)


def test_matching_clean_and_masked_rows():
    rng = np.random.default_rng(233)
    x = sample(rng, 512)
    assert np.array_equal(SPACE.bits[x.index], SPACE.bits[x.visible_index])
    assert (SPACE.lineage[x.index] == 2).any() and not (SPACE.lineage[x.visible_index] == 2).any()
    encoded = prefix_batch(x.index, np.ones(512, dtype=int), history(rng))
    assert np.all(encoded.claims[:, 1:] == 0) and np.all(encoded.source_ids[:, 1:] == -1)
    assert not encoded.provenance_known[:, 1:].any()
    assert not hasattr(encoded, "label")
    obs = all_prefixes(history(rng))
    assert obs.n_worlds == 3110
    assert np.array_equal(obs.claims[prefix_index(x.index)[:, -1]], SPACE.bits[x.index])


def test_every_prefix_is_causal():
    score, _ = structural_scores()
    table = full_scores(score)
    assert np.array_equal(pack(table), score)
    table[1, 0] = 0.005
    with pytest.raises(ValueError):
        pack(table)
    assert np.allclose(averaged().sum(1), 1.0)


def test_alignment_after_unsorted_references():
    rng = np.random.default_rng(4201)
    bits = rng.integers(2, size=(300, 3))
    ids = rng.choice(300, 100, replace=False)
    labels = bits[ids, 0]
    a = fit_anchors(bits, ids, labels, 5)
    o = np.argsort(ids)
    b = fit_anchors(bits, ids[o], labels[o], 5)
    c = fit_anchors(bits, ids[o], labels, 5)
    for m in a:
        assert np.allclose(a[m][1], b[m][1])
    assert a["protected"][1][0] > c["protected"][1][0] + 0.2


def test_true_bank_validity():
    truth, pmf = batch_experiment()
    fixed = dict.fromkeys(["captured", "joint", "protected"], (0.5, np.full(3, 0.8)))
    fixed["box"] = (np.full(3, 0.68), np.full(3, 0.82))
    s = batch_scores(fixed, truth)
    assert pmf[0] @ (s["joint_merge"].max(1) >= 20) < 0.05
    assert pmf[0] @ (s["joint_raw"].max(1) >= 20) > 0.05
    assert pmf[0] @ (s["verified_box"].max(1) >= 25) < 0.04


def test_randomized_rank_accounts_for_looks_and_ties():
    x = np.array([[0, 1, 0], [2, 1, 2], [1, 1, 0], [2, 2, 2], [0, 0, 0.0]])
    for target in (0.05, 0.37, 0.65, 0.95):
        rates = []
        for i in range(len(x)):
            ref = np.delete(x, i, axis=0).max(1)
            f, r = early(rank_gate(x[[i]], ref, target))
            assert 1 <= r[0] <= 3
            rates.append(f[0])
        assert np.mean(rates) == pytest.approx(target)
    a = heldout(x, np.arange(4), np.ones(4))
    g = x.copy()
    g[-1] = 200
    assert np.array_equal(a[:4], heldout(g, np.arange(4), np.ones(4))[:4])


def test_holm_iut():
    from experiments.lh003.statistics import equivalent, holm, minimum

    x = holm(
        {
            "a": {"e": {"p": 0.02}, "m": {"p": 0.1}},
            "b": {"m": {"p": 0.04}},
            "c": {"p": {"p": 0.003}},
        }
    )
    assert x["a"]["holm"] == pytest.approx(0.10)
    assert x["b"]["holm"] == pytest.approx(0.08)
    assert x["c"]["holm"] == pytest.approx(0.009)
    assert minimum([0] * 50, 0)["p"] == 1.0
    assert equivalent(np.tile([0.001, -0.001], 24), 0.005)["p"] < 0.05
