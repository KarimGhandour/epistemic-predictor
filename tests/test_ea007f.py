from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("results/EA007F")


def test_anchors_and_splits():
    a = np.load(ROOT / "external.npz")
    assert a["stress"].sum() == 971
    assert np.isfinite(a["p"]).all()
    assert (np.diff(a["ordinal"], axis=2) <= 0).all()
    for row in a["records"]:
        ids = row[-386:].astype(int)
        assert len(set(ids)) == 386
        assert not a["stress"][ids].any()
        assert not set(a["group"][a["fold"] == row[1]]) & set(a["group"][ids])
        assert np.isclose(row[5:13].sum(), 1)


def test_population_brier():
    a = pd.read_csv(ROOT / "exact.csv")
    clean = a.query("fitted==0 and repeated==0")
    assert clean.excess.max() < 1e-15
    # Separately sum posterior variance gap for a fixed population.
    gap = 0
    for first in (0, 1):
        for other, multiplicity in enumerate((1, 2, 1)):
            pos = 0.3 * 0.8 ** (first + other) * 0.2 ** (3 - first - other)
            neg = 0.7 * 0.2 ** (first + other) * 0.8 ** (3 - first - other)
            odds = (pos / neg) * 4 ** (4 * (2 * first - 1))
            gap += multiplicity * (pos + neg) * (odds / (1 + odds) - pos / (pos + neg)) ** 2
    assert np.allclose(
        a.query("fitted==0 and repeated==1 and copies==5 and t==.3 and r==.8").excess, gap
    )


def test_cost_of_check():
    a = (
        pd.read_csv(ROOT / "exact.csv")
        .query("copies==1 and fitted==0 and repeated==0")
        .pivot(index=["t", "r", "cap"], columns="check", values="cost")
    )
    assert (a.fresh <= a.none + 1e-12).all()
    assert (a["copy"] >= a.none - 1e-12).all()
    assert np.allclose(a.loc[(0.3, 0.8, 0.25)], 0.1166)


def test_unit_of_analysis():
    assert np.load(ROOT / "counts.npz")["p"].shape == (32, 3, 7, 100)
    d = pd.read_csv(ROOT / "groups.csv").query("panel=='stress' and threshold==.5")
    assert np.isclose(
        d.query("method=='em'").brier.mean() - d.query("method=='ridge'").brier.mean(), 0.20418197
    )
