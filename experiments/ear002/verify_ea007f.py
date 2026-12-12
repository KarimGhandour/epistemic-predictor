"""Independent repeated-count log loss via sequential Polya updates."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from experiments.ear002.ea007f import ROOT, checked


def verify(path):
    d = checked(path, "08114df3b0f712ee8e56e6e31ef95ebdca4cf68903904d9261194a1089e5d9bd")
    gold = d.groupby("item_id").gold.first()
    h = gold.index.str.startswith("VBH")
    y = gold.to_numpy()
    raw = np.load(ROOT / "counts.npz")["p"]
    rows = []
    for j, name in enumerate(["verbatim", "difficulty", "noref"]):
        ratings = (
            d[d.arm == name]
            .pivot(index="item_id", columns=["model", "round"], values="verdict")
            .sort_index(axis=1)
            .to_numpy()
            .reshape(250, 7, 10)
        )
        if not j:
            train = ratings
        for i in range(32):
            idx = np.random.default_rng(i + 9040000).permutation(np.where(~h)[0])[:36]
            prior = np.log((1 + y[idx].sum()) / (37 - y[idx].sum()))
            for m, s in enumerate([0, 2, 10]):
                scores = []
                for label in [0, 1]:
                    group = train[idx[y[idx] == label]]
                    mean = (1 + np.nansum(group, axis=(0, 2))) / (
                        2 + np.isfinite(group).sum((0, 2))
                    )
                    a, b = mean * max(s, 1), (1 - mean) * max(s, 1)
                    total = 0
                    for vote in ratings[h].transpose(2, 0, 1):
                        total += np.nansum(
                            np.log(
                                np.where(vote == 1, a, np.where(vote == 0, b, np.nan)) / (a + b)
                            ),
                            1,
                        )
                        if s:
                            a = a + (vote == 1)
                            b = b + (vote == 0)
                    scores.append(total)
                for avg in [0, 1]:
                    logodds = prior + (scores[1] - scores[0]) / (7 if avg else 1)
                    np.testing.assert_allclose(
                        expit(logodds), raw[i, j, 1 + 2 * m + avg], atol=1e-12
                    )
                    rows.append([name, i, s, avg, np.logaddexp(0, (1 - 2 * y[h]) * logodds).mean()])
    result = pd.DataFrame(rows, columns="arm order concentration averaged nll".split())
    result.to_csv(ROOT / "stable.csv", index=False)
    print(result.groupby(["arm", "concentration", "averaged"]).nll.mean().unstack())


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
