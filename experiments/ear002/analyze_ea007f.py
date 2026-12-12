"""Analysis of frozen fits. All released reference outcomes stay external."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logit
from scipy.stats import rankdata

from experiments.ear002.ea007f import ROOT, checked, panel


def metric(p, y):
    n = len(y)
    z = logit(p.clip(1e-12, 1 - 1e-12))
    score = np.where(y, p, 1 - p)
    with np.errstate(divide="ignore"):
        raw = -np.log(score).mean()

    def objective(w):
        x = w[0] + w[1] * z
        return np.mean(np.logaddexp(0, x) - y * x)

    slope = minimize(objective, [0.0, 1.0]).x[1]
    b = (p - y) ** 2
    extreme = (p < 0.05) | (p > 0.95)
    yy = y.astype(bool)
    ranks = rankdata(p)
    k = y.sum()
    auc = (ranks[yy].sum() - k * (k + 1) / 2) / k / (n - k)
    idx = np.argsort(-p)
    last = np.r_[p[idx][1:] != p[idx][:-1], True]
    hits = y[idx].cumsum()[last]
    ap = np.diff(np.r_[0, hits]) @ (hits / np.arange(1, n + 1)[last]) / k
    return dict(
        brier=b.mean(),
        raw=raw,
        nll=-np.log(score.clip(1e-12)).mean(),
        nll6=-np.log(score.clip(1e-6)).mean(),
        bias=(p - y).mean(),
        slope=slope,
        auc=auc,
        ap=ap,
        negative=b[~yy].mean(),
        positive=b[yy].mean(),
        extreme_error=(score < 0.05).mean(),
        extreme=extreme.mean(),
        coverage=np.isfinite(p).mean(),
        ece=sum(abs(((p - y) * m).mean()) for m in bins(p)),
    )


def bins(p):
    return [(p * 10).astype(int).clip(max=9) == i for i in range(10)]


def run(main, stress, lj):
    *_, g, s, y, ix, b = panel(main, stress)
    r = np.load(ROOT / "external.npz")
    rows = []
    diag = []

    def record(name, m, p, z):
        for i, q in enumerate(p):
            rows.append(dict(panel=name, method=m, order=i, **metric(q, z)))
        a = np.tile(z, len(p))
        for j, mask in enumerate(bins(p.flatten())):
            if mask.any():
                diag.append([name, m, j, mask.sum(), p.flatten()[mask].mean(), a[mask].mean()])

    groups = []
    for j, t in enumerate([0.5, 0.75]):
        for name, mask in [("stress", s), ("other", ~s)]:
            z = (y[mask] >= t).astype(int)
            preds = r["p"][:, j][:, mask]
            for k, m in enumerate(
                "ridge strong meta rich boost em early prior temp stack blend".split()
            ):
                record(name + str(t), m, preds[:, :, k], z)
                losses = (preds[:, :, k] - z) ** 2
                for key in np.unique(g[mask]):
                    groups.append([name, t, m, key, losses[:, g[mask] == key].mean()])
            if j == 0 and name == "stress":
                d = (preds[:, :, 5] - z) ** 2 - (preds[:, :, 0] - z) ** 2
                v = np.array([d[:, g[mask] == key].mean(1) for key in np.unique(g[mask])]).T
                rng = np.random.default_rng(9050000)
                a, c = [rng.multinomial(n, np.ones(n) / n, 4000) / n for n in v.shape]
                print("contrast", v.mean(), np.quantile(((a @ v) * c).sum(1), [0.025, 0.975]))
            delta = (r["ordinal"][:, mask] - (y[mask, None] >= np.arange(1, 5) / 4)) ** 2
            print(name, t, z.mean(), delta.mean(), delta[:, :, [1, 2]].mean())
    gold = (
        checked(lj, "08114df3b0f712ee8e56e6e31ef95ebdca4cf68903904d9261194a1089e5d9bd")
        .groupby("item_id")
        .gold.first()
    )
    counts = np.load(ROOT / "counts.npz")["p"]
    for j, name in enumerate(["verb", "difficulty", "noref"]):
        for k, m in enumerate("logit bin binavg beta2 beta2avg beta10 beta10avg".split()):
            record(name, m, counts[:, j, k], gold[gold.index.str.startswith("VBH")].to_numpy())
    frame = pd.DataFrame(rows)
    frame.to_csv(ROOT / "metrics.csv", index=False)
    pd.DataFrame(diag, columns="panel method bin count forecast observed".split()).to_csv(
        ROOT / "reliability.csv", index=False
    )
    pd.DataFrame(groups, columns="panel threshold method prompt brier".split()).to_csv(
        ROOT / "groups.csv", index=False
    )
    print(frame.groupby(["method", "panel"]).brier.mean().unstack().round(4).to_string())
    print(
        frame.query("panel=='stress0.5'")
        .groupby("method")[["nll", "slope", "auc", "extreme_error", "bias"]]
        .mean()
        .round(4)
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
