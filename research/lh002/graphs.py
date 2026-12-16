"""Blind transfer of chain factors onto supplied six-site graph templates."""

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import rel_entr, softmax

sys.path.insert(0, "noesis-0/src")
import core as d

X = np.array(list(itertools.product(range(2), repeat=6)))


def base(w, mode):
    pi, a, _ = d.tables(w)
    par = [0, 1, 2, 3, 4] if mode == "chain" else [0, 0, 1, 1, 2]
    v = pi[X[:, 0]]
    for j, k in enumerate(par, 1):
        v = v * a[j % 2, X[:, k], X[:, j]]
    if mode in ("loop", "composed"):
        v *= a[0, X[:, 5], X[:, 3]]
    if mode in ("parity", "composed"):
        v *= np.where(X[:, [3, 4, 5]].sum(1) % 2, 0.05, 0.95)
    return v / v.sum()


def posterior(w, mode, y):
    e = d.tables(w)[2][X]
    ll = np.einsum("btsv,ktsv->bk", d.obs_counts(y), np.stack([np.log1p(-e), np.log(e)], -1))
    return softmax(ll + np.log(base(w, mode)), 1)


def main():
    rows = []
    for seed in range(980020, 980032):
        rng = np.random.default_rng(seed)
        fitted = d.fit_hmm(seed, *d.generate(rng, 512, 8, "id"))
        for mode in ["tree", "loop", "parity", "composed", "changed"]:
            truth = d.TRUE.copy()
            if mode == "changed":
                truth[5:] = 1 - truth[5:]
            x = X[rng.choice(len(X), 1024, p=base(truth, mode))]
            y = (rng.random((len(x), 6, 2)) < d.tables(truth)[2][x]).astype(int)
            p = posterior(truth, mode, y)
            for approx in dict.fromkeys(["chain", "tree", mode]):
                t = time.process_time()
                q = posterior(fitted, approx, y)
                seconds = time.process_time() - t
                if approx == "chain":
                    u = np.tile(np.arange(6) % 2, (len(y), 1))
                    assert np.allclose(
                        d.predict(fitted, u, d.obs_counts(y), 3)[0], q @ X, atol=1e-11, rtol=0
                    )
                rows.append(
                    dict(
                        seed=seed,
                        mode=mode,
                        model=approx,
                        kl=rel_entr(p, q).sum(1).mean(),
                        rare=p[:, -1].mean(),
                        estimated=q[:, -1].mean(),
                        event_mae=abs(p[:, -1] - q[:, -1]).mean(),
                        cpu=seconds,
                        w=fitted.tolist(),
                    )
                )
    Path("results/lh002/graphs.json").write_text(json.dumps(rows))
    for key in dict.fromkeys((r["mode"], r["model"]) for r in rows):
        print(
            *key,
            np.mean(
                [
                    [r[k] for k in ["kl", "rare", "estimated", "event_mae", "cpu"]]
                    for r in rows
                    if (r["mode"], r["model"]) == key
                ],
                0,
            ),
        )


if __name__ == "__main__":
    main()
