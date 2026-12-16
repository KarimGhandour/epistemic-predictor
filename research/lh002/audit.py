"""Independent direct sums for all primary forecasts from archived logits."""

import gzip
import json
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import expit, rel_entr, softmax

root = Path("results/lh002")
x = np.array(list(product(range(2), repeat=4)))
y = np.array(list(product(range(3), repeat=4)))
mask = (
    np.all((y[:, None] == x) | (y[:, None] == 2), 2)
    * np.prod(np.where(y == 2, 0.25, 0.75), 1)[:, None]
)


def table(p, mode, r):
    a = np.broadcast_to(p, (2, 16, 4)).copy()
    if mode in ("star", "cluster"):
        sl = slice(1, None, 2 if mode == "cluster" else 1)
        a[:, :, sl] = (1 - r) * a[:, :, sl] + r * x[:, 0:1]
    base = np.prod(np.where(x, a, 1 - a), 2)
    if mode in ("exact", "noisy"):
        err = 0.12 if mode == "noisy" else 0.0
        noisy = np.array([np.prod(np.where(x == v, 1 - err, err), 1) for v in range(2)])
        return (1 - r) * base + r * np.c_[1 - p[:, 0, 0], p[:, 0, 0]] @ noisy
    return base


def verify():
    count = 0
    for mode in ("exact", "noisy", "star", "cluster"):
        p = np.array([0.19, 0.81])[:, None, None] + (
            np.linspace(-0.14, 0.14, 4) if mode in ("star", "cluster") else 0
        )
        true = np.array([[0.68], [0.32]]) * table(p, mode, 0.65) @ mask.T
        models = json.load(gzip.open(root / f"m4-{mode}-0.json.gz"))["models"]
        for name in ("exact", "joint", "ind"):
            fit = models[name]
            for i, target in enumerate(fit["kl"]):
                v = [np.array(z[i]) for z in fit["params"]]
                q = (
                    softmax(v[0], axis=1)
                    if name == "joint"
                    else table(expit(v[0])[:, None, :], name, expit(v[-1]))
                )
                obs = expit(np.array([-v[1], v[1]]))[:, None] * q @ mask.T
                score = (rel_entr(true / true.sum(0), obs / obs.sum(0)) * true.sum(0)).sum()
                assert abs(score - target) < 1e-11
                count += 1
    for path in root.glob("metrics*.npz"):
        a = np.load(path)
        assert a["paired"].max() < 1e-11
        assert all(np.isfinite(a[k]).all() for k in a)
    print(count, "measurement scores reconstructed")


if __name__ == "__main__":
    verify()
