"""New independent worlds for DOT NOESIS-1, import pinned core via PYTHONPATH."""

import hashlib
import itertools
import json
import time
from pathlib import Path

import core as d
import numpy as np
from scipy.special import rel_entr, softmax

assert (
    hashlib.sha256(Path(d.__file__).read_bytes()).hexdigest()
    == "db78861a74800803279a89369e3bc686e32557eae6a43ee3745aad02f5f4c727"
)
X = np.array(list(itertools.product(range(2), repeat=6)))
D = d.Design(6)


def world(changed):
    p = np.array([[0.09, 0.23, 0.32, 0.21, 0.17, 0.28], [0.76, 0.83, 0.67, 0.68, 0.9, 0.65]])
    x = D.patterns
    emission = []
    for row in p:
        a = np.tile(row, (64, 1))
        a[:, 1:4] = 0.2 * row[1:4] + 0.8 * (x[:, 0:1] if not changed else 1 - x[:, 0:1])
        emission.append(np.prod(np.where(x, a, 1 - a), 1))
    return d.Model(
        np.array([0.82, 0.18]),
        np.array([[[0.93, 0.07], [0.46, 0.54]], [[0.79, 0.21], [0.26, 0.74]]]),
        np.array(emission),
        np.ones(2, bool),
    )


def prior(m, u, mode):
    mass = np.tile(m.pi[X[:, 0]], (len(u), 1))
    for j, k in enumerate([0, 1, 2, 3, 4] if mode == "chain" else [0, 0, 1, 1, 2], 1):
        mass *= m.A[u[:, j, None], X[:, k], X[:, j]]
    if mode == "loop":
        mass *= m.A[0, X[:, 4], X[:, 2]] * np.where(X[:, [1, 3, 5]].sum(1) % 2, 0.08, 0.92)
    return mass / mass.sum(1, keepdims=True)


def sample(r, m, n, mode):
    u = r.integers(2, size=(n, 6))

    def draw(p):
        return (r.random((*p.shape[:-1], 1)) > p.cumsum(-1)[..., :-1]).sum(-1)

    x = X[draw(prior(m, u, mode))]
    y = D.patterns[draw(m.E[x])]
    return u, x, np.where(r.random(y.shape) < 0.25, -1, y)


def infer(m, u, y, mode):
    compatible = np.all((D.masks[:, None] == -1) | (D.masks[:, None] == D.patterns), 2)
    table = (compatible @ m.E.T)[D.encode(y)]
    ll = sum(np.log(table[:, j, X[:, j]]) for j in range(6))
    return softmax(ll + np.log(prior(m, u, mode)), 1)


def run(seed):
    r = np.random.default_rng(seed)
    truth = world(False)
    u, x, y = sample(r, truth, 384, "chain")
    labels = np.where(r.random(x.shape) < 0.05, x, -1)
    fits = {}
    for name, a in [("joint", 0.8), ("reduced", 0.05), ("independent", 0.8)]:
        start = time.process_time()
        model, ll = d.fit(
            D,
            u,
            y,
            labels,
            2,
            range(3),
            "joint" if name == "reduced" else name,
            seed + 100,
            alpha=a,
        )
        fits[name] = dict(
            cpu=time.process_time() - start,
            ll=ll,
            labels=int((labels >= 0).sum()),
            pi=model.pi.tolist(),
            A=model.A.tolist(),
            E=model.E.tolist(),
        )
        try:
            d.future(model, model.pi, [2])
        except ValueError:
            pass
        else:
            raise AssertionError
    for mode in ["tree", "chain", "loop", "changed"]:
        truth = world(mode == "changed")
        u, x, y = sample(r, truth, 512, mode)
        p = infer(truth, u, y, mode)
        for fit in fits.values():
            m = d.Model(
                *[np.array(fit[k]) for k in ["pi", "A", "E"]], np.array([True, True, False])
            )
            start = time.process_time()
            q = infer(m, u, y, mode)
            cpu = time.process_time() - start
            if mode == "chain":
                post, event, _ = d.query(m, D, u, y, 1, 6)
                assert np.allclose(post[:, :, 1], q @ X, atol=1e-11, rtol=0) and np.allclose(
                    event, q[:, -1], atol=1e-11, rtol=0
                )
            fit[mode] = dict(
                cpu=cpu,
                kl=rel_entr(p, q).sum(1).mean() / 6,
                true=p[:, -1].mean(),
                estimated=q[:, -1].mean(),
                mae=abs(p[:, -1] - q[:, -1]).mean(),
            )
    return fits


if __name__ == "__main__":
    rows = {s: run(s) for s in range(984500, 984524)}
    Path("results/lh002/candidate.json").write_text(json.dumps(rows, allow_nan=False))
