"""Exploratory post-fit Chow-Liu projection from DOT joint factors, no test fitting."""

import json
from pathlib import Path

import numpy as np
from candidate import D, d, infer, sample, world
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.special import rel_entr


def tree(e):
    x = D.patterns
    freq = np.stack([np.bincount(x[:, i], weights=e, minlength=2) for i in range(6)])
    mi = np.zeros((6, 6))
    tables = {}
    for i in range(6):
        for j in range(i):
            joint = np.bincount(2 * x[:, i] + x[:, j], weights=e, minlength=4).reshape(2, 2)
            mi[i, j] = rel_entr(joint, np.outer(freq[i], freq[j])).sum()
            tables[i, j] = joint
    base = np.prod(freq[np.arange(6), x], axis=1)
    for i, j in zip(*minimum_spanning_tree(np.tril(-1 - mi, -1)).nonzero(), strict=True):
        base *= tables[i, j][x[:, i], x[:, j]] / (freq[i, x[:, i]] * freq[j, x[:, j]])
    assert abs(base.sum() - 1) < 1e-10
    return base


def main():
    root = Path("results/lh002")
    panels = json.loads((root / "candidate.json").read_text())
    rows = []
    for seed, models in panels.items():
        r = np.random.default_rng(int(seed))
        sample(r, world(False), 384, "chain")
        r.random((384, 6))
        fit = models["joint"]
        m = d.Model(*[np.array(fit[k]) for k in ["pi", "A", "E"]], np.array([True, True, False]))
        for mode in ["tree", "chain", "loop", "changed"]:
            truth = world(mode == "changed")
            u, _, y = sample(r, truth, 512, mode)
            p = infer(truth, u, y, mode)
            for method in ["joint", "projection"]:
                model = d.Model(
                    m.pi,
                    m.A,
                    np.stack([tree(e) for e in m.E]) if method == "projection" else m.E,
                    m.support,
                )
                q = infer(model, u, y, mode)
                kl = rel_entr(p, q).sum(1).mean() / 6
                if method == "joint":
                    assert abs(kl - fit[mode]["kl"]) < 1e-12
                error = abs(p[:, -1] - q[:, -1])
                rank = np.argsort(-(q * np.log(q)).sum(1))
                rows.append(
                    dict(
                        seed=seed,
                        mode=mode,
                        method=method,
                        kl=kl,
                        mae=error.mean(),
                        half=error[rank[:256]].mean(),
                    )
                )
    (root / "projection.json").write_text(json.dumps(rows))
    for mode in ["tree", "chain", "loop", "changed"]:
        for method in ["joint", "projection"]:
            print(
                mode,
                method,
                np.mean(
                    [
                        [v[k] for k in ["kl", "mae", "half"]]
                        for v in rows
                        if v["method"] == method and v["mode"] == mode
                    ],
                    0,
                ),
            )


if __name__ == "__main__":
    main()
