"""Arguments: partner archive, parent CSV, stress CSV."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.ear002.c2 import cross, out, rng, save
from experiments.ear002.ea007f import JUDGES, latent, logistic, panel


def stats(root):
    result = {}
    ps = []
    for i, (file, key) in enumerate(
        zip(
            ["f1_coinflip_p1_matrix", "f2_p2_vector", "f1_ljer_p3_matrix", "f3_p4_matrix"],
            ["p1_diff_matrix", "p2_diff_vec", "p3_nll_diff_matrix", "p4_blocked"],
            strict=True,
        )
    ):
        a = np.load(root / (file + ".npz"))[key]
        a = a.reshape(len(a), -1)
        seed = 9109001 + i
        g = rng(seed)
        for k in a.shape:
            g.multinomial(k, np.ones(k) / k, 4000)
        for v in (a.mean(1), a.mean(0)):
            if len(v) > 1:
                null = g.choice([-1, 1], (4000, len(v))) @ v / len(v)
                p = (1 + int((abs(null) >= abs(a.mean()) - 1e-12).sum())) / 4001
        ps.append(p)
        result[key] = [*cross(a, seed), p]
    order = np.argsort(ps)
    result["holm"] = np.maximum.accumulate(np.array(ps)[order] * np.arange(4, 0, -1))[
        np.argsort(order)
    ].tolist()
    return result


def ladder(root, main, stress):
    basic, _, (cat, size), init, _, mask, h, *_ = panel(main, stress)
    df = pd.read_csv(main)
    x = df[list(JUDGES)].fillna(0.5).values
    y = (h >= 0.5).astype(float)
    names, g = np.unique(df.Prompt, return_inverse=True)
    groups = np.unique(g[mask])
    results = {}
    for remove in [False, True]:
        losses = []
        counts = []
        for order in range(12):
            folds = np.empty(len(names), int)
            base = 9101000
            folds[rng(base + order).permutation(len(names))] = np.arange(len(names)) % 5
            pred = np.zeros((len(h), 4))
            for fold in range(5):
                tr = np.flatnonzero((folds[g] != fold) & ~(mask & remove))
                te = np.flatnonzero((folds[g] == fold) & mask)
                rel = np.sort(rng(base + 100 * order + fold).choice(len(tr), 386, replace=False))
                lab = tr[rel]
                counts.append([mask[tr].sum(), mask[lab].sum()])
                center = x[lab].mean(0)
                z = x[lab] - center
                pred[te, 0] = (
                    y[lab].mean()
                    + (x[te] - center) @ np.linalg.solve(z.T @ z + 10 * np.eye(6), z.T @ y[lab])
                ).clip(0.0001, 0.9999)
                pred[te, 1] = logistic(basic[lab], y[lab], basic[te], 0.008)
                for j, start in enumerate([np.full(len(tr), y[lab].mean()), init[tr]]):
                    pred[te, 2 + j] = latent(cat[tr], cat[te], size, rel, y[lab], start)
            err = (pred - y[:, None]) ** 2
            losses.append([err[mask & (g == k)].mean(0) for k in groups])
        a = np.array(losses)
        np.savez_compressed(out / f"pool_{int(remove)}.npz", loss=a, counts=counts)
        if not remove:
            ref = np.load(root / "f1_coinflip_p1_matrix.npz")["p1_diff_matrix"]
            print(np.max(abs(a[:, :, 2] - a[:, :, 0] - ref)), flush=True)
            results["max_error"] = float(np.max(abs(a[:, :, 2] - a[:, :, 0] - ref)))
        results[str(remove)] = [a.mean((0, 1)).tolist(), np.mean(counts, 0).tolist()]
    return results


if __name__ == "__main__":
    root = Path(sys.argv[1]) / "results/EA-007F"
    save("contrasts", lambda: stats(root))
    save("ladder", lambda: ladder(root, *map(Path, sys.argv[2:])))
