import json
from pathlib import Path

import numpy as np

from experiments.ear002.lh2 import REG, interval

root = Path("results/OPEN-WORLD-001")


def load(name, key):
    a = sorted(root.glob(("A?/" if name.startswith("a") else "B/") + name + "-*.npz"))
    assert len(a) == (48 if name.startswith("a") else 64)
    return np.stack([np.load(p)[key] for p in a])


def pair(a, b):
    x = [interval(a), interval(b)]
    i, j = np.argsort([r[-1] for r in x])
    x[i].append(min(1, 2 * x[i][-1]))
    x[j].append(max(x[i][-1], x[j][-1]))
    return x


def main():
    a = load("a1", "loss")
    b = load("a2", "points")
    m = a[:, 1, 1, :, 0]
    d = b[:, :, :, 8] - b[:, :, :, 10]
    assert np.isfinite(d[:, :2, 0]).all()
    res = dict(
        A=pair(m[:, 5] - m[:, 4] - m[:, 1] + m[:, 0], d[:, 1, 0, 0] - d[:, 0, 0, 0]),
        factorial=a.mean(0).tolist(),
        arms=b[:, :2, 0][:, :, [8, 10], :7].mean(0).tolist(),
        operations={
            r: [interval(d[:, i, 0, 0]), interval(d[:, i, 0, 4]), interval(d[:, i, 1, 0])]
            for i, r in enumerate(REG)
        },
    )
    u = load("b1", "scale")
    v = load("b2", "sequence")
    res.update(
        B=pair(u[:, 0, 0] - u[:, -1, 0], v[:, 4, 2, 0] - v[:, 4, 3, 0]),
        scale=u.mean(0).tolist(),
        seq=v.mean(0).tolist(),
        gru=load("recurrent", "gru").mean(0).tolist(),
    )
    (root / "summary.json").write_text(json.dumps(res, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
