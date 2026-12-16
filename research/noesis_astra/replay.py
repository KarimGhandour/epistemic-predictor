import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch as t
from tree import clamp, factors, fit, infer, marg

root = Path("../../noesis-0")
sys.path.append(str(root / "src"))
from core import TRUE, generate  # noqa: E402


def query(w, u, y):
    par = list(range(-1, 7))
    a, local = factors(w, u, y, "ind")
    z, q = infer(a, local, par)
    mask = t.full_like(u, -1)
    mask[:, -4:] = 1
    return marg(q, par), (infer(a, local + clamp(mask), par)[0] - z).exp()


def kl(p, q):
    return float((p * (p / q).log()).sum(-1).mean())


rows = []
for r in csv.DictReader((root / "results/latent.csv").open()):
    if r["mode"] != "id":
        continue
    s = int(r["seed"])
    w = t.tensor(np.load(root / f"weights/em-{s}.npz")["hmm"])
    _, u, y = map(t.tensor, generate(np.random.default_rng(991000 + s * 101), 384, 8, "id"))
    p, event = query(t.tensor(TRUE), u, y)
    q, est = query(w, u, y)
    joint = kl(t.stack([event, 1 - event], 1), t.stack([est, 1 - est], 1))
    assert (
        abs(kl(p, q) - float(r["marginal_kl"])) < 1e-11
        and abs(joint - float(r["joint_kl"])) < 1e-11
    )
    _, a, b = map(t.tensor, generate(np.random.default_rng(s), 1536, 8, "id"))
    g = t.Generator().manual_seed(990 + s)
    starts = [w.logit()] + [t.randn(9, dtype=t.double, generator=g) for _ in range(3)]
    best, h = fit(a, b, t.full_like(a, -1), list(range(-1, 7)), "ind", starts)
    assert abs(h[0][1] + float(r["train_loglik"])) < 1e-10
    rows.append(
        dict(
            seed=s,
            original=kl(p, q),
            joint=joint,
            continued=kl(p, query(h[0][2], u, y)[0]),
            selected=kl(p, query(best, u, y)[0]),
            starts=[(x, y, w.tolist()) for x, y, w in h],
        )
    )
    print(s, rows[-1]["original"], rows[-1]["continued"], rows[-1]["selected"], h[0][:2])
Path("../../results/noesis_astra/replay.json").write_text(json.dumps(rows, indent=2))
