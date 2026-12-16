"""Read-only public NOESIS-0 integrity and saved vector replay."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch as t
from pilot import OUT, draw, metrics

src = Path("../../noesis-0")
entries = (src / "CHECKSUMS.sha256").read_text().splitlines()
for line in entries:
    sha, name = line.split(maxsplit=1)
    assert hashlib.sha256((src / name).read_bytes()).hexdigest() == sha
weights = list((src / "weights").glob("*.npz"))
for path in weights:
    with np.load(path, allow_pickle=False) as archive:
        assert all(np.isfinite(a).all() for a in archive.values())
total = sum(len(list(csv.DictReader(p.open()))) for p in (src / "results").glob("*.csv"))
assert total == 548 and len(weights) == 18
errors = []
for seed in range(860100, 860112):
    with np.load(OUT / f"{seed}.npz") as archive:
        for r in json.loads((OUT / f"{seed}.json").read_text())["rows"]:
            k = 15 if r["panel"] == "deep" else 7
            branch = r["panel"] == "branch"
            _, _, par, x = draw(seed + 10000 + 1000 * (k + int(branch)), 384, k, 0, branch)
            key = f"{r['law']}_{r['pct']}_{r['method']}_{r['panel']}"
            p = t.tensor(archive[r["law"] + "_" + r["panel"] + "_oracle"])
            q = t.tensor(archive[key]).double().log_softmax(-1)
            check = metrics(p, q, par, x)
            for name in ["kl", "excess", "brier", "event_mae", "tail_log10"]:
                if r[name] is None:
                    assert check[name] is None
                else:
                    errors.append(abs(check[name] - r[name]))
assert max(errors) < 1e-5
print(
    "Inventory, weights, CSV rows, scores, max gap",
    len(entries),
    len(weights),
    total,
    len(errors),
    max(errors),
)
