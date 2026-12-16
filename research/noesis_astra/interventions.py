import json
import sys
import time

import torch as t
from pilot import OUT, W, draw, fit, metrics, posterior


def run(s):
    tick = time.process_time()
    rows = []
    for method, kind, control, forced in [
        ("ML", "copy", None, 0),
        ("MAP", "copy", None, 0),
        ("joint", "joint", None, 0),
        ("ind", "ind", None, 0),
        ("missing", "copy", 0, 0),
        ("do", "copy", None, 179),
    ]:
        u, y, par, x = draw(s, 512, 7, 0.65, control=control, forced=forced)
        label = t.full_like(x, -1)
        chosen = t.randperm(x.numel(), generator=t.Generator().manual_seed(s + 250))[:179]
        if forced:
            label[:forced, 0] = x[:forced, 0]
        else:
            label.flatten()[chosen] = x.flatten()[chosen]
        starts = t.randn(3, 13, generator=t.Generator().manual_seed(s), dtype=t.double)[
            :, : dict(ind=9, copy=10, joint=13)[kind]
        ]
        w, h = fit(u, y, label, par, kind, starts, 1e-7, method != "ML", forced)
        for setting in [None, 1]:
            v, z, p, truth = draw(s + 10000, 384, 7, 0.65, control=setting)
            oracle = posterior(t.cat([W, W.new_tensor([0.65])]), v, z, p, "copy")
            q = posterior(w, v, z, p, kind)
            rows.append(
                dict(
                    seed=s,
                    method=method,
                    control=setting,
                    fit=w.tolist(),
                    starts=[(a, b, c.tolist()) for a, b, c in h],
                    **metrics(oracle, q, p, truth),
                )
            )
    (OUT / f"{s}.json").write_text(
        json.dumps(dict(rows=rows, cpu=time.process_time() - tick), allow_nan=False)
    )


if __name__ == "__main__":
    run(int(sys.argv[1]))
