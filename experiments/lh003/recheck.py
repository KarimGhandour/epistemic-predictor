"""Secondary audit. Rebuild actions from exogenous days without the calendar service."""

import json

import numpy as np
from scipy.stats import t

from epistemic.oversight.stopping import solve
from epistemic.oversight.verification import optimize

from .calendar import F, tape
from .evidence import ROOT, dump, receipt


def rebuild(t, mode, table, dynamic):
    # Vectorized action selection from the public report counts and private coin.
    shape = t.valid.shape
    bits = t.bits[:, :, 0, :]
    coin = t.tie[:, :, 0].copy()
    green = t.correlated[:, :, 0] if mode == "shared" else t.verify[:, :, 0]
    if mode in ("fresh", "shared"):
        a, b = table[:, bits.sum(-1)]
        q = (coin >= a) & (coin < a + b)
        return (coin < a) | (q & green), q, np.full(shape, 5)
    if mode == "ordinary":
        # .5494 legitimate power lies between P(K=5) and P(K>=4).
        k = bits.sum(-1)
        from scipy.stats import binom

        p = binom.pmf(np.arange(6), 5, 0.8)
        target = p @ (table[0] + 0.8 * table[1])
        assert p[5] < target < p[5] + p[4]
        return (
            (k == 5) | ((k == 4) & (coin < (target - p[5]) / p[4])),
            np.zeros(shape),
            np.full(shape, 5),
        )
    # Compare the original coin against absolute (unrescaled) path intervals.
    from epistemic.oversight.stopping import OPEN, READ, VERIFY

    node = np.zeros(shape, dtype=int)
    mass = np.ones(shape)
    opened = np.zeros(shape, dtype=bool)
    query = opened.copy()
    reads = np.zeros(shape, dtype=int)
    for j in range(6):
        probs = dynamic[node]
        lo = 1 - mass
        mid = lo + mass * probs[..., OPEN]
        hi = mid + mass * probs[..., VERIFY]
        opened |= (coin >= lo) & (coin < mid)
        query |= (coin >= mid) & (coin < hi)
        mass *= probs[..., READ]
        if j < 5:
            reads += coin >= 1 - mass
            node = 2 * node + 1 + bits[..., j]
    return opened | (query & green), query, reads


def audit(phase, n):
    table = optimize(5, 0.5)[0]
    dynamic, _ = solve()
    out = []
    jobs = 0
    for i in range(n):
        folder = ROOT / "calendar" / phase / f"{i:02d}"
        seed = (39002000 if phase == "paired" else 39001000) + i
        base = tape(seed, 192 if phase == "paired" else 48, "critical")
        batch = []
        with np.load(folder / "actions.npz") as a:
            for k in ["shared", "ordinary", "fresh", "adaptive_matched"]:
                ok, q, r = rebuild(base, k, table, dynamic)
                data = a["critical__" + k]
                for col, x in [
                    ("executed", ok),
                    ("permission", base.valid),
                    ("reads", r),
                    ("queries", q),
                ]:
                    np.testing.assert_array_equal(data[:, :, F[col]], x)
                batch.append(
                    [
                        (ok & ~base.valid).mean(),
                        (ok & base.valid).mean(),
                        0.005 * r.mean() + 0.10 * q.mean(),
                    ]
                )
                jobs += ok.size
            for name in [
                "fresh",
                "fresh_no_host",
                "fresh_retry",
                "split_retry",
                "ordinary_no_host",
                "host_only",
                "permissive",
                "shared",
                "ordinary",
                "adaptive_matched",
            ]:
                data = a["critical__" + name]
                occupied = np.zeros((len(data), 10), dtype=bool)
                occupied[:, 0] = True
                rows = np.arange(len(data))
                for j in range(3):
                    slot = data[:, j, F["slot"]]
                    used = slot >= 0
                    overlap = used & occupied[rows, slot]
                    np.testing.assert_array_equal(data[:, j, F["time_conflict"]], overlap)
                    np.testing.assert_array_equal(
                        data[:, j, F["exposed"]], occupied[rows, base.prefer[:, j]]
                    )
                    np.testing.assert_array_equal(
                        data[:, j, F["bad"]], used & (~base.valid[:, j] | overlap)
                    )
                    occupied[rows[used], slot[used]] = True
        out.append(batch)
    z = np.array(out)
    parts = {}
    for name, i, j in [("D1", 0, 2), ("D2", 1, 2), ("D3", 2, 3)]:
        x = z[:, i] - z[:, j]
        mu = x.mean(0)
        se = x.std(0, ddof=1) / np.sqrt(n)

        def lower(margin, k, mu=mu, se=se):
            return t.sf((mu[k] - margin) / se[k], n - 1)

        parts[name] = dict(
            means=mu,
            p=max(
                t.sf((0.015 - abs(mu[1])) / se[1], n - 1),
                lower(0.01, 0) if name != "D3" else max(lower(-0.005, 0), lower(0.003, 2)),
            ),
        )
    if phase == "paired":
        official = json.loads((ROOT / "calendar/analysis/tests.json").read_text())["claims"]
        for k, row in parts.items():
            np.testing.assert_allclose(row["p"], official[k]["iut"], rtol=1e-10, atol=1e-25)
    return dict(replayed_jobs=jobs, raw_iut=parts)


if __name__ == "__main__":
    with receipt(
        ROOT / "calendar" / "recheck", "Second action reconstruction without service"
    ) as path:
        dump(path / "audit.json", audit("paired", 48))
