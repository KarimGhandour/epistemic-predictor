"""Paired inference. One row per independent fitted and calibrated experiment."""

import numpy as np
from scipy.stats import t


def describe(x, boot=None):
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("need complete independent scalar estimates")
    m = x.mean()
    sd = x.std(ddof=1)
    se = sd / np.sqrt(len(x))
    h = t.ppf(0.975, len(x) - 1) * se
    row = {"mean": m, "sd": sd, "n": len(x), "lo": m - h, "hi": m + h}
    if boot is not None:
        row["paired_percentile95"] = np.quantile(x[boot].mean(1), [0.025, 0.975]).tolist()
    return row


def minimum(values, threshold=0, boot=None):
    x = np.asarray(values, dtype=float)
    record = describe(x, boot)
    sd = record["sd"]
    margin = record["mean"] - threshold
    if sd < 1e-14:
        # Avoid claiming significance for a point mass from a small sample.
        p = 1.0
    else:
        p = float(t.sf(margin * np.sqrt(len(x)) / sd, len(x) - 1))
    return dict(
        **record,
        threshold=threshold,
        p=p,
        observations=x.tolist(),
        standardized=record["mean"] / sd if sd > 1e-14 else None,
    )


def equivalent(values, margin, center=0):
    d = np.asarray(values, dtype=float) - center
    a = describe(d)
    h = t.ppf(0.95, len(d) - 1) * a["sd"] / np.sqrt(len(d))
    p = max(minimum(d, -margin)["p"], minimum(-d, -margin)["p"])
    return dict(
        **a,
        center=center,
        margin=margin,
        lo90=a["mean"] - h,
        hi90=a["mean"] + h,
        p=p,
        achieved=bool(p < 0.05),
        deviations=d.tolist(),
    )


def holm(tests):
    """Intersection–union gates, then Holm over the named composite claims."""
    groups = {name: max(v["p"] for v in parts.values()) for name, parts in tests.items()}
    running = 0
    rows = {}
    for i, name in enumerate(sorted(groups, key=groups.get)):
        running = max(running, min(1.0, (len(groups) - i) * groups[name]))
        rows[name] = dict(parts=tests[name], iut=groups[name], holm=running, pass_05=running < 0.05)
    return rows
