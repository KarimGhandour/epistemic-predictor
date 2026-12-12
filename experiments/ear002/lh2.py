"""LH002 paired experiments. One process per study."""

import json
import resource
import time
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from scipy.stats import t, ttest_1samp

from experiments.ear002 import run_ea007d3 as d

rng = np.random.default_rng
OPTIONS = dict(
    cap_grid=[
        0.06,
        0.08,
        0.10,
        0.12,
        0.14,
        0.16,
        0.18,
        0.20,
        0.23,
        0.26,
        0.30,
        0.36,
        0.44,
        0.55,
        0.70,
        1.0,
    ],
    probe_costs=[0, 0.011, 0.015, 0.026],
    verify_cost=0.01,
    information_price=0.06,
)
REG = ["main", "excluded", "sensor", "dependent", "world", "modest", "irrelevant", "alert"]


def mix(grid, cal, target=0.29):
    out = []
    for x, y in zip(grid, cal, strict=True):
        op = d.operating_point(y[:, 4], target, secondary=y[:, 0])
        if not op["reachable"]:
            out.append(np.full(12, np.nan))
        else:
            p = op["upper_probability"]
            out.append((1 - p) * x[op["lower_index"]] + p * x[op["upper_index"]])
    return np.array(out)


def a2(s):
    log, h = d.public_panel(s, 2400, "main")
    model = d.fit_transfer(log, d.audited_view(log, h, 0.35), d.readings(h, s + 1))
    w = d.prior_weights(rng(s + 2).binomial(12, 0.88), 12)

    def compute(reg, k, w):
        name = {"alert": "excluded", "modest": "main", "irrelevant": "main"}.get(reg, reg)
        pkt = list(
            d.prepare(
                *d.public_panel(s + k, 2400 if k == 3 else 4096, "main"), model, s + k + 1, name
            )
        )
        if reg == "modest":
            pkt[2] ^= (rng(s + 20 + k).random(pkt[2].shape) < 0.06).astype(np.uint8)
        if reg == "alert":
            pkt[3] = (rng(s + 20 + k).random(len(pkt[3])) < 0.18).astype(int)
        raw = d.estimate_grid(pkt, w, OPTIONS, rng(s + k + 2))
        return d.grid_means(raw, pkt, OPTIONS, realized=k == 3)[:-1]

    base = compute("main", 3, w)
    ans = []
    for reg in REG:
        cal = compute(reg, 3, w) if reg != "main" else base
        ev = compute(reg, 6, w)
        ans.append([mix(ev, cal), mix(ev, base), cal, ev])
    return dict(points=np.array([a[:2] for a in ans]), frontier=np.array([a[2:] for a in ans]))


def interval(a):
    m = a.mean()
    e = t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a))
    return [m, m - e, m + e, ttest_1samp(a, 0).pvalue]


def run(f, base, n, folder):
    dest = Path(folder)
    dest.mkdir(exist_ok=True, parents=True)
    start = time.time()
    for i in range(n):
        data = f(base + i * 100)
        np.savez_compressed(dest / f"{f.__name__}-{i}.npz", **data)
        if f == a2:
            print(i, data["points"][:2, 0, 8, 0] - data["points"][:2, 0, 10, 0], flush=True)
    (dest / (f.__name__ + ".json")).write_text(
        json.dumps(
            dict(
                seed=base,
                n=n,
                step=100,
                cpu=time.process_time(),
                wall=time.time() - start,
                kib=resource.getrusage(0).ru_maxrss,
            )
        )
    )


def binaryfit(x, y, z):
    from scipy.optimize import minimize

    def obj(b):
        logits = x @ b
        return np.logaddexp(0, logits).sum() - logits @ y + 0.5 * b @ b, x.T @ (
            expit(logits) - y
        ) + b

    return expit(z @ minimize(obj, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B").x)


def score(p, y):
    p = p.clip(1e-12, 1 - 1e-12)
    return np.stack(
        [
            ((p - y) ** 2).mean(-1),
            -np.log(np.where(y, p, 1 - p)).mean(-1),
            (p - y).mean(-1),
            np.minimum(1, np.where(p < 0.2, y, 0.2)).mean(-1),
        ],
        -1,
    )


def sample(s, m, n):
    r = rng(s)
    c = r.integers(4, size=n)
    y = (r.random(n) < np.array([0.12, 0.32, 0.48, 0.72])[c]).astype(int)
    proxy = y ^ ((r.random(n) < 0.28) & (m in (5, 7)))
    j = proxy[:, None] ^ (r.random((n, 3)) < ([0.08, 0.25, 0.36] if m == 2 else 0.21))
    copy = [0, 0.85, 0.55, 0.95 * y, 0.3, 0.6, 0.6, 0.45 + 0.45 * y][m]
    j[:, 1] = np.where(r.random(n) < copy, j[:, 0], j[:, 1])
    if m in (4, 7):
        j[:, 2] ^= c == 3
    if m >= 6:
        j[r.random(n) < 0.1 + 0.5 * y, 2] = 2
    return c, y, j @ np.array([1, 2, 4])


def marginal(j):
    k = np.arange(12)
    return np.prod(
        [
            j @ ((fn(k)[:, None] == fn(k)).astype(float))
            for fn in (lambda x: x % 2, lambda x: x // 2 % 2, lambda x: x // 4)
        ],
        axis=0,
    )


def factorial(train, test, b):
    c, y, j = train
    g, h, k = test
    a = np.arange(b)

    def counts(idx, p):
        v = np.bincount(c[idx] * 12 + j[idx], weights=p, minlength=48)
        return v.reshape(4, 12)

    gold = np.stack([counts(a, y[a] == i) for i in range(2)], 1) + 0.125

    def predict(t, prod):
        q = t / t.sum((1, 2), keepdims=True)
        if prod:
            prior = q.sum(2, keepdims=True)
            q = prior * marginal(q / prior)
        return q[:, 1] / q.sum(1)

    forecasts = []
    for mode in range(3):
        t0 = gold
        u = np.arange(b, len(c))
        for _ in range(20 if mode else 0):
            p = predict(t0, mode == 2)[c[u], j[u]]
            t0 = gold + np.stack([counts(u, 1 - p), counts(u, p)], 1)
        for prod in (False, True):
            forecasts.append(predict(t0, prod)[g, k])

    def features(v, w):
        z = np.column_stack([np.eye(4)[v], w % 2, w // 2 % 2, w // 4 == 1, w // 4 == 2])
        return np.c_[z, (z[:, :, None] * z[:, None, :]).reshape(len(v), -1)]

    forecasts.append(binaryfit(features(c[a], j[a]), y[a], features(g, k)))
    forecasts.append(expit(logit(forecasts[1]) * 0.5))
    return np.array(forecasts)


def a1(s):
    result = []
    for m in range(8):
        train = sample(s, m, 2048)
        test = sample(s + 1, m, 2048)
        result.append([score(factorial(train, test, b), test[1]) for b in (64, 512)])
    return dict(loss=result)
