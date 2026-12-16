"""Independent enumeration, constructive counterexamples and stationary residuals."""

import json
import time
from fractions import Fraction as Q
from itertools import product

import numpy as np
import torch as t
from pilot import OUT, W, draw, event, posterior
from tree import factors, infer, marg


def worlds(w, u, y, par):
    # Exact rational posterior, including when either or both readings are missing.
    w = list(map(Q, map(float, w)))
    mass = []
    for x in product([0, 1], repeat=len(par)):
        prob = Q(1)
        for i, h in enumerate(x):
            a = w[0] if not i else w[1 + 2 * int(u[i]) + x[par[i]]]
            prob *= a if h else 1 - a
            a, b = w[5 + 2 * h : 7 + 2 * h]
            lik = Q()
            for j, k in product([0, 1], repeat=2):
                if int(y[i, 0]) in (-1, j) and int(y[i, 1]) in (-1, k):
                    lik += (a if j else 1 - a) * (
                        (1 - w[9]) * (b if k else 1 - b) + w[9] * (j == k)
                    )
            prob *= lik
        mass.append(prob)
    return mass


def certificate(mass, n, steps):
    # Single-site random-scan heat bath. Phi is rounded, residual evaluated exactly.
    index = np.arange(len(mass))
    neighbors = index[:, None] ^ (1 << np.arange(n))
    kernel = [[mass[k] / (mass[i] + mass[k]) / n for k in nb] for i, nb in enumerate(neighbors)]
    kp = np.array(kernel, float)
    f = (index % 16 == 15).astype(int)  # all four leaves
    phi = np.zeros_like(f, dtype=float)
    target = sum(m for m, y in zip(mass, f, strict=True) if y) / sum(mass)
    out = []
    for j in range(steps + 1):
        if j in {0, 4, 32, 128, steps}:
            v = [Q.from_float(float(z)) for z in phi]
            res = [
                int(f[i]) + sum(p * (v[k] - v[i]) for k, p in zip(nb, kernel[i], strict=True))
                for i, nb in enumerate(neighbors)
            ]
            lo, hi = min(res), max(res)
            assert lo <= target <= hi
            out.append([j, float(lo), float(hi), float(target)])
        phi += f + (kp * (phi[neighbors] - phi[:, None])).sum(1)
        phi -= phi[0]
    return out


def run():
    w = t.cat((W, t.tensor([0.65], dtype=t.double)))
    u, y, par, x = draw(900001, 8, 7, 0.65)
    err = []
    for branch in (False, True):
        u, y, par, x = draw(900001, 8, 7, 0.65, branch)
        q = posterior(w, u, y, par, "copy")
        config = list(product((0, 1), repeat=7))
        for i in range(len(u)):
            weights = worlds(w, u[i], y[i], par)
            p = np.array([float(m / sum(weights)) for m in weights])
            log = t.stack(
                [sum(q[i, j, h[par[j]] if j else 0, h[j]] for j in range(7)) for h in config]
            )
            err.append(abs(p - log.exp().numpy()).max())
            leaves = [j for j in range(7) if j not in par]
            assert (
                abs(event(q, par)[i].exp().item() - p[np.array(config)[:, leaves].all(1)].sum())
                < 1e-12
            )
    assert max(err) < 1e-12
    # Exact support counterexample. With u=0 everywhere, changes to A[1] are invisible.
    a = w.clone()
    a[3:5] = t.tensor([0.01, 0.02], dtype=t.double)
    zero = t.zeros_like(u)
    missing = t.full_like(y, -1)
    assert t.equal(
        infer(*factors(w, zero, y, "copy"), par)[0], infer(*factors(a, zero, y, "copy"), par)[0]
    )
    alternative = [
        float(marg(posterior(v, t.ones_like(u), missing, par, "copy"), par)[0, 1, 1])
        for v in [w, a]
    ]
    # Hold each sensor marginal fixed, vary only a common-record probability.
    deps = []
    for rho in [0, 0.25, 0.5, 0.75, 1]:
        acc = 0.0
        for i, j in product([0, 1], repeat=2):

            def likelihood(r, i=i, j=j):
                return (
                    np.array(
                        [
                            (p if i else 1 - p) * ((1 - r) * (p if j else 1 - p) + r * (i == j))
                            for p in [0.2, 0.8]
                        ]
                    )
                    * 0.5
                )

            m = likelihood(rho)
            if m.sum():
                naive = likelihood(0)
                acc += m.sum() * (m[1] / m.sum() - naive[1] / naive.sum()) ** 2
        deps.append([rho, acc])
    scale = []
    for k in [7, 15, 31, 63, 127]:
        u, y, par, x = draw(900002, 128, k, 0.65)
        a, local = factors(w, u, y, "copy")
        times = []
        for _ in range(11):
            start = time.perf_counter()
            z, q = infer(a, local, par)
            marg(q, par)
            event(q, par)
            times.append((time.perf_counter() - start) * 1000)
        scale.append([k, np.median(times), q.numel() * 8])
    u, y, par, x = draw(900003, 4, 7, 0.65)
    archive = np.load(OUT / "860100.npz")
    fits = archive["copy_5_copy_fits"]
    learned = fits[fits[:, 0].argmin(), 2:]
    results = []
    for i in range(4):
        start = time.process_time()
        cert = certificate(worlds(learned, u[i], y[i], par), 7, 512)
        results.append(
            dict(
                intervals=cert,
                cpu_s=time.process_time() - start,
                truth=float(event(posterior(w, u, y, par, "copy"), par)[i].exp()),
            )
        )
    return dict(
        max_error=max(err), control1=alternative, dependence=deps, scale=scale, certificates=results
    )


if __name__ == "__main__":
    (OUT / "checks.json").write_text(json.dumps(run(), indent=2))
