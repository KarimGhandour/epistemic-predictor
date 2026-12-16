"""Exploratory controlled transition experiment with known measurement templates."""

import csv
import itertools
import time
from pathlib import Path

import numpy as np
from scipy.special import softmax
from scipy.stats import binom

out = Path("results/lh002")


def template(k, gap, rho):
    p = np.linspace(0.5 - gap, 0.5 + gap, k)
    return (1 - rho) * binom.pmf(np.arange(5), 4, p[:, None]) + rho * np.stack(
        [1 - p, p * 0, p * 0, p * 0, p], 1
    )


def design(e, f):
    k = len(e)
    return np.c_[e * (1 - f), np.eye(k) * f]


def run():
    rng = np.random.default_rng(880122)
    grid = np.linspace(0.001, 0.999, 251)
    rows = []
    cost = dict.fromkeys(["profile", "bootstrap", "ensemble", "fisher"], 0.0)

    def stamp(key, start):
        cost[key] += time.process_time() - start

    for cell, (n, g, persist, occ, f, cov, rho, k, bad) in enumerate(
        itertools.product(
            [80, 800],
            [0.025, 0.3],
            [0.1, 0.75],
            [0.06, 0.45],
            [0, 0.02, 0.2],
            [0, 0.1, 0.5],
            [0, 0.75],
            [2, 4],
            range(2),
        )
    ):
        # X=last state persists from an assigned high parent, otherwise reset
        e = template(k, g, rho)
        fit = template(k, g, 0) if bad else e
        for a in (0, 1):
            theta = persist * a + (1 - persist) * occ
            num = round(n * (cov if a else 1 - cov))

            def mix(x, theta=theta):
                return theta * x[-1] + (1 - theta) * x[:-1].mean(0)

            counts = rng.multinomial(num, mix(design(e, f)), 32)
            m = design(fit, f)
            base = m[:-1].mean(0)
            delta = m[-1] - base
            prob = base + grid[:, None] * delta
            score = np.log(prob.clip(1e-32))
            ll = counts @ score.T

            def forecast(v, fit=fit):
                return v * fit[-1, -1] / (fit[:-1, -1].mean() * (1 - v) + v * fit[-1, -1])

            curve = forecast(grid)
            weights = softmax(ll, 1)
            est = weights @ grid
            q = weights @ curve
            t = time.process_time()
            fisher = num * (delta**2 / (base + est[:, None] * delta).clip(1e-32)).sum(1)
            se = (
                forecast(est)
                * (1 - forecast(est))
                / (est * (1 - est))
                / np.sqrt(fisher.clip(1e-15))
            )
            se = np.minimum(se, 1)
            stamp("fisher", t)
            t = time.process_time()
            ok = ll >= ll.max(1, keepdims=True) - 1.92073
            width = (
                np.ptp(np.stack([curve[ok.argmax(1)], curve[-1 - ok[:, ::-1].argmax(1)]]), axis=0)
                / 3.92
            )
            stamp("profile", t)
            t = time.process_time()
            boot = (
                rng.multinomial(num, counts[:, None, :] / num, size=(32, 16))
                if num
                else np.zeros((32, 16, len(base)))
            )
            bs = (softmax(boot @ score.T, 2) @ curve).std(1)
            stamp("bootstrap", t)
            t = time.process_time()
            ens = np.std(
                [
                    softmax(ll + v * np.log(grid) + (2 - v) * np.log1p(-grid), 1) @ curve
                    for v in [0, 1, 2]
                ],
                0,
            )
            stamp("ensemble", t)
            truth = theta * e[-1, -1] / mix(e)[-1]
            shift = template(k, g, 0.95)
            changed = theta * shift[-1, -1] / mix(shift)[-1]
            for i in range(len(q)):
                rows.append(
                    dict(
                        cell=cell,
                        rep=i,
                        n=n,
                        gap=g,
                        persist=persist,
                        occ=occ,
                        anchors=f,
                        coverage=cov,
                        rho=rho,
                        k=k,
                        bad=bad,
                        action=a,
                        num=num,
                        true=truth,
                        estimate=q[i],
                        error=abs(q[i] - truth),
                        transition_error=abs(est[i] - theta),
                        shift=abs(q[i] - changed),
                        instability=q.std(),
                        fisher=se[i],
                        profile=width[i],
                        bootstrap=bs[i],
                        ensemble=ens[i],
                        entropy=-q[i] * np.log(q[i]) - (1 - q[i]) * np.log1p(-q[i]),
                        disagreement=np.sqrt(weights[i] @ (curve - q[i]) ** 2),
                        count=1 / np.sqrt(num + 1),
                    )
                )
    import gzip
    import json

    with gzip.open(out / "phase.csv.gz", "wt") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "diagnostic.json").write_text(json.dumps(cost))


if __name__ == "__main__":
    run()
