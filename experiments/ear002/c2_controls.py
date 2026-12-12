"""Controlled calibration study and independent profile-count reconstruction."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import betaln, expit, logit

from experiments.ear002.c2 import cross, out, rng, save


def gaussian(i, rho, n):
    r = rng(9310000 + i)
    y = r.integers(2, size=2512)
    e = r.normal(size=(2512, 7)) * np.sqrt(1 - rho) + r.normal(size=(2512, 1)) * np.sqrt(rho)
    x = e + 0.45 * (2 * y[:, None] - 1)
    odds = 0.9 * x.sum(1)

    def fit(z, pen, bounds):
        def obj(b):
            t = z[:n] @ b
            return (np.logaddexp(0, t) - y[:n] * t).sum() + pen * b @ b / 2, z[:n].T @ (
                expit(t) - y[:n]
            ) + pen * b

        res = minimize(obj, np.zeros(z.shape[1]), jac=True, bounds=bounds, method="L-BFGS-B")
        assert res.success
        return z @ res.x

    temp = fit(odds[:, None], 0, [(0, 100)])
    beta = fit(
        np.stack([-np.logaddexp(0, -odds), np.logaddexp(0, odds), np.ones_like(odds)], 1),
        0.01,
        [(0, None)] * 2 + [(None, None)],
    )
    lr = fit(np.c_[x, np.ones(len(x))], 1, None)
    cov = e[:n].T @ e[:n] / n
    full = x @ np.linalg.solve(cov, np.ones(7) * 0.9)
    corr = np.corrcoef(e[:n].T)[np.triu_indices(7, 1)].mean().clip(0, 0.95)
    fixed = expit(np.stack([odds, odds / 7], 1))
    mix = fixed @ np.array([np.linspace(0, 1, 101), np.linspace(1, 0, 101)])
    stack = mix[
        :, np.argmin(-np.log(np.where(y[:n, None], mix[:n], 1 - mix[:n]).clip(1e-15)).mean(0))
    ]
    p = np.column_stack(
        [
            expit(
                np.stack(
                    [
                        odds,
                        odds / 7,
                        odds / (1 + 6 * rho),
                        odds / (1 + 6 * corr),
                        full,
                        temp,
                        beta,
                        lr,
                    ],
                    1,
                )
            ),
            stack,
        ]
    )
    return ((p[512:] - y[512:, None]) ** 2).mean(0)


def simulate():
    result = {}
    for rho in [0, 0.65]:
        for n in [32, 512]:
            a = np.array([gaussian(i, rho, n) for i in range(64)])
            name = f"r{rho}n{n}"
            np.savetxt(
                out / (name + ".csv"),
                a,
                delimiter=",",
                header="product,average,oracle,residual,full,temp,beta,logistic,stack",
            )
            result[name] = [a.mean(0).tolist(), cross((a[:, 3] - a[:, 4])[:, None], 9312000)]
    return result


def p3(folder, root):
    ids = pd.read_csv(folder / "item_ids.csv")
    d = pd.read_csv(folder / "ratings.csv")
    g = d[(d.arm == "verbatim") & (d.status == "ok")].groupby(["item_id", "model"]).verdict
    k, n = [v.unstack().reindex(ids.item_id).fillna(0).values for v in [g.sum(), g.count()]]
    hard = ids.split.values == "VBH"
    y = ids.gold.values
    losses = []
    for i in range(32):
        a = rng(9102000 + i).permutation(np.flatnonzero(~hard))[:36]
        z = y[a]
        mu = np.array([(1 + k[a[z == c]].sum(0)) / (2 + n[a[z == c]].sum(0)) for c in [0, 1]])
        conc = (1 / np.linspace(0.05, 0.96, 37) - 1)[:, None, None]

        def ll(idx, m, s):
            return betaln(k[idx] + m * s, n[idx] - k[idx] + (1 - m) * s) - betaln(
                m * s, (1 - m) * s
            )

        profile = ll(a, mu[z], conc).sum(1)
        s = conc.ravel()[profile.argmax(0)]
        b = (
            k[hard] * logit(mu[1])
            + (n[hard]) * np.log((1 - mu[1]) / (1 - mu[0]))
            - k[hard] * logit(mu[0])
        )
        f = ll(hard, mu[1], s) - ll(hard, mu[0], s)
        odds = logit((1 + z.sum()) / 38) + np.array([b.sum(1), f.sum(1), b.mean(1), f.mean(1)])
        losses.append(
            [
                np.logaddexp(0, (1 - 2 * y[hard]) * odds.clip(-v, v))
                for v in [logit(0.999999), np.inf]
            ]
        )
    a = np.array(losses)
    ref = np.load(root / "results/EA-007F/f1_ljer_p3_matrix.npz")["p3_nll_diff_matrix"]
    err = np.max(abs(a[:, 0, 0] - a[:, 0, 1] - ref))
    np.savez_compressed(out / "count_losses.npz", nll=a)
    return dict(max_error=err, means=a.mean((0, 3)).tolist())


if __name__ == "__main__":
    save("p3", lambda: p3(*map(Path, sys.argv[1:])))
    save("simulation", simulate)
