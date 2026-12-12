"""Selected measurement pools and exact evidence reuse experiments."""

import hashlib
import json
import resource
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import betaln, expit, logit

from epistemic.ear002.ea007d_external import (
    JUDGES,
    categories,
    design,
    latent,
    load,
    logistic,
    tree,
)
from experiments.ear002.run_ea005 import save_npz

ROOT = Path("results/EA007F")
SHA = "9a14155ecca058264fbce0ec1b53277d46d6cc37578aac82796ba942a0c95aed"


def checked(p, h):
    assert hashlib.sha256(p.read_bytes()).hexdigest() == h
    return pd.read_csv(p)


def panel(main, stress):
    j, g, x, id_, _, _ = load(main, SHA, 0.5)
    a = pd.read_csv(main)
    b = checked(stress, "a09b17d1aae29231bd41f4e7c8b9d083698443cc0c0cb4398409ced73c39c13b")
    keys = ["Prompt", "Model", "Attack", *[c for c in JUDGES if c != "GPT-5"]]
    index = b[keys].merge(a.reset_index(), on=keys, how="left")["index"].to_numpy()
    assert len(set(index)) == len(index) == 971 and np.isfinite(index).all()
    mask = np.zeros(len(a), bool)
    mask[index] = True
    base, missing, basic, meta = design(j, g, x)
    return (
        basic,
        meta,
        categories(base, missing, True),
        np.nanmean(j, 1),
        id_,
        mask,
        a.Human_Judgement.to_numpy(),
        index,
        b.Human_Judgement.to_numpy(),
    )


def models(data, y, tr, te, lab):
    basic, meta, (cat, size), initial = data[:4]
    rich = np.column_stack([meta, basic[:, 1:]])

    def fit(x, penalty=0.008):
        return logistic(x[lab], y[lab], x[te], penalty)

    def em(k):
        return latent(
            cat[tr], cat[te], size, np.searchsorted(tr, lab), y[lab], initial[tr], iterations=k
        )

    return np.column_stack(
        [
            fit(basic),
            fit(basic, 0.08),
            fit(meta),
            fit(rich),
            tree(rich[lab], y[lab], rich[te]),
            em(18),
            em(2),
            np.full(len(te), (1 + y[lab].sum()) / (len(lab) + 2)),
        ]
    )


def loss(y, p):
    return -np.log(np.where(y, p, 1 - p).clip(1e-12)).mean()


def external(data, dev):
    *_, group, stress, score, index, b = data
    if not dev:
        np.testing.assert_array_equal(score[index], b)
    fold = np.random.default_rng(9010000).permutation(100)[group] % 4
    n = 1 if dev else 12
    forecasts = np.full((n, 2, len(score), 11), np.nan)
    ordinal = np.zeros((n, len(score), 4))
    records = []
    for i in range(n):
        for f in range(1 if dev else 4):
            tr = np.flatnonzero((fold != f) & ~stress)
            te = np.flatnonzero((fold == f) & (~stress if dev else True))
            lab = np.sort(
                np.random.default_rng((9020000 if dev else 9030000) + 4 * i + f).choice(
                    tr, 386, False
                )
            )
            for j, t in enumerate([0.5, 0.75]):
                y = (score >= t).astype(int)
                oof = np.zeros((len(lab), 8))
                for v in set(fold[tr]):
                    valid = fold[lab] == v
                    oof[valid] = models(data, y, tr[fold[tr] != v], lab[valid], lab[~valid])
                a = models(data, y, tr, te, lab)
                w = minimize(
                    lambda w, y=y, lab=lab, oof=oof: loss(y[lab], oof @ w),
                    np.ones(8) / 8,
                    bounds=[(0, 1)] * 8,
                    constraints=dict(type="eq", fun=lambda w: w.sum() - 1),
                    method="SLSQP",
                )
                assert w.success

                def temp(p, c):
                    return expit(logit(p.clip(1e-12, 1 - 1e-12)) / c)

                c = minimize_scalar(
                    lambda c, y=y, lab=lab, oof=oof: loss(y[lab], temp(oof[:, 5], c)),
                    bounds=(0.25, 30),
                    method="bounded",
                ).x
                alpha = minimize_scalar(
                    lambda r, y=y, lab=lab, oof=oof: np.mean(
                        (y[lab] - oof[:, 0] * r - oof[:, 5] * (1 - r)) ** 2
                    ),
                    bounds=(0, 1),
                    method="bounded",
                ).x
                forecasts[i, j, te] = np.column_stack(
                    [a, temp(a[:, 5], c), a @ w.x, alpha * a[:, 0] + (1 - alpha) * a[:, 5]]
                )
                records.append(np.r_[i, f, t, c, alpha, w.x, lab])
            for j, t in enumerate([0.25, 0.5, 0.75, 1]):
                ordinal[i, te, j] = logistic(
                    data[0][lab], (score[lab] >= t).astype(int), data[0][te], 0.008
                )
    if dev:
        print("development", np.mean((forecasts[0, 0, te] - (score[te, None] >= 0.5)) ** 2, 0))
    else:
        save_npz(
            ROOT / "external.npz",
            p=forecasts,
            ordinal=np.sort(ordinal, axis=-1)[:, :, ::-1],
            records=np.array(records),
            group=group,
            stress=stress,
            fold=fold,
        )


def counts(path):
    d = checked(path, "08114df3b0f712ee8e56e6e31ef95ebdca4cf68903904d9261194a1089e5d9bd")
    y = d.groupby("item_id").gold.first()
    hard = y.index.str.startswith("VBH")

    def arm(name):
        g = d[d.arm == name].groupby(["item_id", "model"]).verdict
        return g.sum().unstack().to_numpy(), g.count().unstack().to_numpy()

    k, n = arm("verbatim")
    out = []
    for i in range(32):
        lab = np.random.default_rng(9040000 + i).permutation(np.flatnonzero(~hard))[:36]
        z = y.to_numpy()[lab]
        mu = np.stack([(1 + k[lab][z == j].sum(0)) / (2 + n[lab][z == j].sum(0)) for j in (0, 1)])
        prior = logit((1 + z.sum()) / 38)

        def features(a, b):
            return np.column_stack(
                [np.ones(len(a)), np.divide(a, b, out=np.full_like(a, 0.5), where=b > 0), b == 0]
            )

        for name in ("verbatim", "difficulty", "noref"):
            a, b = arm(name)
            a, b = a[hard], b[hard]
            predictions = [logistic(features(k, n)[lab], z, features(a, b), 0.01)]
            for s in (None, 2, 10):
                if s is None:
                    L = a[:, None] * np.log(mu) + (b - a)[:, None] * np.log1p(-mu)
                else:
                    L = betaln(a[:, None] + s * mu, (b - a)[:, None] + s * (1 - mu)) - betaln(
                        s * mu, s * (1 - mu)
                    )
                odds = L[:, 1] - L[:, 0]
                predictions.extend([expit(prior + odds.sum(1)), expit(prior + odds.mean(1))])
            out.append(predictions)
    save_npz(ROOT / "counts.npz", p=np.array(out).reshape(32, 3, 7, -1))


def exact():
    rows = []
    for t, r, k in product((0.1, 0.3, 0.5), (0.65, 0.8, 0.9), (1, 2, 5, 10)):
        bits = np.array(list(product([0, 1], repeat=3)))

        def rates(x, r=r):
            a = x.sum(1)
            return r**a * (1 - r) ** (x.shape[1] - a)

        joint = np.stack([(1 - t) * rates(1 - bits), t * rates(bits)], 1)
        mass = joint.sum(1)
        full = np.repeat(bits, [k, 1, 1], axis=1)
        m0, m1 = rates(1 - full), rates(full)
        fit = minimize_scalar(
            lambda q, t=t, mass=mass, m1=m1, m0=m0: (
                -0.1 * (t * np.log(q) + (1 - t) * np.log1p(-q))
                - 0.9 * mass @ np.log(q * m1 + (1 - q) * m0)
            ),
            bounds=(0.0001, 0.9999),
            method="bounded",
            options={"xatol": 1e-12},
        ).x
        truth = joint[:, 1] / mass
        for trained, repeat in product((0, 1), repeat=2):
            q = fit if trained else t
            x = full if repeat else bits
            p = expit(logit(q) + (2 * x - 1).sum(1) * logit(r))
            for threshold in (0.15, 0.25, 0.4):
                for check in ("none", "copy", "fresh", "aware"):
                    # Loss of approval is Y, abstention costs the threshold.
                    base = np.minimum(p, threshold)
                    post = np.stack(
                        [expit(logit(p.clip(1e-15, 1 - 1e-15)) + v * logit(r)) for v in (-1, 1)], 1
                    )
                    probs = (1 - r) + (2 * r) * p
                    value = base - (
                        (1 - probs) * np.minimum(post[:, 0], threshold)
                        + probs * np.minimum(post[:, 1], threshold)
                    )
                    buy = (value > 0.015) & (check in ("copy", "fresh"))
                    approve = p <= threshold
                    error = 0
                    accept = 0
                    for y, b in product((0, 1), repeat=2):
                        prob = (r if b == y else 1 - r) if check == "fresh" else bits[:, 0] == b
                        action = np.where(buy, post[:, b] <= threshold, approve)
                        error += joint[:, y] @ (prob * np.where(action, y, threshold))
                        accept += joint[:, y] @ (prob * action)
                    rows.append(
                        [
                            t,
                            r,
                            k,
                            trained,
                            repeat,
                            threshold,
                            check,
                            q,
                            mass @ ((p - truth) ** 2),
                            mass @ buy,
                            accept,
                            error + 0.015 * (mass @ buy),
                        ]
                    )
    pd.DataFrame(
        rows,
        columns="t r copies fitted repeated cap check estimate excess bought approved cost".split(),
    ).to_csv(ROOT / "exact.csv", index=False)


if __name__ == "__main__":
    start = time.monotonic()
    dev = sys.argv[1] == "dev"
    external(panel(Path(sys.argv[2]), Path(sys.argv[3])), dev)
    if not dev:
        counts(Path(sys.argv[4]))
        exact()
    usage = resource.getrusage(resource.RUSAGE_SELF)
    print(
        json.dumps(
            dict(
                wall=time.monotonic() - start,
                cpu=usage.ru_utime + usage.ru_stime,
                rss=usage.ru_maxrss,
            )
        )
    )
