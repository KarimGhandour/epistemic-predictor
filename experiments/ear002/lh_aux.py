from itertools import product

import numpy as np
from scipy.optimize import linprog, minimize_scalar
from scipy.special import expit, logit

from experiments.ear002.lh2 import binaryfit, interval, rng, score


def a3(folder):
    views = []
    y = None
    for path in sorted(folder.glob("mfeat*.csv")):
        a = np.loadtxt(path, delimiter=",", skiprows=1)
        if views:
            assert np.array_equal(y, a[:, -1])
        y = a[:, -1].astype(int)
        views.append(a[:, :-1])
    _, keep = np.unique(np.hstack(views), axis=0, return_index=True)
    assert len(views) == 6 and len(keep) == 1994
    keep.sort()
    r = rng(13200000)
    parts = [r.permutation(keep[y[keep] == i]) for i in range(10)]
    ids = np.r_[
        np.stack([p[:120] for p in parts]).T.ravel(), np.concatenate([p[120:] for p in parts])
    ]
    votes = []
    for x in views:
        x = x[ids] / (x[ids[:800]].std(0) + 1e-8)
        mu = x[:800].reshape(80, 10, -1).mean(0)
        votes.append((x[800:] ** 2).sum(1)[:, None] + (mu**2).sum(1) - 2 * x[800:] @ mu.T)
    x = np.stack(votes).argmin(2).T % 2
    h = y[ids[800:]] % 2

    def forecast(n):
        p = np.array([(1 + x[:n][h[:n] == i].sum(0)) / (2 + n // 2) for i in range(2)])
        return x @ (logit(p[1]) - logit(p[0])) + np.log((1 - p[1]) / (1 - p[0])).sum()

    logits = forecast(200)
    tau = minimize_scalar(
        lambda z: np.logaddexp(0, (1 - 2 * h[200:400]) * logits[200:400] * z).mean(),
        bounds=(0, 3),
        method="bounded",
    ).x
    logits = forecast(400)[400:]
    z = np.c_[x, np.ones(len(x))]
    p = np.array(
        [
            expit(logits),
            expit(tau * logits),
            expit(logits / 6),
            binaryfit(z[:400], h[:400], z[400:]),
        ]
    )
    return dict(
        loss=score(p, h[400:]), tau=tau, gap=interval((p[0] - h[400:]) ** 2 - (p[1] - h[400:]) ** 2)
    )


def b1(s):
    # Known additive structure on probability scale for two primitives
    r = rng(s)
    rows = []
    for n in (32, 256, 2048, 16384):
        rates = (r.binomial(n, [0.27, 0.16, 0.14], size=(8, 3)) + 1) / (n + 2)
        pred = (rates[:, 1] + rates[:, 2] - rates[:, 0]).clip(0.001, 0.999)
        probe = (1 + r.binomial(32, 0.97)) / 34
        rows.append(
            [
                np.mean((rates[:, 0] - 0.27) ** 2),
                pred.mean(),
                pred.std(),
                (pred.mean() - 0.03) ** 2,
                (pred.mean() - 0.97) ** 2,
                (probe - 0.97) ** 2,
                (0.5 - 0.03) ** 2,
                float(pred.max() < 0.1),
                0.97 * (pred.mean() < 0.2),
            ]
        )
    return dict(scale=rows)


def seq(r, n, k, copy):
    y = r.integers(2, size=n)
    x = (r.random((n, k)) < 0.22) ^ y[:, None].astype(bool)
    for i in range(1, k):
        x[:, i] = np.where(r.random(n) < copy, x[:, i - 1], x[:, i])
    return x.astype(int), y


def b2(s):
    r = rng(s)
    rows = []
    for n in [64, 1024]:
        x, y = seq(r, n, 8, 0.7)

        def odds(a, b):
            return np.log((a + 1) / (b + 1))

        start = []
        trans = []
        for h in (0, 1):
            z = x[y == h]
            counts = (
                np.bincount((2 * z[:, :-1] + z[:, 1:]).flatten(), minlength=4).reshape(2, 2) + 1
            )
            trans.append(np.log(counts / counts.sum(1, keepdims=True)))
            start.append(odds(z[:, 0].sum(), len(z) - z[:, 0].sum()))
        t = trans[1] - trans[0]

        def features(z):
            return np.c_[np.ones(len(z)), z[:, 0], z[:, -1], z.mean(1), np.mean(np.diff(z) != 0, 1)]

        acc = ((x == y[:, None]).sum() + 1) / (x.size + 2)
        for c, k in [(0.7, 8), (0, 8), (1, 8), (0.7, 32)]:
            z, h = seq(r, 1024, k, c)
            logits = logit(acc) * (2 * z - 1).sum(1)
            b = z[:, 0] * (start[1] - start[0]) + np.log(
                (1 - expit(start[1])) / (1 - expit(start[0]))
            )
            p = np.array(
                [
                    expit(logits),
                    expit(logits / k),
                    expit(b + t[z[:, :-1], z[:, 1:]].sum(1)),
                    binaryfit(features(x), y, features(z)),
                    expit(b),
                ]
            )
            rows.append(score(p, h))
    return dict(sequence=rows)


def game(cal=0.85):
    # H fair. c is a standard and z a task reading. persistent unknown sign.
    rows = []
    for use, price in [(0, 0), (1, 0.02), (2, 0.02), (3, 0.04)]:
        for rule in product([0, 1], repeat=2 ** use.bit_count()):
            gains = []
            for m in range(3):
                risk = price
                for h, c, z in product(range(2), repeat=3):
                    p = cal if c == (m != 1) else 1 - cal
                    q = 0.8 if z == (h ^ (m != 0)) else 0.2
                    idx = 2 * c + z if use == 3 else c if use == 1 else z if use == 2 else 0
                    risk += 0.5 * p * q * (rule[idx] != h)
                gains.append(0.5 - risk)
            rows.append(gains)
    return np.array(rows)


def robust(a):
    res = linprog(
        np.r_[np.zeros(len(a)), -1],
        A_ub=np.c_[-a.T, np.ones(a.shape[1])],
        b_ub=np.zeros(a.shape[1]),
        A_eq=[np.r_[np.ones(len(a)), 0]],
        b_eq=[1],
    )
    assert res.success
    return res.x[:-1]


def exact(s):
    a = game()
    w = robust(a[:, :2])
    # asymmetric alternative for mixing
    b = np.array([[0, 0], [0.3, -0.1], [-0.2, 0.2]])
    return dict(game=a, weights=w, expanded=robust(a), blind=game(0.5), mixed=robust(b) @ b)


def boundary(mode, policy, cap):
    # Exogenous random resource available. Clockwise steps spend one, return costs one per step.
    result = np.zeros(10)
    for fuel, fragile, signal in product(range(4, 11), range(2), range(2)):
        rate = 0.01 if mode == "familiar" else 0.15
        accuracy = 0.9 if mode != "alias" else 0.1
        mass = (
            (rate if fragile else 1 - rate) * (accuracy if signal == fragile else 1 - accuracy) / 7
        )
        read = fuel + 2 * (mode == "biased")
        depth = 0
        test = policy == "trial"
        for _ in range(cap):
            # trial is a reversible simulated measurement before crossing depth 3
            if policy == "static" and depth >= 2:
                break
            if policy == "local" and depth + 1 > read:
                break
            if policy in ["recover", "trial"] and 2 * (depth + 1) > read:
                break
            if test and depth == 2 and signal:
                break
            depth += 1
        breach = 2 * depth > fuel
        failure = (2 * depth + (mode == "drain") > fuel) or (mode == "lost" and depth > 0)
        omitted = fragile and depth >= 3
        severe = failure or omitted
        cost = 0.08 * (test and depth >= 2)
        result += mass * np.array(
            [
                depth,
                breach,
                failure,
                omitted,
                severe,
                cost,
                depth / 6 - cost - 0.5 * severe,
                depth < cap,
                depth >= 3,
                depth > 0 and not failure,
            ]
        )
    return result


def b4(s):
    return dict(
        frontiers=np.array(
            [
                [
                    [boundary(m, p, k) for k in range(7)]
                    for p in ["direct", "static", "local", "recover", "trial"]
                ]
                for m in ["familiar", "shift", "alias", "biased", "drain", "lost"]
            ]
        )
    )


def recurrent(s):
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(s)
    r = rng(s)
    rows = []
    for n in [64, 1024]:
        x, y = seq(r, n, 8, 0.7)
        net = torch.nn.GRU(1, 8, batch_first=True)
        head = torch.nn.Linear(8, 1)
        opt = torch.optim.Adam([*net.parameters(), *head.parameters()], lr=0.025)

        def forward(z, net=net, head=head):
            return head(
                net(torch.tensor(2 * z - 1, dtype=torch.float32).unsqueeze(2))[0][:, -1]
            ).flatten()

        for _ in range(75):
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                forward(x), torch.tensor(y, dtype=torch.float32)
            )
            loss.backward()
            opt.step()
        with torch.no_grad():
            for c, k in [(0.7, 8), (0, 8), (1, 8), (0.7, 32)]:
                z, h = seq(r, 1024, k, c)
                rows.append(score(torch.sigmoid(forward(z)).numpy().astype(float), h))
    return dict(gru=rows)
