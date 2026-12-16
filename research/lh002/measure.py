"""Enumerated joint measurement factors. Each leading batch index is a separate fit."""

import itertools
import json
import time
from pathlib import Path

import torch as t

t.set_default_dtype(t.float64)
t.set_num_threads(1)
out = Path("results/lh002")
B = 24


def product(x, p):
    return t.where(x.bool(), p[..., None, :], 1 - p[..., None, :]).prod(-1)


def integrate(q, m):
    # replace each trailing binary axis by 0,1,missing then rotate
    for _i in range(m):
        z = q.reshape(*q.shape[:2], 2, -1)
        q = t.cat([z, z.sum(2, keepdim=True)], 2).transpose(2, 3).flatten(2)
    return q


def law(x, p, name, rho, noise=0.0):
    ind = product(x, p)
    if name in ("star", "cluster"):
        # local conditional draws given first bit
        j = t.arange(x.size(1))
        r = (rho[..., None] if t.is_tensor(rho) else rho) * (
            (j % 2 == 1) if name == "cluster" else j.gt(0)
        )
        a = p[..., None, :] * (1 - r) + r * x[:, 0:1]
        return t.where(x.bool(), a, 1 - a).prod(-1)
    if name in ("exact", "fixed", "noisy"):
        a = p[..., :1]
        flip = x.sum(1)
        copy = (1 - a) * noise**flip * (1 - noise) ** (x.size(1) - flip) + a * noise ** (
            x.size(1) - flip
        ) * (1 - noise) ** flip
        return (1 - rho) * ind + rho * copy
    return ind


def run(m, regime, inform, seed, sensitivity=False):
    tick = time.process_time()
    x = t.tensor(list(itertools.product(range(2), repeat=m)))
    missing = t.tensor(list(itertools.product(range(3), repeat=m))).eq(2).sum(1)
    p = t.tensor([[0.19], [0.81]]).expand(2, m)
    if regime in ("cluster", "star"):
        p = p + t.linspace(-0.14, 0.14, m)
    clean = law(x, p, regime, 0.65, 0.12 if regime == "noisy" else 0.0)
    mask = t.tensor([0.12, 0.52] if inform else [0.25, 0.25])[:, None]

    def masked(q, r):
        return integrate(q, m) * r**missing * (1 - r) ** (m - missing)

    true = masked(clean[None], mask)[0] * t.tensor([[0.68], [0.32]])
    assert t.allclose(true.sum(), t.tensor(1.0))
    labels = t.multinomial(
        true.flatten(), B * 640, True, generator=t.Generator().manual_seed(seed)
    ).view(B, -1)
    idx = labels % len(missing)
    state = labels // len(missing)
    count = t.zeros(B, 3, len(missing))
    row = t.arange(B)[:, None]
    cat = state.clone()
    cat[:, 64:] = 2
    count.index_put_(
        (row.expand_as(idx), cat, idx), t.ones_like(idx, dtype=t.float64), accumulate=True
    )
    observed = t.tensor(list(itertools.product(range(3), repeat=m)))[idx[:, :64]]
    anchors = state[:, None, :64, None] == t.arange(2)[None, :, None, None]

    def counts(k):
        return ((observed[:, None] == k) & anchors).sum(2)

    init = (counts(1) + 1) / (counts(0) + counts(1) + 2)
    models = {}
    for name in (
        ["joint"]
        if sensitivity
        else ["raw", "ind", "star", "joint", "exact", "fixed", "noisy", "pooled", "aware"]
    ):
        start = time.process_time()
        joint = name in ("joint", "aware")
        pooled = name in ("pooled", "exact", "fixed", "noisy")
        a = product(x, init).log() if joint else t.logit(init.mean(2, True) if pooled else init)
        params = [a, t.logit((state[:, :64].sum(1) + 1) / 66)]
        if name in ("star", "exact", "noisy"):
            params.append(t.zeros(B, 1, 1))
        if name == "noisy":
            params.append(t.full((B, 1, 1), -1.5))
        if name == "aware":
            params.append(t.full((B, 2, 1), -1.0))
        for v in params:
            v.requires_grad_()
        opt = t.optim.Adam(params, lr=0.09)
        history = []
        for i in range(101):
            opt.zero_grad()
            prior = params[1].sigmoid()
            rr = params[2].sigmoid() if name in ("star", "exact", "noisy") else 0.25
            error = params[3].sigmoid() * 0.5 if name == "noisy" else 0.0
            q = a.softmax(-1) if joint else law(x, a.sigmoid().expand(-1, -1, m), name, rr, error)
            prob = (
                masked(q, params[-1].sigmoid() if name == "aware" else 0.25)
                * t.stack([1 - prior, prior], 1)[:, :, None]
            )
            ll = (t.cat([prob, prob.sum(1, True)], 1).log() * count).sum((1, 2))
            penalty = (
                q.log().sum((1, 2)) if joint else (a.sigmoid() * (-a).sigmoid()).log().sum((1, 2))
            )
            if sensitivity:
                penalty = penalty * 4 / 2**m
            loss = -ll - (0 if name == "raw" else penalty + (prior * (1 - prior)).log())
            loss.sum().backward()
            history.append(loss.detach().tolist())
            if i < 100:
                opt.step()
        assert t.isfinite(loss).all() and t.allclose(prob.sum((1, 2)), t.ones(B))
        pred = prob.detach() / prob.detach().sum(1, True)
        kl = (true * ((true / true.sum(0)).log() - pred.log())).sum((1, 2))
        models[name] = dict(
            cpu=time.process_time() - start,
            kl=kl.tolist(),
            history=history,
            params=[z.detach().tolist() for z in params],
            gradient=sum(
                z.grad.abs().flatten(1).amax(1) if z.ndim > 1 else z.grad.abs() for z in params
            ).tolist(),
        )
    print(m, regime, inform, time.process_time() - tick, flush=True)
    import gzip

    with gzip.open(
        out / (("prior" if sensitivity else "") + f"m{m}-{regime}-{inform}.json.gz"), "wt"
    ) as f:
        json.dump(dict(seed=seed, models=models), f, allow_nan=False)


if __name__ == "__main__":
    for i, args in enumerate(
        itertools.product([4, 2, 8], ["ind", "exact", "noisy", "star", "cluster"], range(2))
    ):
        run(*args, 981300 + i)
