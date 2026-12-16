import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch as t
from torch import nn
from tree import clamp, factors, fit, infer, marg

OUT = Path("../../results/noesis_astra")
W = t.tensor([0.18, 0.042, 0.58, 0.29, 0.82, 0.09, 0.85, 0.21, 0.74], dtype=t.double)


def draw(seed, n, k, rate, shift=False, control=None, forced=0):
    g = t.Generator().manual_seed(seed)
    par = [(i - 1) // 2 for i in range(k)]
    u = t.randint(2, (n, k), generator=g)
    u[:, 0] = 0
    if shift:
        # New tree shape, with three children and long branches.
        par = [-1, 0, 0, 0, 1, 4, 3]
        u[:, 1:] = t.tensor([1, 0, 1, 1, 0, 1])
    else:
        for i in range(1, k, 2):
            u[:, i + 1] = u[:, i]
    if control is not None:
        u[:, 1:] = control
    x = t.zeros_like(u)
    rand = t.rand(n, k, generator=g)
    x[:, 0] = rand[:, 0] < W[0]
    x[:forced, 0] = rand[:forced, 0] < 0.5
    for i in range(1, k):
        x[:, i] = rand[:, i] < W[1 + 2 * u[:, i] + x[:, par[i]]]
    y = (t.rand(n, k, 2, generator=g) < W[5:].reshape(2, 2)[x]).long()
    copies = t.rand(n, k, generator=g) < rate
    y[:, :, 1] = t.where(copies, y[:, :, 0], y[:, :, 1])
    y[t.rand(n, k, 2, generator=g) > 0.65] = -1
    return u, y, par, x


def posterior(w, u, y, par, kind):
    return infer(*factors(w, u, y, kind), par)[1]


def event(q, par):
    leaves = [i for i in range(len(par)) if i not in par]
    obs = t.full(q.shape[:2], -1)
    obs[:, leaves] = 1
    return infer(q, clamp(obs), par)[0]


def metrics(p, q, par, x):
    m = marg(p, par)
    r = marg(q, par)
    assert (r.sum(-1) - 1).abs().max() < 1e-6
    parent = m[:, [max(i, 0) for i in par]].clone()
    parent[:, 0] = t.tensor([1.0, 0.0])
    kl = (parent[:, :, :, None] * p.exp() * (p - q)).sum((2, 3)).mean()
    a, b = m[:, :, 1], r[:, :, 1]
    e, f = event(p, par), event(q, par)
    tail = e < np.log(0.01)
    bins = (10 * b).long().clamp_max(9)
    ece = sum(abs((x - b)[bins == i].sum()) for i in range(10)) / x.numel()
    return dict(
        kl=float(kl),
        excess=float(((a - b) ** 2).mean()),
        brier=float(((x - b) ** 2).mean()),
        ece=float(ece),
        event_mae=float((e.exp() - f.exp()).abs().mean()),
        tail_n=int(tail.sum()),
        tail_log10=float((e - f)[tail].abs().mean() / np.log(10)) if tail.any() else None,
    )


class Network(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == "gru":
            self.layer = nn.GRU(9, 24, batch_first=True, bidirectional=True)
            self.head = nn.Linear(48, 2)
        else:
            self.enc = nn.Linear(9, 32)
            self.child = nn.Linear(32, 32, bias=False)
            self.head = nn.Sequential(nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 2))

    def forward(self, u, y, par):
        pi = t.tensor(par)
        z = t.cat(
            (
                nn.functional.one_hot(y + 1, 3).flatten(2),
                u[..., None],
                (pi < 0).expand_as(u)[..., None],
                pi.expand_as(u)[..., None] / len(par),
            ),
            2,
        ).float()
        if self.kind == "gru":
            logits = self.head(self.layer(z)[0])
        else:
            nodes = list(self.enc(z).unbind(1))
            for i in reversed(range(1, len(par))):
                j = par[i]
                nodes[j] = nodes[j] + self.child(nodes[i].tanh())
            h = t.stack(nodes, 1).tanh()
            logits = self.head(t.cat((h, h[:, pi.clamp_min(0)]), 2))
        return t.stack((t.zeros_like(logits), logits), -1).double().log_softmax(-1)


def supervised(seed, kind, u, y, par, labels):
    t.manual_seed(seed)
    net = Network(kind)
    opt = t.optim.AdamW(net.parameters(), lr=0.008)
    mask = clamp(labels)
    for _ in range(55):
        opt.zero_grad()
        loss = -infer(net(u, y, par), mask, par)[0].sum() / labels.ge(0).sum()
        loss.backward()
        opt.step()
    return net.eval()


def run(seed):
    start = time.process_time()
    wall = time.perf_counter()
    rows = []
    arrays = {}
    for rate in [0.0, 0.65]:
        block = "ind" if rate == 0 else "copy"
        u, y, par, x = draw(seed, 512, 7, rate)
        arrays[block + "_train"] = t.cat((u[..., None], y, x[..., None]), 2).numpy()
        panels = {}
        for panel, k, r, shift in [
            ("id", 7, rate, False),
            ("shift", 7, 1 - rate if rate else 0.65, False),
            ("branch", 7, rate, True),
            ("deep", 15, rate, False),
        ]:
            v, z, pp, truth = draw(seed + 10000 + 1000 * (k + int(shift)), 384, k, r, shift)
            p = posterior(t.cat([W, t.tensor([r], dtype=t.double)]), v, z, pp, "copy")
            panels[panel] = (v, z, pp, truth, p)
            arrays[block + "_" + panel + "_oracle"] = p.numpy()
        order = t.randperm(x.numel(), generator=t.Generator().manual_seed(seed + 250))
        arrays[block + "_order"] = order.numpy()
        for pct in [0, 5, 100]:
            labels = t.full_like(x, -1)
            chosen = order[: round(x.numel() * pct / 100)]
            labels.flatten()[chosen] = x.flatten()[chosen]
            for kind in ["ind", "copy", "joint"] + (["gru", "tree"] if pct else []):
                name = f"{block}_{pct}_{kind}"
                tick = time.process_time()
                info = dict(seed=seed, law=block, pct=pct, labels=len(chosen), method=kind)
                if kind in ["gru", "tree"]:
                    net = supervised(seed, kind, u, y, par, labels)
                    info.update(params=sum(v.numel() for v in net.parameters()))
                    for key, val in net.state_dict().items():
                        arrays[name + "_" + key] = val.numpy()
                else:
                    g = t.Generator().manual_seed(seed)
                    inits = t.randn(3, 13, generator=g, dtype=t.double)[
                        :, : dict(ind=9, copy=10, joint=13)[kind]
                    ]
                    w, h = fit(u, y, labels, par, kind, inits, floor=1e-7)
                    arrays[name + "_fits"] = np.array([[a, b, *v.tolist()] for a, b, v in h])
                    info.update(params=len(w) - 2 * (kind == "joint"), nll=min(i[0] for i in h))
                info.update(cpu=time.process_time() - tick)
                with t.no_grad():
                    for panel, (v, z, pp, truth, p) in panels.items():
                        q = (
                            net(v, z, pp)
                            if kind in ["gru", "tree"]
                            else posterior(w, v, z, pp, kind)
                        )
                        arrays[name + "_" + panel] = q.numpy().astype("float32")
                        rows.append(dict(**info, panel=panel, **metrics(p, q, pp, truth)))
    np.savez_compressed(OUT / f"{seed}.npz", **arrays)
    result = dict(
        rows=rows,
        cpu=time.process_time() - start,
        wall=time.perf_counter() - wall,
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    (OUT / f"{seed}.json").write_text(json.dumps(result, allow_nan=False))
    print(seed, result["cpu"], flush=True)


if __name__ == "__main__":
    for s in range(int(sys.argv[1]), int(sys.argv[2])):
        run(s)
