"""Nested measurement experiments. Cost of scores, normalized labels and structured factors."""

import argparse
import itertools
import json
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .features import digest
from .objectives import loss
from .panels import identity
from .rebuild import interval
from .storage import Streams, atomic, put, seeded, tensor_hash
from .symbolic import Symbolic, numeric
from .worlds import collapse, create_splits, fingerprint, normalize, score

ARMS = ("distill", "risk", "entropy", "hellinger", "forward")
SEEDS = range(711001, 711013)
LEVELS = (0, 2, 4, 8)


def design(k):
    return {
        key: [replace(o, panels=o.panels[:k]) for o in v]
        for key, v in create_splits(blocks=8).items()
        if key in ("train", "dev", "rare")
    }


def targets(cases):
    k = len(cases[0].panels)
    z, y, f = zip(*(collapse(c) for c in cases), strict=True)
    cond = torch.tensor(np.array(f), dtype=torch.double).view(len(cases), k, 16, 4)
    return torch.tensor(np.array(y), dtype=torch.double), cond


def fitted(net, cases):
    x = [numeric(o) for o in cases]
    # Joint for 16 global hypotheses and the four conditional terms per local channel.
    u, z = net.encode(x)
    n = len(x)
    m = net.mech(z).double().log_softmax(-1).view(n, 4, 1, 1)
    s = net.sev(z).view(n, 4, 2).double().log_softmax(-1).view(n, 4, 2, 1)
    d = net.dep(z).view(n, 4, 2, 2).double().log_softmax(-1)
    cond = (
        net.conditional(u).double().log_softmax(-1)
        if net.k
        else torch.empty(n, 0, 16, 4, dtype=torch.double)
    )
    return (m + s + d).view(n, 16), cond


def expand(root, local):
    if local.size(1) > 4:
        raise ValueError("full joint offline only through tier 2")
    p = root
    for i in range(local.size(1)):
        p = p.reshape(len(p), 16, -1, 1) * local[:, i, :, None, :]
    return p.flatten(1)


def expectation(y, t, m, lq):
    # E_p log q, using conditional independence given the global cause.
    return (y * (m + (t * lq).sum((1, 3)))).sum(1)


def analytic(net, cases, y, t):
    m, lq = fitted(net, cases)
    return (expectation(y, t, y.log(), t.log()) - expectation(y, t, m, lq)).mean()


def metrics(y, t, m, lq):
    p = m.exp()
    nll = -expectation(y, t, m, lq)
    data = dict(
        fkl=nll + expectation(y, t, y.log(), t.log()),
        nll=nll,
        root_tv=0.5 * (y - p).abs().sum(1),
        risk_mae=(y[:, 10:].sum(1) - p[:, 10:].sum(1)).abs(),
        rare_mae=(y[:, 12:].sum(1) - p[:, 12:].sum(1)).abs(),
        rare_target=y[:, 12:].sum(1),
        rare_q=p[:, 12:].sum(1),
    )
    if t.size(1) <= 4:
        data["joint_tv"] = 0.5 * (expand(y, t) - expand(p, lq.exp())).abs().sum(1)
    return {k: float(v.mean()) for k, v in data.items()}


def gradient_audit(k):
    seeded(734433)
    net = Symbolic(k)
    cases = design(k)["train"][:2]
    y, t = targets(cases)
    t0 = time.monotonic()
    compressed = analytic(net, cases, y, t)
    active = [p for name, p in net.named_parameters() if not name.startswith("risk_head.")]
    grad = torch.autograd.grad(compressed, active)
    compressed_s = time.monotonic() - t0
    candidates = torch.arange(cases[0].size).expand(len(cases), -1)
    t0 = time.monotonic()
    joint = torch.as_tensor(np.stack([sum(score(c, np.arange(c.size))) for c in cases]))
    labels_s = time.monotonic() - t0
    t0 = time.monotonic()
    q = net.score([numeric(c) for c in cases], candidates)[0]
    full = loss("distill", q, joint=joint).mean()
    grad2 = torch.autograd.grad(full, active)
    dense_s = time.monotonic() - t0
    torch.testing.assert_close(joint.softmax(1), expand(y, t), atol=1e-12, rtol=1e-12)
    diff = max(float((a - b).abs().max()) for a, b in zip(grad, grad2, strict=True))
    assert diff < 2e-5
    return dict(
        k=k,
        max_gradient_error=diff,
        loss_gap=float((full - compressed).detach().abs()),
        n_cases=2,
        labels_s=labels_s,
        dense_s=dense_s,
        compressed_s=compressed_s,
    )


def profile():
    out = {}
    for k in LEVELS:
        cases = design(k)["dev"]
        times = []
        for case in cases:
            t0 = time.monotonic()
            _, p, tables = collapse(case)
            s = time.monotonic() - t0
            if k <= 4 or case is cases[0]:
                t0 = time.monotonic()
                full = normalize(sum(score(case, np.arange(case.size))))
                duration = time.monotonic() - t0
                e = abs(full.reshape(16, -1).sum(1) - p).max()
                assert e < 1e-12
            else:
                e = duration = None
            times.append([s, duration, e])
        out[k] = dict(
            size=cases[0].size,
            per_case_collapsed_dense_error=times,
            max_abs_error=max(v[2] for v in times if v[2] is not None),
            collapse_ms=1000 * float(np.median([v[0] for v in times])),
            enumeration_ms=1000 * float(np.median([v[1] for v in times if v[1] is not None])),
            dense_timed_cases=sum(v[1] is not None for v in times),
            factor_terms=16 + 64 * k,
        )
        if k <= 4:
            out[k]["grad"] = gradient_audit(k)
    return out


@torch.no_grad()
def report(net, arm, cases):
    y, t = targets(cases)
    if arm == "risk":
        r = net.risk([numeric(c) for c in cases]).double().sigmoid()
        return dict(risk_mae=float((r - y[:, 10:].sum(1)).abs().mean())), dict(r=r.numpy())
    m, lq = fitted(net, cases)
    return metrics(y, t, m, lq), dict(m=m.numpy(), lq=lq.numpy())


def train(k, arm, seed, out):
    torch.set_num_threads(1)
    start = time.process_time()
    wall = time.monotonic()
    seeded(seed)
    net = Symbolic(k)
    init = tensor_hash(net.named_parameters())
    data = design(k)
    rows = data["train"]
    opt = torch.optim.AdamW(net.parameters(), lr=0.01, weight_decay=0.0001, foreach=False)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 100, 0.001)
    s = Streams(seed, "cpu")
    t0 = time.monotonic()
    exact = arm in ("distill", "risk")
    if exact:
        y, t = targets(rows)
    build = time.monotonic() - t0
    seen = set()
    history = []
    curve = []
    seq = []
    train_s = 0.0
    eval_s = 0.0
    calls = 0

    def log(step):
        nonlocal eval_s
        start = time.monotonic()
        stats, _ = report(net, arm, data["dev"])
        eval_s += time.monotonic() - start
        curve.append(dict(step=step, train_s=train_s, queries=calls, **stats))

    log(0)
    for step in range(1, 101):
        t0 = time.monotonic()
        idx = s.context.choice(len(rows), 8, replace=False).tolist()
        seq.append(idx)
        cases = [rows[i] for i in idx]
        x = [numeric(c) for c in cases]
        if arm == "risk":
            objective = F.binary_cross_entropy_with_logits(net.risk(x).double(), y[idx, 10:].sum(1))
        elif arm == "distill":
            objective = analytic(net, cases, y[idx], t[idx])
        else:
            h, old, _ = net.sample(x, 8, s.sampling)
            logq = net.score(x, h)[0]
            torch.testing.assert_close(logq.detach(), old, rtol=0, atol=1e-5)
            joint = torch.tensor(
                np.array([sum(score(c, v.numpy())) for c, v in zip(cases, h, strict=True)]),
                dtype=torch.double,
            )
            calls += h.numel()
            seen.update((i, j) for i, b in zip(idx, h.tolist(), strict=True) for j in b)
            objective = loss(arm, logq, joint=joint).mean()
        opt.zero_grad(set_to_none=True)
        objective.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        history.append([float(objective.detach()), float(norm)])
        train_s += time.monotonic() - t0
        if step in (25, 50, 75, 100):
            log(step)
    arrays = {}
    metrics_out = {}
    for key in ("dev", "rare"):
        sm, vec = report(net, arm, data[key])
        metrics_out[key] = sm
        arrays.update({key + "_" + a: v for a, v in vec.items()})
    file = out / f"k{k}-{arm}-{seed}.npz"
    atomic(file, lambda stream: np.savez_compressed(stream, **arrays))
    config = dict(
        k=k,
        seed=seed,
        arm=arm,
        steps=100,
        batch=8,
        group=8,
        lr=0.01,
        model="numeric",
        data=fingerprint(data),
    )
    return dict(
        run_id=identity(config),
        config=config,
        training_s=train_s,
        curve_eval_s=eval_s,
        cpu_s=time.process_time() - start,
        wall_s=time.monotonic() - wall,
        history=history,
        curve=curve,
        peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        train_target_build_s=build,
        init=init,
        final=tensor_hash(net.named_parameters()),
        order=identity(seq),
        full_queries=calls,
        unique_queries=len(seen),
        factor_terms=len(rows) * (16 + 64 * k) if exact else 0,
        frozen_context_labels=len(rows) if exact else 0,
        params=sum(p.numel() for p in net.parameters()),
        evaluation=metrics_out,
        file=file.name,
        sha256=digest(file),
    )


def check(rows, out):
    assert len(rows) == len(LEVELS) * len(ARMS) * len(SEEDS)
    for k, seed in itertools.product(LEVELS, SEEDS):
        sub = [r for r in rows if r["config"]["k"] == k and r["config"]["seed"] == seed]
        assert {r["config"]["arm"] for r in sub} == set(ARMS)
        assert len({r["order"] for r in sub}) == len({r["init"] for r in sub}) == 1
    for r in rows:
        file = out / r["file"]
        assert digest(file) == r["sha256"]
    result = {}
    for k, arm in itertools.product(LEVELS, ARMS):
        sub = [r for r in rows if r["config"]["k"] == k and r["config"]["arm"] == arm]

        def summary(sub=sub):
            res = {
                fld: interval([r[fld] for r in sub])
                for fld in ("training_s", "train_target_build_s", "unique_queries")
            }
            for part in ("dev", "rare"):
                res[part] = {
                    fld: interval([r["evaluation"][part][fld] for r in sub])
                    for fld in sub[0]["evaluation"][part]
                }
            return res

        result[f"k{k}/{arm}"] = summary()
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    out = args.out
    if args.verify:
        stored = json.loads((out / "registry.json").read_text())
        assert check(stored["runs"], out) == stored["summary"]
        return
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    parent = time.process_time()
    measured = profile()
    put(out / "classical.json", measured)
    print(
        "costs",
        [(k, r["collapse_ms"], r["enumeration_ms"]) for k, r in measured.items()],
        flush=True,
    )
    jobs = list(itertools.product(LEVELS, ARMS, SEEDS))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(train, k, a, s, out) for k, a, s in jobs]
        rows = []
        for i, f in enumerate(futures):
            rows.append(f.result())
            if (i + 1) % 12 == 0:
                print(i + 1, time.monotonic() - start, flush=True)
    summary = check(rows, out)
    put(
        out / "registry.json",
        dict(
            summary=summary,
            runs=rows,
            wall_s=time.monotonic() - start,
            cpu_s=time.process_time() - parent + sum(r["cpu_s"] for r in rows),
            gpu_s=0.0,
        ),
    )


if __name__ == "__main__":
    main()
