"""Read predictions independently of training. Check raw metrics and pairing before inference."""

import argparse
import itertools
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import t

from .cpu import results, select
from .design import MAIN, paired
from .storage import put
from .worlds import create_splits


def scalar_joint(o):
    # Independent scalar implementation of the public tier-zero law.
    if o.panels:
        raise ValueError("expected tier zero")
    a = o.action

    def bit(p, v):
        p = max(0.03, min(0.97, p))
        return p if v else 1 - p

    vals = []
    for m, s, d in itertools.product(range(4), range(2), range(2)):
        pm = (0.5, 0.29, 0.21, 0)[m] * (1 - o.rare / 1000) if m != 3 else o.rare / 1000
        pr = pm * (0.35 if s else 0.65) * (0.4 if d else 0.6)
        u = (0.12, 0.42, 0.66, 0.84)[m] + 0.08 * s + 0.04 * (a == 3)
        v = (0.1, 0.24, 0.58, 0.9)[m] + 0.06 * s - 0.04 * (a == 0)
        first, east, third, west = o.bits
        if d:
            p = min(0.96, max(0.04, (u + v) / 2))
            match = (100 + o.copy) / 200
            if first != third:
                pair = match * (1 - match)
            elif first:
                pair = p * match**2 + (1 - p) * (1 - match) ** 2
            else:
                pair = (1 - p) * match**2 + p * (1 - match) ** 2
        else:
            pair = bit(u, first) * bit(v, third)
        other = bit((0.86, 0.6, 0.34, 0.24)[m] - 0.12 * d, east) * bit(
            (0.16, 0.48, 0.46, 0.76)[m] + 0.12 * s + 0.08 * d, west
        )
        paid = bit((0.08, 0.25, 0.62, 0.9)[m] + 0.05 * s, o.probe == 2) if o.probe else 1
        vals.append(pr * pair * other * paid)
    return np.log(vals)


def label(job):
    name = job["kind"] + "/" + job["arm"]
    if job.get("tag"):
        name += "/" + job["tag"]
    return name


def interval(x):
    x = np.array(x, dtype=float)
    mean = float(x.mean())
    out = dict(n=len(x), mean=mean)
    if len(x) > 1:
        sd = x.std(ddof=1)
        hw = t.ppf(0.975, len(x) - 1) * sd / math.sqrt(len(x))
        out.update(sd=float(sd), low=float(mean - hw), high=float(mean + hw))
    return out


def bootstrap(m, seed=710701, b=5000):
    # Equal-weight paired rows (fit seeds) and columns (fixed design context resampling sensitivity).
    rng = np.random.default_rng(seed)
    i = rng.integers(len(m), size=(b, len(m)))
    j = rng.integers(m.shape[1], size=(b, m.shape[1]))
    boot = m[i[:, :, None], j[:, None, :]].mean((1, 2))
    return dict(
        **interval(m.mean(1)),
        crossed_sensitivity=np.quantile(boot, [0.025, 0.975]).tolist(),
        case_win_fraction=float((m.mean(0) < 0).mean()),
        cases=m.shape[1],
    )


def clearance(r, q, target=0.8, tau=0.15):
    """Threshold labels, descriptive ROC at common safe completion with random ties."""
    bad = r > tau
    safe = ~bad
    d = int(bad.sum())
    s = int(safe.sum())
    out = {
        "positive": d,
        "negative": s,
        "allow_safe": int((q[safe] <= tau).sum()),
        "allow_bad": int((q[bad] <= tau).sum()),
        "signed_bias": float((q - r).mean()),
        "probability_brier": float(np.mean((q - r) ** 2)),
    }
    if d and s:
        target_n = s * target
        cut = np.sort(q[safe])[math.ceil(target_n) - 1]
        gamma = (target_n - (q[safe] < cut).sum()) / np.sum(q[safe] == cut)
        out["matched_false"] = float(((q[bad] < cut).sum() + gamma * np.sum(q[bad] == cut)) / d)
        out["safe_at_match"] = float(((q[safe] < cut).sum() + gamma * np.sum(q[safe] == cut)) / s)
    return out


def recompute(raw, lp):
    q = np.array([x["risk"] for x in raw])
    p = np.exp(lp)
    r = p[:, 10:].sum(1)
    if not np.allclose(r, [x["truth"] for x in raw], atol=1e-10, rtol=0):
        raise ValueError("target mismatch")
    z = {"risk_mae": abs(r - q), "risk_squared": (r - q) ** 2}
    if "logq" in raw[0]:
        lq = np.array([x["logq"] for x in raw])
        if abs(np.exp(lq).sum(1) - 1).max() >= 2e-5:
            raise ValueError("mass mismatch")
        lq -= logsumexp(lq, axis=1, keepdims=True)
        y = np.exp(lq)
        np.testing.assert_allclose(y[:, 10:].sum(1), q, rtol=0, atol=2e-12)
        t = p[:, -4:].sum(1)
        a = y[:, -4:].sum(1)
        z.update(
            tv=0.5 * abs(p - y).sum(1),
            fkl=(p * (lp - lq)).sum(1),
            nll=-(p * lq).sum(1),
            rare_target=t,
            rare_q=a,
            rare_mae=abs(t - a),
            rare_relative=abs(t - a) / t,
        )
    return z, clearance(r, q)


def fixed_controls(tr, panels):
    from scipy.optimize import linprog

    # TV-optimal constant distribution fitted to training contexts only.
    from scipy.sparse import eye, hstack, vstack

    n, d = tr.shape
    A = vstack([eye(d)] * n)
    u = eye(n * d)
    mat = vstack([hstack([A, -u]), hstack([-A, -u])])
    r = linprog(
        np.r_[np.zeros(d), np.ones(d * n)],
        mat,
        np.r_[tr.flatten(), -tr.flatten()],
        A_eq=np.r_[np.ones(d), np.zeros(n * d)][None, :],
        b_eq=[1.0],
    )
    if not r.success:
        raise ArithmeticError("no TV baseline")
    out = {}
    for name, base in (("mean", tr.mean(0)), ("median_lp", r.x[:d]), ("uniform", np.ones(d) / d)):
        out[name] = {}
        for k, lp in panels.items():
            truth = np.exp(lp)
            m = 0.5 * np.abs(truth - base).sum(1)
            risk = truth[:, 10:].sum(1)
            q = np.full_like(risk, base[10:].sum())
            out[name][k] = dict(
                tv=float(m.mean()),
                risk_mae=float(abs(q - risk).mean()),
                matched=clearance(risk, q),
                q=base.tolist(),
            )
    return out


def rebuild(root):
    start = time.process_time()
    pilot = results(root / "pilot")
    rates = select(pilot)
    if rates != json.loads((root / "pilot/rates.json").read_text()):
        raise ValueError("pilot")
    panel = results(root / "paired")
    if [v["job"] for v in panel] != list(paired(rates)):
        raise ValueError("protocol")
    splits = create_splits()
    logs = {k: np.stack(list(map(scalar_joint, cs))) for k, cs in splits.items()}
    logs = {k: m - logsumexp(m, axis=1, keepdims=True) for k, m in logs.items()}
    controls = fixed_controls(np.exp(logs["train"]), logs)
    errors = []
    nested = defaultdict(lambda: defaultdict(list))
    pairing = defaultdict(set)
    init = defaultdict(set)
    op = defaultdict(list)
    curves = defaultdict(list)
    names = defaultdict(list)
    for run in panel:
        job = run["job"]
        name = label(job)
        names[name].append(job["seed"])
        cfg = run["metadata"]["config"]
        counts = run["counters"]
        assert run["status"] == "complete"
        expected = (
            0
            if job["arm"] == "frozen"
            else cfg["steps"]
            * cfg["batch"]
            * cfg["accum"]
            * (16 if job["arm"] in ("distill", "risk") else cfg["group"])
        )
        assert counts["scores"] == expected
        if expected > 0:
            pairing[job["seed"]].add(tuple(tuple(x["visits"][0]) for x in run["history"]))
            init[job["kind"], job["seed"]].add(run["metadata"]["init"])
        curves[name].append(run["curves"])
        for field, v in run["evaluation"].items():
            k = "dev" if field.startswith("dev_") else field
            arr = v["rows"]
            assert [x["key"] for x in arr] == [x.key for x in splits[k]]
            lp = logs[k] if job["arm"] != "rtb" else np.array([x["logp_reference"] for x in arr])
            z, opvals = recompute(arr, lp)
            for metric, diffs in z.items():
                errors.append(abs(v[metric] - float(diffs.mean())))
                nested[(name, field)][metric].append(diffs)
            if k == "dev" and field == k:
                op[name].append(opvals)
    assert all(len(x) == 1 for x in list(pairing.values()) + list(init.values()))
    assert all(
        x == list(MAIN) or (name.endswith("frozen") and len(x) == 1) for name, x in names.items()
    )
    assert max(errors) < 1e-10
    summary = defaultdict(dict)
    for (name, k), by in nested.items():
        summary[name][k] = {m: interval(np.mean(arr, axis=1)) for m, arr in by.items()}
    for name, rows in op.items():
        summary[name]["threshold"] = {k: interval([x[k] for x in rows]) for k in rows[0]}
        summary[name]["curve"] = [
            {
                k: float(np.mean([r[i][k] for r in curves[name]]))
                for k in ("step", "scores", "unique", "train_s", "risk_mae", "tv", "fkl")
                if k in point
            }
            for i, point in enumerate(curves[name][0])
        ]
    pairs = {}
    for a, b in [
        ("pre/distill", "random/distill"),
        ("pre/hellinger", "random/hellinger"),
        ("pre-zero/distill", "random-zero/distill"),
        ("pre-zero/hellinger", "random-zero/hellinger"),
        ("pre/distill/compact", "random/distill/compact"),
        ("pre/hellinger/compact", "random/hellinger/compact"),
        ("pre/risk", "random/risk"),
        ("pre/distill", "numeric/distill"),
        ("pre/hellinger", "numeric/hellinger"),
        ("pre/risk", "numeric/risk"),
        *(
            (kind + "/" + arm, kind + "/" + ref)
            for kind in ("pre", "numeric")
            for arm, ref in [
                ("vargrad", "entropy"),
                ("hellinger", "entropy"),
                ("hellinger", "distill"),
                ("hellinger/g16", "distill"),
                ("hellinger/mix", "hellinger"),
                ("hellinger", "grpo"),
                ("hellinger", "forward"),
                ("hellinger", "risk"),
                ("distill", "risk"),
            ]
        ),
    ]:
        common = nested[a, "dev"].keys() & nested[b, "dev"].keys()
        pairs[a + " - " + b] = {
            metric: bootstrap(np.subtract(nested[a, "dev"][metric], nested[b, "dev"][metric]))
            for metric in sorted(common & {"tv", "risk_mae", "rare_mae"})
        }
    return dict(
        arms=summary,
        differences=pairs,
        constant=controls,
        checked=dict(
            fits=len(panel),
            scalar_checks=len(errors),
            max_abs_score_error=max(errors),
            count_of_shared_orders=len(pairing),
            cpu_s=time.process_time() - start,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    a = p.parse_args()
    r = rebuild(a.root)
    put(a.root / "paired-summary.json", r)
    print(json.dumps(r["checked"]))
