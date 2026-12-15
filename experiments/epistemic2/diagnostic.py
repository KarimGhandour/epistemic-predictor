"""Development-only evidence use, last-block controls and exact prior adjustment."""

import argparse
import json
import resource
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from scipy.special import log_softmax

from .attention import data_from
from .cpu import archive, read, results
from .features import digest
from .panels import identity, panels
from .rebuild import bootstrap, interval, label, recompute, scalar_joint
from .storage import put, restore, tensor_hash
from .symbolic import Symbolic, numeric
from .tail import jobs
from .worlds import create_splits

LAMBDA = (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0)


def reassignment(lp, lq):
    """Average all off-diagonal reassignments, avoiding random permutation noise."""
    x, y = np.exp(lp), np.exp(lq)
    tv = 0.5 * abs(x[:, None, :] - y[None, :, :]).sum(-1)
    kl = (x * lp).sum(1)[:, None] - x @ lq.T
    m = {}
    for name, z in (("tv", tv), ("fkl", kl)):
        aligned = np.diag(z).mean()
        lost = z[~np.eye(len(x), dtype=bool)].mean()
        m[name] = float(aligned)
        m["gain_" + name] = float(lost - aligned)
    return m


def ridge(a, b, x, reg):
    # Center each column using training cases and rescale the common Gram matrix.
    mean = a.mean(0)
    z = a - mean
    kernel = z @ z.T
    lam = reg * np.trace(kernel) / len(a)
    coef = np.linalg.solve(kernel + np.eye(len(a)) * lam, b - b.mean(0))
    return log_softmax((x - mean) @ z.T @ coef + b.mean(0), axis=1)


def predict(x, truth):
    keys = ("dev", "composition", "parameters", "rare")
    a = x["train"].astype(np.float64)
    b = truth["train"]
    # Subtract the mean logit for each case. The normalizing intercept cancels.
    b = b - b.mean(1, keepdims=True)
    out = []
    folds = np.random.default_rng(714122).permutation(len(a)) % 4
    for reg in LAMBDA:
        scores = []
        for k in range(4):
            q = ridge(a[folds != k], b[folds != k], a[folds == k], reg)
            scores.append(0.5 * abs(np.exp(q) - np.exp(truth["train"][folds == k])).sum(1).mean())
        out.append(float(np.mean(scores)))
    use = LAMBDA[np.argmin(out)]
    res = dict(train_tv_by_reg=out, reg=use)
    for key in keys:
        q = ridge(a, b, x[key], use)
        res[key] = dict(**reassignment(truth[key], q), logq=q.tolist())
    return res


def probes(cache, splits, truth):
    out = {}
    for kind in ("pre", "random"):
        pack, _ = data_from(cache, kind)
        for style in ("plain", "compact"):
            data = panels(splits, style, bundle=pack, augmented=False)
            for key, arr in [("final", pack["features"][:, 0]), ("bag", pack["bag"])]:
                fields = {s: arr[[o.observation for o in rows]].numpy() for s, rows in data.items()}
                out[kind + "/" + style + "/" + key] = predict(fields, truth)
    out["numeric"] = predict(
        {k: np.array([numeric(o) for o in v]) for k, v in splits.items()}, truth
    )
    return out


@torch.no_grad()
def prior_adjust(work, records, splits, truth):
    out = []
    for r in records:
        job = r["job"]
        if job["kind"] != "numeric" or job["arm"] == "risk":
            continue
        model = Symbolic()
        state = restore(work / "paired" / identity(job), r["run_id"])
        model.load_state_dict(state["params"], strict=job["arm"] != "tb")
        if tensor_hash(state["params"].items()) != r["trained_sha256"]:
            raise ValueError("wrong fit")
        for key in ("dev", "parameters", "rare", "composition"):
            cases = splits[key]
            base = [replace(c, rare=40) for c in cases]
            h = torch.arange(16).expand(len(cases), -1)

            def predict_logp(cases, model=model, h=h):
                return log_softmax(
                    model.score([numeric(c) for c in cases], h)[0].double().numpy(), axis=1
                )

            current = predict_logp(cases)
            ref = predict_logp(base)
            # Only prior ratios enter the correction.
            ratio = np.array(
                [[np.log((1000 - c.rare) / 960)] * 12 + [np.log(c.rare / 40)] * 4 for c in cases]
            )
            adjusted = log_softmax(ref + ratio, axis=1)
            from_oracle = log_softmax(np.array(list(map(scalar_joint, base))) + ratio, axis=1)
            np.testing.assert_allclose(from_oracle, truth[key], atol=1e-10)
            raw = log_softmax(np.array([x["logq"] for x in r["evaluation"][key]["rows"]]), axis=1)
            np.testing.assert_allclose(raw, current, atol=1e-4, rtol=0)

            def err(logq, lp=truth[key]):
                y = np.exp(lp)
                p = np.exp(logq)
                return dict(
                    tv=0.5 * abs(p - y).sum(1).mean(),
                    risk_mae=abs((p - y)[:, 10:].sum(1)).mean(),
                    rare_mae=abs((p - y)[:, 12:].sum(1)).mean(),
                    rare=p[:, 12:].sum(1).mean(),
                )

            out.append(
                dict(
                    label=label(job),
                    seed=job["seed"],
                    panel=key,
                    id=r["run_id"],
                    adjusted=err(adjusted),
                    original=err(current),
                    logq=adjusted.tolist(),
                )
            )
    return out


def attention(panel, truth):
    ref = json.loads((panel / "registry.json").read_text())
    p = panel / "results.jsonl.gz"
    assert digest(p) == ref["sha256"]
    rows = read(p)
    assert [r["job"] for r in rows] == list(jobs("paired"))
    scores = defaultdict(lambda: defaultdict(list))
    order = defaultdict(set)
    init = defaultdict(set)
    err = []
    for r in rows:
        j = r["job"]
        key = label(j) + ("/50" if j["steps"] == 50 else "")
        order[j["seed"]].add(identity([t["visits"] for t in r["history"][:50]]))
        init[j["kind"], j["seed"]].add(r["metadata"]["init"])
        for k, v in r["evaluation"].items():
            lp = truth["dev" if k.startswith("dev_") else k]
            stats, _ = recompute(v["rows"], lp)
            for metric, a in stats.items():
                err.append(abs(float(np.mean(a)) - v[metric]))
                scores[key, k][metric].append(a)
    assert max(err) < 1e-10 and all(len(v) == 1 for v in [*order.values(), *init.values()])
    summary = defaultdict(dict)
    for (key, field), s in scores.items():
        summary[key][field] = {k: interval(np.mean(z, axis=1)) for k, z in s.items()}
    paired = {}
    for a, b in [
        ("pre/distill", "random/distill"),
        ("pre/hellinger", "random/hellinger"),
        ("pre/hellinger", "pre/distill/50"),
        ("pre/hellinger", "pre/entropy"),
        ("pre/hellinger", "pre/distill"),
        ("pre/hellinger", "pre/vargrad"),
    ]:
        paired[a + " - " + b] = bootstrap(
            np.subtract(scores[a, "dev"]["tv"], scores[b, "dev"]["tv"])
        )
    return dict(arms=summary, paired_tv=paired, reconstruction=max(err)), rows


def analyze(args):
    start = time.process_time()
    t0 = time.monotonic()
    out = args.root / "diagnostics"
    out.mkdir(exist_ok=True)
    splits = create_splits()
    truth = {
        k: log_softmax(np.stack(list(map(scalar_joint, v))), axis=1) for k, v in splits.items()
    }
    if args.attention:
        result, records = attention(args.root / "attention/paired", truth)
        put(out / "attention.json", result)
    else:
        records = results(args.root / "paired")
        p = probes(args.cache, splits, truth)
        put(out / "ridge.json", p)
        adjusted = prior_adjust(args.work, records, splits, truth)
        archive(out / "prior.jsonl.gz", adjusted)
        vals = defaultdict(lambda: defaultdict(list))
        for row in adjusted:
            for k, v in row["adjusted"].items():
                table = vals[row["label"] + "/" + row["panel"]]
                table[k].append(v)
                table["delta_" + k].append(v - row["original"][k])
        put(
            out / "prior.json", {k: {f: interval(x) for f, x in v.items()} for k, v in vals.items()}
        )
    reassigned = defaultdict(lambda: defaultdict(list))
    for r in records:
        job = r["job"]
        if job["arm"] in ("risk", "rtb"):
            continue
        key = label(job) + ("/50" if job.get("steps") == 50 else "")
        for k, v in r["evaluation"].items():
            if k == "train":
                continue
            lp = truth["dev" if k.startswith("dev_") else k]
            q = log_softmax(np.array([x["logq"] for x in v["rows"]]), axis=1)
            for name, val in reassignment(lp, q).items():
                reassigned[key + "/" + k][name].append(val)
    name = "tail" if args.attention else "readout"
    put(
        out / f"alignment-{name}.json",
        {k: {f: interval(x) for f, x in v.items()} for k, v in reassigned.items()},
    )
    put(
        out / f"cost-{name}.json",
        dict(
            cpu_s=time.process_time() - start,
            wall_s=time.monotonic() - t0,
            rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            gpu_s=0.0,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--work", type=Path)
    p.add_argument("--attention", action="store_true")
    analyze(p.parse_args())
