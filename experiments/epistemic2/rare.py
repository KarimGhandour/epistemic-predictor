"""Measure learned and finite-sample errors separately. Simulator probabilities only."""

import argparse
import json
import resource
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import softmax

from .cpu import archive, results
from .features import digest
from .rebuild import interval, label
from .storage import put
from .worlds import create_splits, score

SOURCES = (
    "pre/frozen",
    "pre/distill",
    "pre/hellinger",
    "pre/hellinger/mix",
    "pre/forward",
    "pre/entropy",
    "numeric/distill",
    "numeric/hellinger",
    "numeric/forward",
    "numeric/entropy",
)
R = 512
SEED = 713001


def stats(est, true):
    delta = est - true
    return dict(
        bias=float(delta.mean()),
        mae=float(abs(delta).mean()),
        mse=float((delta**2).mean()),
        variance=float(est.var()),
        relative_mae=float(abs(delta).mean() / true),
    )


def study(joint, q, prior, k, rng, *, reference=False, trials=R):
    m = np.arange(len(joint)) >= 12
    a = np.arange(len(joint)) >= 10
    r = np.exp(joint)
    p = r / r.sum()
    theta = p[m].sum()
    risk = p[a].sum()
    out = {}

    def save(name, x, y, ess, miss, query, tokens):
        out[name] = dict(
            rare=stats(x, theta),
            risk=stats(y, risk),
            ess=float(np.mean(ess)),
            miss=float(miss),
            scores=int(query),
            completion_token_ceiling=int(tokens),
        )

    def iid(name, proposal, alternatives=False):
        # Multinomial counts are distributionally identical to K independent draws.
        counts = rng.multinomial(k, proposal, size=trials)
        f = (counts @ m) / k
        g = (counts @ a) / k
        miss = (1 - proposal[m].sum()) ** k
        if name in ("raw", "exact") or alternatives:
            save(name, f, g, k, miss, 16 if name == "exact" else 0, 0 if name == "exact" else 4 * k)
        if name == "exact":
            return
        # The proposal remains strictly positive for all 16 terminals.
        w = r / proposal
        total = counts @ w
        z = (counts @ (m * w)) / total
        v = (counts @ (a * w)) / total
        qname = {"raw": "snis", "oversample": "defensive", "prior": "prior_snis"}[name]
        save(qname, z, v, total**2 / (counts @ (w * w)), miss, k, 0 if name == "prior" else 4 * k)

    if reference:
        iid("exact", p)
        iid("prior", prior)
        return out
    iid("raw", q)
    iid("oversample", 0.75 * q + 0.25 * m / m.sum(), True)
    # The rare set is a complete first slot, so its q mass requires just one
    # masked softmax. Condition that slot on the complement for the random part.
    z_tail = r[m].sum()
    complement = q[~m] / q[~m].sum()
    n = k - m.sum()
    if n <= 0:
        raise ValueError("not enough proposals for partial integration")
    b = rng.multinomial(n, complement, size=trials)
    weights = r[~m] / complement
    denom = b @ weights
    mixed = denom + n * z_tail
    save(
        "partial",
        n * z_tail / mixed,
        ((b @ (weights * a[~m])) + n * z_tail) / mixed,
        denom**2 / (b @ np.square(weights)),
        0,
        k,
        4 * n,
    )
    return out


def corruption():
    # Compare a perfect sampler for a misspecified independent target with the
    # stipulated dependent law and an observationally equivalent omitted outcome.
    rows = []
    for c in create_splits()["dev"]:
        p = softmax(sum(score(c, np.arange(16))))
        wrong = softmax(sum(score(c, np.arange(16), independent=True)))
        rows.append(
            dict(
                key=c.key,
                wrong_target_sampler_tv=0.0,
                target_tv=0.5 * float(abs(p - wrong).sum()),
                risk=float(p[10:].sum()),
                misspecified=float(wrong[10:].sum()),
                excluded=0.88,
            )
        )
    # Equal passive laws for two hypotheses, prior 1/2. A fresh measured bit,
    # sensitivity .9 and false-positive rate .1, costs .04.
    loss0 = min(0.25, 0.5)
    loss1 = 0.5 * min(0.25, 0.1) + 0.5 * min(0.25, 0.9)
    a = np.array([r["risk"] for r in rows])
    b = np.array([r["misspecified"] for r in rows])
    return dict(
        rows=rows,
        independence_risk_mae=float(abs(a - b).mean()),
        omitted_risk_mae=float(abs(a - 0.88).mean()),
        passive=dict(
            identical_likelihood=True,
            prior=0.5,
            posterior_after_any_supported_history=0.5,
            post_green=0.1,
            post_red=0.9,
            decline=0.25,
            loss0=loss0,
            loss1=loss1,
            price=0.04,
            net_value=loss0 - loss1 - 0.04,
            net_value_of_copy=-0.04,
        ),
    )


def aggregate(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for estimator, stats in r["estimators"].items():
            key = f"{r['source']}/{r['K']}/{estimator}"
            groups[key][r["fit"]].append(stats)
    result = {}
    for name, byfit in groups.items():
        summary = {}
        for m, keys in (
            ("rare", ("mae", "mse", "bias", "variance", "relative_mae")),
            ("risk", ("mae", "mse", "bias", "variance")),
            ("", ("ess", "miss", "scores", "completion_token_ceiling")),
        ):
            for k in keys:
                means = [
                    np.mean([(r[m] if m else r)[k] for r in group]) for group in byfit.values()
                ]
                summary[(m + "_" if m else "") + k] = interval(means)
        result[name] = summary
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    a = p.parse_args()
    t = time.monotonic()
    tick = time.process_time()
    paired = results(a.root / "paired")
    cases = create_splits()["rare"]
    out = a.root / "rare"
    out.mkdir(parents=True, exist_ok=False)
    selected = [r for r in paired if label(r["job"]) in SOURCES]
    rows = []
    for k in (8, 64):
        for j, c in enumerate(cases):
            prior, ll = score(c, np.arange(c.size))
            joint = prior + ll
            p = softmax(joint)
            base = dict(K=k, key=c.key, theta=float(p[12:].sum()), adverse=float(p[10:].sum()))
            ref = study(
                joint, p, np.exp(prior), k, np.random.default_rng([SEED, k, j, 0]), reference=True
            )
            rows.append(dict(source="oracle", fit=0, estimators=ref, **base))
            for i, r in enumerate(selected):
                entry = r["evaluation"]["rare"]["rows"][j]
                assert entry["key"] == c.key
                q = softmax(entry["logq"])
                est = study(joint, q, np.exp(prior), k, np.random.default_rng([SEED, k, j, i + 1]))
                rows.append(
                    dict(
                        source=label(r["job"]),
                        fit=r["job"]["seed"],
                        q_rare=float(q[12:].sum()),
                        q_risk=float(q[10:].sum()),
                        estimators=est,
                        **base,
                    )
                )
    archive(out / "trial-summaries.jsonl.gz", rows)
    summary = aggregate(rows)
    put(out / "metrics.json", summary)
    put(out / "failure.json", corruption())
    put(
        out / "registry.json",
        dict(
            rows=len(rows),
            trials=R,
            seed=SEED,
            source_arms=SOURCES,
            sha256=digest(out / "trial-summaries.jsonl.gz"),
            wall_s=time.monotonic() - t,
            cpu_s=time.process_time() - tick,
            peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            gpu_s=0.0,
        ),
    )
    print(json.loads((out / "registry.json").read_text()))


if __name__ == "__main__":
    main()
