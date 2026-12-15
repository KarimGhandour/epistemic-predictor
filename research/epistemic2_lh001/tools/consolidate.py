"""Read-only postprocessing and integrity checks for completed LH001 development runs.

Execute with PYTHONPATH=. and without -O. No model training, model downloads or CUDA.
"""

import argparse
import csv
import json
import resource
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from experiments.epistemic2 import cpu, diagnostic, rare, rebuild, scale, tail
from experiments.epistemic2.features import digest
from experiments.epistemic2.panels import identity
from experiments.epistemic2.storage import put
from experiments.epistemic2.worlds import create_splits
from scipy.special import log_softmax


def load(path):
    return json.loads(path.read_text())


def check_saved_analytics(root):
    """Cover both archives, including curve checkpoints and the original seed ordering."""
    if not __debug__:
        raise RuntimeError("assertions required")
    verify = rebuild.rebuild(root)
    old = load(root / "paired-summary.json")
    for d in (verify, old):
        del d["checked"]["cpu_s"]
    if verify != old:
        raise ValueError("paired summary")
    rare_dir = root / "rare"
    source = rare_dir / "trial-summaries.jsonl.gz"
    if digest(source) != load(rare_dir / "registry.json")["sha256"]:
        raise ValueError("rare archive")
    rows = cpu.read(source)
    if rare.aggregate(rows) != load(rare_dir / "metrics.json") or rare.corruption() != load(
        rare_dir / "failure.json"
    ):
        raise ValueError("rare estimator reconstruction")
    return dict(paired=verify["checked"], rare_rows=len(rows))


def exact(cases):
    return log_softmax(np.array([rebuild.scalar_joint(c) for c in cases]), axis=1)


def factorize(c):
    # Independent scalar formula. A local pair with joint root-redraw strength c
    # has mixture weights c^2 and 1-c^2 on exact copies and independent draws.
    root = rebuild.scalar_joint(scale.replace(c, panels=()))
    cells = np.zeros((len(c.panels), 16, 4))
    for j, (a, b) in enumerate(c.panels):
        for h in range(16):
            rate = (0.12, 0.32, 0.67, 0.82)[h // 4] + 0.07 * ((h // 2) % 2)
            linked = 0.75 if h % 2 else 0.2
            for u in range(4):
                reliable = 0.95 if u >= 2 else 0.66
                p = reliable * rate + (1 - reliable) * (1 - rate)
                first = p if a else 1 - p
                second = p if b else 1 - p
                w = (c.copy / 100) ** 2 if u % 2 else 0.0
                local = (first if a == b else 0.0) * w + (1 - w) * first * second
                cells[j, h, u] = (
                    local * (0.65 if u >= 2 else 0.35) * (linked if u % 2 else 1 - linked)
                )
    totals = cells.sum(-1)
    return log_softmax(root + np.log(totals).sum(0)), cells / totals[:, :, None]


def scale_check(root):
    src = root / "scale"
    reg = load(src / "registry.json")
    if scale.check(reg["runs"], src) != reg["summary"]:
        raise ValueError("scale summary")
    worst = []
    for k in scale.LEVELS:
        for panel in ("dev", "rare"):
            pairs = [factorize(c) for c in scale.design(k)[panel]]
            rootlp = np.stack([x for x, _ in pairs])
            local = np.stack([x for _, x in pairs])
            p = np.exp(rootlp)
            for r in reg["runs"]:
                if r["config"]["k"] != k:
                    continue
                with np.load(src / r["file"], allow_pickle=False) as x:
                    if r["config"]["arm"] == "risk":
                        fields = dict(risk_mae=abs(x[panel + "_r"] - p[:, 10:].sum(1)).mean())
                    else:
                        m = x[panel + "_m"]
                        lq = x[panel + "_lq"]
                        q = np.exp(m)
                        np.testing.assert_allclose(q.sum(1), 1, rtol=0, atol=1e-12)
                        np.testing.assert_allclose(np.exp(lq).sum(-1), 1, rtol=0, atol=1e-12)
                        loss = (local * (np.log(local) - lq)).sum((1, 3))
                        fields = dict(
                            fkl=(p * (rootlp - m + loss)).sum(1).mean(),
                            nll=-(p * (m + (local * lq).sum((1, 3)))).sum(1).mean(),
                            root_tv=0.5 * abs(p - q).sum(1).mean(),
                            rare_target=p[:, 12:].sum(1).mean(),
                            rare_q=q[:, 12:].sum(1).mean(),
                            rare_mae=abs((p - q)[:, 12:].sum(1)).mean(),
                            risk_mae=abs((p - q)[:, 10:].sum(1)).mean(),
                        )
                        if k <= 4:
                            pp = p[..., None]
                            qq = q[..., None]
                            for j in range(k):
                                pp = (pp[:, :, :, None] * local[:, j, :, None, :]).reshape(
                                    len(p), 16, -1
                                )
                                qq = (qq[:, :, :, None] * np.exp(lq[:, j, :, None, :])).reshape(
                                    len(p), 16, -1
                                )
                            fields["joint_tv"] = 0.5 * abs(pp - qq).sum((1, 2)).mean()
                target = r["evaluation"][panel]
                if set(fields) != set(target):
                    raise ValueError("unaccounted scale metric")
                worst.extend(abs(float(val) - target[m]) for m, val in fields.items())
    if max(worst) > 1e-10:
        raise ValueError("incorrect factorization")
    return dict(files=len(reg["runs"]), scalars=len(worst), max_abs=max(worst))


def check_prior(root, lp):
    dr = root / "diagnostics"
    rows = cpu.read(dr / "prior.jsonl.gz")
    old = load(dr / "prior.json")
    grouped = defaultdict(lambda: defaultdict(list))
    worst = []
    for r in rows:
        name = r["label"] + "/" + r["panel"]
        pred = np.exp(r["logq"])
        p = np.exp(lp[r["panel"]])
        diff = p - pred
        actual = dict(
            tv=0.5 * abs(diff).sum(1).mean(),
            risk_mae=abs(diff[:, 10:].sum(1)).mean(),
            rare=pred[:, 12:].sum(1).mean(),
            rare_mae=abs(diff[:, 12:].sum(1)).mean(),
        )
        for key, value in actual.items():
            worst.append(abs(value - r["adjusted"][key]))
            grouped[name][key].append(value)
            grouped[name]["delta_" + key].append(value - r["original"][key])
    for name, d in grouped.items():
        for key, v in d.items():
            worst.append(abs(np.mean(v) - old[name][key]["mean"]))
    if max(worst) > 1e-10:
        raise ValueError("incorrect prior adjustment metrics")
    return dict(rows=len(rows), max_abs=max(worst))


def compare_rows(logp, lq, cases, devq=None):
    p, q = np.exp(logp), np.exp(lq)
    costs = 0.5 * abs(p[:, None, :] - q[None, :, :]).sum(-1)
    other = ~np.eye(len(q), dtype=bool)
    aligned = costs.diagonal()
    row = dict(tv=aligned, gain_tv=costs[other].reshape(len(p), -1).mean(1) - aligned)
    # For each reference, reassign only within an identical public prior and copy rate.
    # A model conditioning only on these two parameters cannot gain from realignment.
    match = (
        np.array([[c.rare == v.rare and c.copy == v.copy for v in cases] for c in cases]) & other
    )
    if np.all(match.any(1)):
        row["fixed_rates_gain"] = (costs * match).sum(1) / match.sum(1) - aligned
    if devq is not None:
        row["update_gain"] = 0.5 * abs(p - np.exp(devq)).sum(1) - aligned
    return row


def summarize(root, dest):
    checks = check_saved_analytics(root)
    cases = create_splits()
    lp = {name: exact(cs) for name, cs in cases.items()}
    checks["scale"] = scale_check(root)
    checks["prior"] = check_prior(root, lp)
    att = root / "attention/paired"
    news, qv = diagnostic.attention(att, lp)
    if news != load(root / "diagnostics/attention.json"):
        raise ValueError("attention recalculation")
    if [r["run_id"] for r in qv] != load(att / "registry.json")["ids"]:
        raise ValueError("attention identities")
    checks["attention_max_abs"] = news["reconstruction"]
    checks["attention_fits"] = len(qv)
    allrows = []
    pairs = defaultdict(list)
    estimates = defaultdict(list)
    keys = defaultdict(list)
    counters = defaultdict(list)
    records = cpu.results(root / "paired")
    for group, batch in [("readout", records), ("qv", qv)]:
        for r in batch:
            if identity(r["metadata"]) != r["run_id"] or r["status"] != "complete":
                raise ValueError("invalid run")
            j = r["job"]
            arm = group + "/" + rebuild.label(j) + ("/50" if j.get("steps") == 50 else "")
            keys[arm].append(j["seed"])
            cost = dict(
                **r["counters"], parameters=r["metadata"]["active_params"], **r["resources"]
            )
            counters[arm].append(cost)
            d = r["evaluation"]
            if j["arm"] == "rtb":
                continue
            for k, v in d.items():
                if k == "train":
                    continue
                rows = v["rows"]
                field = "dev" if k.startswith("dev_") else k
                if [x["key"] for x in rows] != [x.key for x in cases[field]]:
                    raise ValueError("case identities")
                stats, rates = rebuild.recompute(rows, lp[field])
                if j["arm"] != "risk":
                    logq = log_softmax(np.array([x["logq"] for x in rows]), axis=1)
                    paired = (
                        log_softmax(np.array([x["logq"] for x in d["dev"]["rows"]]), axis=1)
                        if k == "parameters"
                        else None
                    )
                    stats.update(compare_rows(lp[field], logq, cases[field], paired))
                for metric, values in stats.items():
                    pairs[arm, k, metric].append(values)
                for name, value in rates.items():
                    estimates[arm, k, name].append(value)
    for arm, vals in load(root / "diagnostics/ridge.json").items():
        name = "ridge/" + arm
        for k in ("dev", "parameters", "composition", "rare"):
            q = np.array(vals[k]["logq"])
            stats = compare_rows(
                lp[k], q, cases[k], vals["dev"]["logq"] if k == "parameters" else None
            )
            if abs(stats["tv"].mean() - vals[k]["tv"]) > 1e-11:
                raise ValueError("ridge")
            for metric, values in stats.items():
                pairs[name, k, metric].append(values)
    for key, v in load(root / "paired-summary.json")["constant"].items():
        for panel, block in v.items():
            q = np.array(block["q"])
            pairs["constant/" + key, panel, "tv"].append(0.5 * abs(np.exp(lp[panel]) - q).sum(1))
    result = defaultdict(dict)
    for (arm, k, metric), array in pairs.items():
        summaries = result[arm].setdefault(k, {})
        summaries[metric] = rebuild.interval(np.mean(array, axis=1))
    for (arm, k, metric), array in estimates.items():
        result[arm][k].setdefault("threshold", {})[metric] = rebuild.interval(array)
    contrasts = {}
    for k in ("dev", "parameters"):
        for method in ("distill", "hellinger"):
            a = "qv/pre/" + method
            for b in (
                "qv/random/" + method,
                "constant/median_lp",
                "ridge/pre/plain/final",
                "ridge/numeric",
            ):
                diff = np.subtract(pairs[a, k, "tv"], pairs[b, k, "tv"])
                if b.startswith("qv/") and keys[a] != keys[b]:
                    raise ValueError("seed order")
                contrasts[a + " - " + b + "/" + k] = rebuild.bootstrap(diff)
    for arm, subsets in result.items():
        for panel, x in subsets.items():
            entry = {"arm": arm, "panel": panel}
            entry.update({k: v["mean"] for k, v in x.items() if k != "threshold"})
            entry.update({k: v["mean"] for k, v in x.get("threshold", {}).items()})
            allrows.append(entry)
    fields = ["arm", "panel"] + sorted(
        set().union(*(row.keys() for row in allrows)) - {"arm", "panel"}
    )
    with (dest / "comparisons.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(allrows, key=lambda r: (r["arm"], r["panel"])))
    costs = {
        a: {field: float(np.mean([row[field] for row in rows])) for field in rows[0]}
        for a, rows in counters.items()
    }
    put(
        dest / "sensitivity.json",
        dict(checks=checks, summary=result, paired_tv=contrasts, mean_cost=costs),
    )
    return checks


def inventory(root, dest):
    costs = {}
    registry = []
    for stage in ("pilot", "paired", "attention/profile", "attention/paired"):
        sub = root / stage
        ledger = load(sub / "registry.json")
        if stage.startswith("attention"):
            if digest(sub / "results.jsonl.gz") != ledger["sha256"]:
                raise ValueError("attention archive")
            batch = cpu.read(sub / "results.jsonl.gz")
            if [r["job"] for r in batch] != list(tail.jobs(sub.name)):
                raise ValueError("unexpected attention design")
        else:
            batch = cpu.results(sub)
        if [r["run_id"] for r in batch] != ledger["ids"] or len(set(ledger["ids"])) != len(batch):
            raise ValueError("duplicate or missing fit")
        for i, r in enumerate(batch):
            if identity(r["metadata"]) != r["run_id"] or r["status"] != "complete":
                raise ValueError("invalid metadata")
            registry.append(
                dict(
                    stage=stage,
                    index=i,
                    job=r["job"],
                    id=r["run_id"],
                    weights=r["trained_sha256"],
                    training_scores=r["counters"]["scores"],
                    offline_scores=r["counters"]["offline_scores"],
                    cpu_s=r["resources"]["cpu_s"],
                    wall_s=r["resources"]["wall_s"],
                )
            )
        costs[stage] = dict(
            n=len(batch),
            cpu_s=ledger["cpu_s"],
            wall_s=ledger.get("elapsed_s"),
            sum_run_wall_s=sum(r["resources"]["wall_s"] for r in batch),
            peak_process_MiB=max(r["resources"]["peak_rss_MiB"] for r in batch),
            training_scores=sum(r["counters"]["scores"] for r in batch),
            offline_scores=sum(r["counters"]["offline_scores"] for r in batch),
        )
    levels = load(root / "scale/registry.json")
    runs = levels["runs"]
    for i, r in enumerate(runs):
        registry.append(
            dict(
                stage="scale",
                index=i,
                job=r["config"],
                id=r["run_id"],
                weights=r["final"],
                file=r["file"],
                training_scores=r["full_queries"],
                factor_terms=r["factor_terms"],
                cpu_s=r["cpu_s"],
                wall_s=r["wall_s"],
            )
        )
    costs["scale"] = dict(
        n=len(runs),
        cpu_s=levels["cpu_s"],
        wall_s=levels["wall_s"],
        peak_process_MiB=max(r["peak_rss_MiB"] for r in runs),
        training_scores=sum(r["full_queries"] for r in runs),
        factor_terms=sum(r["factor_terms"] for r in runs),
    )
    if len({x["id"] for x in registry}) != len(registry):
        raise ValueError("colliding ids")
    for k in (
        "rare/registry",
        "diagnostics/cost-readout",
        "diagnostics/cost-tail",
        "../audit/pre",
        "../audit/random",
        "../audit/pre-attention",
        "../audit/random-attention",
        "../audit/r9-repeat",
        "../audit/r9-thread",
    ):
        r = load(root / (k + ".json"))
        costs[k] = dict(
            cpu_s=r["cpu_s"],
            wall_s=r.get("wall_s"),
            peak_process_MiB=r.get("rss_MiB", r.get("peak_MiB")),
        )
    costs["readout-reconstruction"] = dict(
        cpu_s=load(root / "paired-summary.json")["checked"]["cpu_s"]
    )
    (dest / "registry.jsonl").write_text(
        "".join(json.dumps(r, sort_keys=True) + "\n" for r in registry)
    )
    put(
        dest / "measurement.json",
        dict(
            measured_core_hours=sum(r["cpu_s"] for r in costs.values()) / 3600,
            runs=len(registry),
            breakdown=costs,
            gpu_hours=0,
            paid_api_usd=0,
            scope="Archived CPU portions. Excludes unmetered setup, tests, new consolidation and partner compute. Null is unrecorded. Peak is process RSS, overlapping run walls are not elapsed time.",
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    root = args.root / "development"
    args.dest.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    tick = time.process_time()
    print(summarize(root, args.dest))
    inventory(root, args.dest)
    print(
        dict(
            reconstruction_cpu_s=time.process_time() - tick,
            wall_s=time.perf_counter() - start,
            rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        )
    )
