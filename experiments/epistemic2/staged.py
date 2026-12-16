"""Sequential operator handoff. Planning and offline analysis never open a CUDA session."""

import argparse
import csv
import datetime as dt
import json
import os
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from . import benchmarks, campaign
from .features import digest
from .panels import identity
from .permit import approval
from .storage import put, restore, tensor_hash
from .worlds import create_splits, render

# A is an engineering check. B and C partition a single matched integration design.
BUDGET = {"P": 180, "A": 600, "B": 3600, "C": 3600, "PLUS": 36000}
PREV = {"B": "A", "C": "B", "PLUS": "C"}


def plan(stage, dtype="bf16", freeze=None):
    if stage == "P":
        return campaign.parity_plan(dtype)
    if stage == "A":
        return campaign.make_plan("C", dtype=dtype)
    if stage == "PLUS":
        return campaign.make_plan("D", dtype=dtype, freeze=freeze)
    arms = {"B": ["frozen", "distill"], "C": ["risk", "hellinger", "vargrad", "entropy", "grpo"]}[
        stage
    ]
    return campaign.make_plan("C", "integration", arms=arms, dtype=dtype)


def read(path):
    return json.loads(path.read_text())


def bounds(stage, seconds, memory):
    if stage not in BUDGET or type(seconds) is not int or not 60 < seconds <= BUDGET[stage]:
        raise ValueError("stage time outside reviewed allocation")
    if type(memory) is not int or not 1024 <= memory <= 12288:
        raise ValueError("stage memory outside reviewed allocation")


def gate(frozen, mean, median, fitted, gain, fixed):
    """Descriptive engineering screen fixed before Qwen results. No significance inference."""
    return dict(
        beats_frozen=fitted < frozen,
        beats_both_constants_by_001=fitted <= min(mean, median) - 0.01,
        alignment_at_least_002=gain >= 0.02,
        positive_fixed_parameter_gain=fixed > 0,
    )


def diagnostic(lp, lq, cases, unchanged=None):
    report = benchmarks.posterior_report(lp, lq)
    p = np.exp(lp)
    q = np.exp(lq)
    distance = np.abs(p[:, None] - q[None, :]).sum(2) * 0.5
    group = np.array([(o.rare, o.copy) for o in cases])
    valid = (group[:, None] == group[None, :]).all(2) & ~np.eye(len(p), dtype=bool)
    # Only average over rows with an alternative in the same parameter cell.
    which = valid.any(1)
    if which.any():
        report["fixed_gain"] = float(
            (
                (distance * valid).sum(1)[which] / valid.sum(1)[which] - distance.diagonal()[which]
            ).mean()
        )
    if unchanged is not None:
        report["update_gain"] = float(abs(p - unchanged).sum(1).mean() * 0.5 - report["tv"])
    return report


def verify_files(root, expected):
    if read(root / "plan.json") != expected:
        raise ValueError("incompatible plan")
    rows = read(root / "completed.json")
    controls = read(root / "controls.json")
    if controls["plan"] != identity(expected):
        raise ValueError("control identity")
    for index, (r, job) in enumerate(zip(rows, expected["jobs"], strict=True)):
        if (r["arm"], r["seed"], r["step"], r["scores"], r["path"]) != (
            job["fit"]["arm"],
            job["fit"]["seed"],
            job["updates"],
            job["scores"],
            f"{index:03d}-{job['fit']['arm']}-{job['fit']['seed']}",
        ):
            raise ValueError("changed job")
        d = root / r["path"]
        for f, key in [
            (root / "controls.json", "controls"),
            (d / "results.json", "receipt"),
            (d / "evidence.json", "evidence"),
        ]:
            if digest(f) != r[key]:
                raise ValueError("modified file " + f.name)
        raw = read(d / "results.json")
        if (
            raw["status"] != "complete"
            or raw["run_id"] != r["id"]
            or raw["metadata"]["config"] != job["fit"]
            or raw["metadata"]["data"] != controls["data"]
            or raw["trained_sha256"] != r["model_sha256"]
        ):
            raise ValueError("fit identity")
    return rows, controls


def analyze(root, expected, stage):
    """Independent per-context scoring from complete vectors. Never invoked during optimization."""
    rows, controls = verify_files(root, expected)
    splits = create_splits()
    summaries = []
    checks = {}
    table = {}
    diagnostics = {}
    for row in rows:
        trial = root / row["path"]
        raw = read(trial / "results.json")
        label = row["arm"] + ("-short" if row["comparison"] == "equal_scores" else "")
        if row["step"] and not any(h["grad"] > 0 for h in raw["history"]):
            raise ValueError("no gradient")
        if row["step"] and len(raw["history"]) != row["step"]:
            raise ValueError("truncated trajectory")
        devq = None
        for k, block in sorted(raw["evaluation"].items()):
            panel = block["rows"]
            cases = splits["dev" if k.startswith("dev_") else k][: len(panel)]
            if [c.key for c in cases] != [r["key"] for r in panel]:
                raise ValueError("misaligned cases")
            if k not in table:
                lp = np.stack([benchmarks.scalar_joint(c) for c in cases])
                lp = lp - np.logaddexp.reduce(lp, axis=1, keepdims=True)
                table[k] = dict(
                    ids=[c.key for c in cases],
                    logp=lp.tolist(),
                    prompts=[render(c, r["style"]) for c, r in zip(cases, panel, strict=True)]
                    if expected["model"] != "fixture"
                    else [],
                )
            lp = np.array(table[k]["logp"])
            if label == "risk":
                m = benchmarks.loss_report(lp, np.array([r["risk"] for r in panel]))
            else:
                lq = np.array([r["logq"] for r in panel])
                if k == "dev":
                    devq = np.exp(lq)
                m = diagnostic(lp, lq, cases, devq if k == "parameters" else None)
                if abs(m["tv"] - block["tv"]) > 1e-9:
                    raise ValueError("TV audit")
            if abs(m["risk_mae"] - block["risk_mae"]) > 1e-9:
                raise ValueError("risk audit")
            if k == "dev":
                diagnostics[label] = m
            summaries.append(
                dict(
                    arm=label,
                    seed=row["seed"],
                    panel=k,
                    scores=row["scores"],
                    updates=row["step"],
                    **{j: v for j, v in m.items() if not isinstance(v, dict)},
                )
            )
    if stage == "A":
        checks["nonzero_adapter_updates"] = all(
            read(root / r["path"] / "results.json")["metadata"]["active_params"] > 0
            for r in rows
            if r["step"]
        )
        if (root / "resource-ledger.json").exists():
            ledger = read(root / "resource-ledger.json")
            checks["complete"] = ledger["attempts"][-1]["outcome"] == "complete"
            cap = ledger["cap_MiB"]
            checks["memory_headroom"] = (
                max(v.get("reserved_peak_MiB", 0) for v in ledger["attempts"]) < 0.9 * cap
            )
    if stage == "B":
        const = controls["constant"]
        x = diagnostics["distill"]
        checks = gate(
            diagnostics["frozen"]["tv"],
            const["mean"]["dev"]["tv"],
            const["median_lp"]["dev"]["tv"],
            x["tv"],
            x["gain_tv"],
            x["fixed_gain"],
        )
    put(root / "targets.json", table)
    with (root / "scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in summaries for k in r)))
        writer.writeheader()
        writer.writerows(summaries)
    record = dict(
        stage=stage,
        plan=identity(expected),
        completed=digest(root / "completed.json"),
        checks=checks,
        passed=all(checks.values()),
        results=summaries,
    )
    put(root / "analysis.json", record)
    return record


def previous(root, stage, dtype):
    receipts = {}
    while stage in PREV:
        stage = PREV[stage]
        folder = root / stage
        design = plan(stage, dtype)
        review = analyze(folder, design, stage)
        ledger = read(folder / "resource-ledger.json")
        if (
            not review["passed"]
            or ledger["attempts"][-1]["outcome"] != "complete"
            or ledger["charged_s"] > BUDGET[stage]
        ):
            raise PermissionError(f"stop after stage {stage}, inspect evidence")
        receipts[stage] = review["completed"]
    return receipts


def describe(root, stage, dtype, seconds, memory, freeze=None):
    bounds(stage, seconds, memory)
    matrix = plan(stage, dtype, freeze)
    return dict(
        stage=stage,
        diagnostic_draws=80 if stage in ("P","A") else 0,
        plan_sha256=identity(matrix),
        seconds=seconds,
        memory_MiB=memory,
        output=str((root / stage).resolve()),
        **{k: sum(j[k] for j in matrix["jobs"]) for k in ("updates", "scores", "rollouts")},
        matrix_sha256=identity({**matrix, "freeze": None}),
    )


def authorize(
    root,
    cache,
    stage,
    dtype,
    seconds,
    memory,
    confirmation,
    *,
    resume=False,
    freeze=None,
    protocol=None,
):
    """The operator explicitly confirms the displayed stage, limits and output. No embedded grant."""
    preview = describe(root, stage, dtype, seconds, memory, freeze)
    phrase = "AUTHORIZE " + stage + " " + identity(preview)[:16]
    if confirmation != phrase:
        raise PermissionError("stage-specific PI approval required")
    prior = previous(root, stage, dtype)
    pre = cache / "qwen-preflight.json"
    if not pre.is_file():
        raise PermissionError("CPU preflight required")
    dest = root / stage
    path = root / ("approval-" + stage + ".json")
    matrix = plan(stage, dtype, freeze)
    payload = dict(
        campaign=matrix["campaign"],
        mode=matrix["mode"],
        plan_sha256=identity(matrix),
        output=preview["output"],
        seconds=seconds,
        memory_MiB=memory,
        prior=prior,
        gpu_authorized=True,
        gates_reviewed=True,
        license_reviewed=True,
        profile_reviewed="A" in prior,
        integration_reviewed="C" in prior,
        grant=identity(preview),
        cpu_preflight_sha256=digest(pre),
    )
    if stage == "PLUS":
        if not freeze or not protocol:
            raise PermissionError("supply reviewed protocol and freeze")
        payload.update(approved_freeze=freeze, protocol_sha256=digest(protocol))
    if path.exists():
        granted = read(path)
        if not resume or any(granted.get(k) != v for k, v in payload.items()):
            raise PermissionError("existing grant requires identical resume")
    else:
        if resume or dest.exists():
            raise PermissionError("missing original grant or existing run")
        payload["expires_utc"] = (dt.datetime.now(dt.UTC) + dt.timedelta(hours=24)).isoformat()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as f:
            json.dump(payload, f, sort_keys=True)
    approval(path, matrix, dest, protocol)
    return path


def bundle(root):
    """Include exact float32 adapter tensors separately from optimizer and restart state."""
    from safetensors.torch import save_file

    out = root / "evidence.zip"
    tmp = out.with_suffix(".partial")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
        for stage in BUDGET:
            folder = root / stage
            if not (folder / "plan.json").exists():
                continue
            exported = campaign.export(folder)
            with ZipFile(exported) as child:
                for name in child.namelist():
                    z.writestr(name, child.read(name))
            for name in ("scores.csv", "analysis.json", "targets.json"):
                if (folder / name).exists():
                    z.write(folder / name, stage + "/" + name)
            if (folder / "completed.json").is_file():
                for row in read(folder / "completed.json"):
                    if row["arm"] == "frozen":
                        continue
                    base = folder / row["path"]
                    saved = restore(base, row["id"])
                    if tensor_hash(saved["params"].items()) != row["model_sha256"]:
                        raise ValueError("adapter hash")
                    weights = base / "adapter.safetensors"
                    save_file(
                        {k: v.detach().contiguous() for k, v in saved["params"].items()},
                        str(weights),
                        metadata={"run_id": row["id"], "layout": "LH001 native Train.parameters"},
                    )
                    z.write(weights, str(weights.relative_to(root)))
        for name in ("curves.png", "comparison.csv", "paired.csv", "runtime.txt", "protocol.json"):
            if (root / name).exists():
                z.write(root / name, name)
    with ZipFile(tmp) as z:
        if z.testzip() or not z.namelist():
            raise ValueError("empty or corrupt export")
    os.replace(tmp, out)
    print("Portable evidence SHA-256", digest(out), flush=True)
    return out


def summarize(root):
    import matplotlib.pyplot as plt

    all_rows = []
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    curves = {}
    for stage in BUDGET:
        folder = root / stage
        if not (folder / "analysis.json").exists():
            continue
        a = read(folder / "analysis.json")
        if a["completed"] != digest(folder / "completed.json"):
            raise ValueError("receipt changed")
        rows, controls = verify_files(folder, read(folder / "plan.json"))
        print(stage, "checks", a["checks"], "passed", a["passed"])
        print(
            "TV controls",
            {k: v["dev"]["tv"] for k, v in controls["constant"].items()},
            {k: controls[k]["panels"]["dev"]["tv"] for k in ("numeric", "frozen_probe")},
        )
        for v in a["results"]:
            all_rows.append(dict(stage=stage, **v))
            if v["panel"] == "dev":
                print(
                    v["arm"],
                    v["seed"],
                    "TV",
                    v.get("tv"),
                    "gain",
                    v.get("gain_tv"),
                    "risk MAE",
                    v["risk_mae"],
                )
        if stage == "A" and (root / "B" / "analysis.json").exists():
            continue
        for item in rows:
            if not item["step"]:
                continue
            key = (
                ("+" if stage == "PLUS" else "")
                + item["arm"]
                + (" short" if item["comparison"] == "equal_scores" else "")
            )
            curves.setdefault(key, []).append(
                read(folder / item["path"] / "results.json")["curves"]
            )
    if all_rows:
        with (root / "comparison.csv").open("w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=list(dict.fromkeys(k for r in all_rows for k in r))
            )
            writer.writeheader()
            writer.writerows(all_rows)
        with (root / "paired.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "stage",
                    "panel",
                    "contrast_tv",
                    "paired_seeds",
                    "mean",
                    "sample_sd",
                    "paired_deltas",
                ]
            )
            for stage in ("C", "PLUS"):
                focus = [
                    v
                    for v in all_rows
                    if v["stage"] == stage or (stage == "C" and v["stage"] == "B")
                ]
                for panel in sorted({v["panel"] for v in focus}):
                    for comparator in ("entropy", "vargrad", "distill", "distill-short"):

                        def values(arm, focus=focus, panel=panel):
                            return {
                                v["seed"]: v["tv"]
                                for v in focus
                                if v["panel"] == panel and v["arm"] == arm
                            }

                        left, right = values("hellinger"), values(comparator)
                        if left and left.keys() == right.keys():
                            diffs = [left[s] - right[s] for s in sorted(left)]
                            writer.writerow(
                                [
                                    stage,
                                    panel,
                                    "hellinger - " + comparator,
                                    len(left),
                                    np.mean(diffs),
                                    np.std(diffs, ddof=1) if len(left) > 1 else "",
                                    json.dumps(diffs),
                                ]
                            )
        for j, (key, group) in enumerate(curves.items()):
            for metric, ax in zip(("tv", "risk_mae"), axs, strict=True):
                if metric in group[0][0]:
                    ax.plot(
                        [p["scores"] for p in group[0]],
                        np.mean([[p[metric] for p in series] for series in group], 0),
                        marker="o",
                        ms=3,
                        label=key,
                        color="C" + str(j % 10),
                        ls="--" if key.startswith("+") else "-",
                    )
        for title, ax in zip(("Development TV", "Risk MAE"), axs, strict=True):
            ax.set(title=title, xlabel="Training score presentations")
            ax.grid(alpha=0.16)
            ax.spines[["right", "top"]].set_visible(False)
        if curves:
            axs[1].legend(fontsize=7, ncol=2)
        fig.savefig(root / "curves.png", dpi=160)
    plt.close(fig)
    return bundle(root)


def main():
    app = argparse.ArgumentParser()
    app.add_argument("root", type=Path)
    app.add_argument("stage", choices=(*BUDGET, "D"))
    app.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    app.add_argument("--seconds", type=int)
    app.add_argument("--memory", type=int, default=10000)
    app.add_argument("--cache", type=Path)
    app.add_argument("--confirm")
    app.add_argument("--resume", action="store_true")
    app.add_argument("--freeze")
    a = app.parse_args()
    if a.stage == "D":
        for stage in BUDGET:
            folder = a.root / stage
            if (folder / "completed.json").exists():
                saved = read(folder / "plan.json")
                if len(read(folder / "completed.json")) == len(saved["jobs"]):
                    analyze(folder, saved, stage)
        summarize(a.root)
        return
    if a.freeze and (a.stage != "PLUS" or not re.fullmatch("[0-9a-f]{40}", a.freeze)):
        raise ValueError("invalid freeze")
    t = BUDGET[a.stage] if a.seconds is None else a.seconds
    info = describe(a.root, a.stage, a.dtype, t, a.memory, a.freeze)
    if a.confirm is None:
        print(json.dumps(info, indent=2))
        print("PI approval text for this exact plan: AUTHORIZE", a.stage, identity(info)[:16])
        return
    proto = a.root / "protocol.json" if a.stage == "PLUS" else None
    auth = authorize(
        a.root,
        a.cache,
        a.stage,
        a.dtype,
        t,
        a.memory,
        a.confirm,
        resume=a.resume,
        freeze=a.freeze,
        protocol=proto,
    )
    matrix = plan(a.stage, a.dtype, a.freeze)
    out = a.root / a.stage
    # A crash prior to publishing plan.json leaves at most a resource ledger and lock.
    campaign.execute(
        matrix,
        out,
        a.cache,
        resume=a.resume and (out / "plan.json").exists(),
        authorization=auth,
        protocol=proto,
    )
    if a.stage == "P":
        bundle(a.root)
        return
    analyze(out, matrix, a.stage)
    summarize(a.root)


if __name__ == "__main__":
    main()
