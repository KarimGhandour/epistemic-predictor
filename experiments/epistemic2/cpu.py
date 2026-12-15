"""Reproducible local development batches. All weights and scratch states stay external."""

import argparse
import gzip
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .engine import Fit, Train
from .features import GPT, FeatureDecoder, digest, read_cache
from .panels import identity, panels
from .storage import atomic, put, seeded
from .symbolic import Symbolic, tables
from .worlds import create_splits

PILOT_SEEDS = range(710301, 710304)
RATES = (0.0015, 0.004, 0.01)


def pilot():
    for kind, arm, lr, seed in itertools.product(
        ("pre", "random", "numeric"), ("distill", "hellinger", "risk"), RATES, PILOT_SEEDS
    ):
        yield dict(kind=kind, arm=arm, lr=lr, seed=seed)


def select(records):
    result = {}
    for family, members in [("gpt", ("pre", "random")), ("symbolic", ("numeric",))]:
        result[family] = {}
        for arm in ("distill", "risk", "hellinger"):
            key = "risk_mae" if arm == "risk" else "tv"
            profile = {}
            for lr in RATES:
                values = [
                    r["evaluation"]["dev"][key]
                    for r in records
                    if r["job"]["lr"] == lr
                    and r["job"]["arm"] == arm
                    and r["job"]["kind"] in members
                ]
                if len(values) != len(members) * len(PILOT_SEEDS):
                    raise ValueError("incomplete pilot")
                profile[str(lr)] = {
                    "mean": float(np.mean(values)),
                    "sd": float(np.std(values, ddof=1)),
                }
            result[family][arm] = dict(
                lr=float(min(profile, key=lambda v: profile[v]["mean"])), scores=profile
            )
    return result


@lru_cache(maxsize=10)
def dataset(kind, cache, k, style, augmented):
    splits = create_splits(blocks=k)
    if kind == "numeric":
        return tables(splits), None, dict(kind=kind, width=48, k=k)
    if k or kind not in ("pre", "random", "pre-zero", "random-zero"):
        raise ValueError("unsupported encoding")
    path = cache / (kind.split("-")[0] + ".npz")
    pack = read_cache(path, splits)
    if pack["random"] != kind.startswith("random"):
        raise ValueError("pretraining identity")
    info = dict(
        kind=kind, cache=digest(path), revision=GPT, backbone=116534784, adapter="lm_head", rank=8
    )
    return panels(splits, style, bundle=pack, augmented=augmented), pack, info


def run_job(job, stage, cache, work, resume=False):
    torch.set_num_threads(1)
    conf = job.copy()
    kind = conf.pop("kind")
    k = conf.pop("panels", 0)
    style = conf.pop("style", "plain")
    tag = conf.pop("tag", kind)
    data, pack, info = dataset(kind, cache, k, style, stage != "pilot")
    if stage == "pilot":
        data = {k: data[k] for k in ("train", "dev")}
    fit = Fit(**conf)
    seeded(fit.seed)
    model = Symbolic(k) if kind == "numeric" else FeatureDecoder(pack, 8, kind.endswith("-zero"))
    path = work / stage / identity(job)
    run = Train(model, data, fit, {**info, "tag": tag}, path)
    prior = (path / "active.json").exists()
    if prior and resume and (path / "results.json").is_file():
        r = json.loads((path / "results.json").read_text())
        if r["run_id"] != run.id:
            raise ValueError("stale result")
    else:
        r = run.run(resume=resume and prior)
    r.update(job=job)
    # The grammar and model ID are also explicit in each run's metadata.
    if identity(r["metadata"]) != r["run_id"]:
        raise ValueError("metadata mismatch")
    return r


def archive(path, records):
    content = "".join(
        json.dumps(r, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
        for r in records
    )
    atomic(path, lambda f: f.write(gzip.compress(content.encode(), compresslevel=5, mtime=0)))


def read(path):
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def batch(jobs, stage, cache, work, out, workers=1, resume=False):
    if len(set(map(identity, jobs))) != len(jobs) or not jobs:
        raise ValueError("invalid job list")
    if (out / "registry.json").exists():
        raise FileExistsError("published registry already exists")
    out.mkdir(parents=True, exist_ok=True)
    plan = dict(stage=stage, jobs=jobs)
    if (out / "plan.json").exists():
        if json.loads((out / "plan.json").read_text()) != plan:
            raise ValueError("plan changed")
    else:
        put(out / "plan.json", plan)
    start = time.monotonic()
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_job, j, stage, cache, work, resume) for j in jobs]
        for i, future in enumerate(futures):
            rows.append(future.result())
            if (i + 1) % 10 == 0 or i == 0:
                print(stage, i + 1, len(jobs), round(time.monotonic() - start, 2), flush=True)
    if len({r["run_id"] for r in rows}) != len(rows):
        raise ValueError("experiment collision")
    shards = []
    for i in range(0, len(rows), 64):
        name = f"runs-{i // 64:02}.jsonl.gz"
        archive(out / name, rows[i : i + 64])
        shards.append(dict(filename=name, sha256=digest(out / name)))
    ledger = dict(
        stage=stage,
        workers=workers,
        elapsed_s=time.monotonic() - start,
        runs=len(rows),
        cpu_s=sum(r["resources"]["cpu_s"] for r in rows),
        largest_process_rss_MiB=max(r["resources"]["peak_rss_MiB"] for r in rows),
        gpu_wall_s=0.0,
        training_queries=sum(r["counters"]["scores"] for r in rows),
        offline_scores=sum(r["counters"]["offline_scores"] for r in rows),
        shards=shards,
        ids=[r["run_id"] for r in rows],
        plan_sha256=digest(out / "plan.json"),
    )
    if stage == "pilot":
        put(out / "rates.json", select(rows))
    put(out / "registry.json", ledger)
    print({k: v for k, v in ledger.items() if k not in ("ids", "shards")}, flush=True)


def results(path):
    ledger = json.loads((path / "registry.json").read_text())
    if digest(path / "plan.json") != ledger["plan_sha256"]:
        raise ValueError("plan digest")
    records = []
    for shard in ledger["shards"]:
        p = path / shard["filename"]
        if digest(p) != shard["sha256"]:
            raise ValueError("archive digest")
        records.extend(read(p))
    if [r["run_id"] for r in records] != ledger["ids"] or len(records) != ledger["runs"]:
        raise ValueError("missing result")
    return records


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["pilot", "paired", "scale", "extend"])
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path("results/EPISTEMIC2-LH001/development"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.stage == "pilot":
        jobs = list(pilot())
    else:
        from .design import matrix

        jobs = matrix(args.stage, json.loads((args.root / "pilot/rates.json").read_text()))
    batch(
        jobs, args.stage, args.cache, args.work, args.root / args.stage, args.workers, args.resume
    )


if __name__ == "__main__":
    main()
