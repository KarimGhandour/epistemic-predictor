"""Conditional follow-up. Use precomputed frozen prefixes with a trainable last attention block."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import torch

from .attention import AttentionDecoder, data_from
from .cpu import archive
from .engine import Fit, Train
from .features import digest
from .panels import identity, panels
from .storage import put, seeded
from .worlds import create_splits


@lru_cache(maxsize=2)
def inputs(cache, kind):
    return data_from(cache, kind)


def fit(cache, work, job, resume=False):
    torch.set_num_threads(1)
    kind = job["kind"]
    pack, rec = inputs(cache, kind)
    data = panels(create_splits(), bundle=pack, augmented=job["steps"] > 10)
    if job["steps"] <= 10:
        data = {"train": data["train"], "dev": data["dev"]}
    args = Fit(**{k: v for k, v in job.items() if k != "kind"})
    seeded(args.seed)
    net = AttentionDecoder(pack)
    meta = dict(
        kind=kind,
        cache=rec["sha256"],
        revision=rec["revision"],
        adapter="final_QV",
        rank=8,
        source=digest(Path(__file__).with_name("attention.py")),
    )
    path = work / identity(job)
    trial = Train(net, data, args, meta, path)
    out = trial.run(resume=resume and (path / "active.json").exists())
    out.update(job=job)
    return out


def jobs(stage):
    if stage == "profile":
        for kind in ("pre", "random"):
            for arm in ("distill", "hellinger"):
                yield dict(kind=kind, arm=arm, lr=0.0015, steps=8, seed=711881)
    elif stage == "paired":
        for seed in range(711901, 711913):
            for kind in ("pre", "random"):
                for arm in ("distill", "risk", "hellinger", "entropy", "vargrad", "grpo"):
                    yield dict(kind=kind, arm=arm, lr=0.0015, steps=100, seed=seed)
                yield dict(kind=kind, arm="distill", lr=0.0015, steps=50, seed=seed)
    else:
        raise ValueError("unknown stage")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage")
    p.add_argument("cache", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    out = a.out / a.stage
    out.mkdir(parents=True, exist_ok=a.resume)
    if (out / "registry.json").exists():
        raise FileExistsError("already archived")
    plan = list(jobs(a.stage))
    put(out / "plan.json", plan)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures = [pool.submit(fit, a.cache, a.work, j, a.resume) for j in plan]
        records = []
        for j, f in enumerate(futures):
            r = f.result()
            print(
                j, r["job"], r["counters"]["train_s"], r["evaluation"]["dev"].get("tv"), flush=True
            )
            records.append(r)
    archive(out / "results.jsonl.gz", records)
    put(
        out / "registry.json",
        dict(
            ids=[r["run_id"] for r in records],
            sha256=digest(out / "results.jsonl.gz"),
            cpu_s=sum(r["resources"]["cpu_s"] for r in records),
            train_scores=sum(r["counters"]["scores"] for r in records),
            gpu_s=0.0,
        ),
    )


if __name__ == "__main__":
    main()
