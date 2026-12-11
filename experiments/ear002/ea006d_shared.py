"""Shared setup, artifact helpers and paired estimates for EA-006D."""

import itertools
import json
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from epistemic.action.evaluation import holm_bonferroni_adjust
from epistemic.ear001.state_manager import atomic_write_json
from experiments.ear002.run_ea005c import fingerprint

CONFIG = Path("configs/ear002_ea006d.yaml")
ROOT = Path("results/EAR-002/ea006d")
WORK = Path("/workspace/scratch/ea006d-checkpoints")


def config(path=CONFIG):
    return yaml.safe_load(Path(path).read_text())


def stage_record(out, cfg, study, stage, details=None):
    if stage == "prospective" and "freeze" not in cfg:
        raise ValueError("prospective evaluation requires the declared comparison freeze")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "protocol.json"
    spec = {"study": study, "stage": stage, "configuration": cfg, "details": details}
    digest = fingerprint(spec)
    if path.exists():
        if json.loads(path.read_text())["sha256"] != digest:
            raise ValueError(f"protocol differs from the existing result directory {out}")
    else:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        atomic_write_json(path, {**spec, "sha256": digest, "implementation_revision": revision})
    return digest


def replicate_seeds(block, replicate, offset):
    """Fixed suffix ranges within disjoint stage and study blocks."""
    return block["data"]+offset+replicate*37, block["init"]+offset+replicate*41


@lru_cache(maxsize=8)
def bootstrap_weights(fits, episodes, draws, seed):
    rng = np.random.default_rng(seed)
    return (rng.multinomial(fits, np.full(fits, 1/fits), size=draws),
            rng.multinomial(episodes, np.full(episodes, 1/episodes), size=draws))


def estimate_difference(diffs, statistics):
    diffs = np.asarray(diffs, dtype=float)
    mean_by_seed = diffs.mean(axis=1)
    signs = np.array(list(itertools.product((-1, 1), repeat=len(mean_by_seed))))
    p = np.mean(np.abs(signs @ mean_by_seed) >= abs(mean_by_seed.sum()) - 1e-12)
    fits, episodes = diffs.shape
    wt, we = bootstrap_weights(fits, episodes, statistics["draws"], statistics["seed"])
    sampled = np.sum((wt @ diffs)*we, axis=-1)/(fits*episodes)
    return {"effect": float(diffs.mean()), "ci95": np.quantile(sampled, [.025, .975]).tolist(),
            "sign_flip_p": float(p), "paired_fit_effects": mean_by_seed.tolist(),
            "fits": diffs.shape[0], "episode_clusters": diffs.shape[1]}


def adjust_family(contrasts):
    p = holm_bonferroni_adjust([item["sign_flip_p"] for item in contrasts.values()])
    return {name: {**item, "holm_p": float(adjusted)} for (name, item), adjusted in zip(contrasts.items(), p, strict=True)}


def stage_cpu(records):
    return {"cpu_seconds": sum(r["cpu_seconds"] for r in records), "wall_seconds": sum(r["wall_seconds"] for r in records),
            "peak_rss_mib": max(r["peak_rss_mib"] for r in records)}
