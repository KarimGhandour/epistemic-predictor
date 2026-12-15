"""CPU-only qualification of the actual pinned model before any GPU reservations."""

import argparse
import json
import resource
import time
from pathlib import Path

import torch

from . import benchmarks, hub
from .decoding import CausalDecoder, attach, reference
from .features import digest
from .panels import data_id, panels
from .storage import put, seeded
from .worlds import create_splits


def check(key, cache, *, opt_in=False, offline=False):
    if not opt_in:
        raise PermissionError("explicit CPU download and preflight opt-in required")
    torch.set_num_threads(2)
    seeded(714000)
    t0 = time.monotonic()
    tick = time.process_time()
    if not offline and not (cache / (key + ".json")).is_file():
        hub.fetch(key, cache)
    lm, tok, receipt = hub.load(key, cache)
    g = hub.grammar(tok)
    data = panels(create_splits(), encode=lambda text: hub.check_prompt(tok, g, text))
    splits = benchmarks.check_support(data, benchmarks.truth(data))
    base = attach(lm, layers=8)
    model = CausalDecoder(base, g).eval()
    rows = [x for panel in data.values() for x in panel]
    worst = max(rows, key=lambda x: len(x.observation))
    prompts = [worst.observation]
    with reference(model):
        initial = model.score(prompts, torch.arange(16)[None, :])[0]
    h, lq, lb = model.sample(prompts, 4, torch.Generator().manual_seed(952), 1.15, 0.1)
    aq, ab = model.score(prompts, h, 1.15, 0.1)
    if not torch.isfinite(initial).all() or abs(float(initial.exp().sum()) - 1) > 2e-5:
        raise ValueError("probability normalization")
    gap = max(
        float((v.detach() - w).abs().max())
        for v, w in ((aq, initial.gather(1, h)), (aq, lq), (ab, lb))
    )
    if not gap < 5e-5:
        raise ValueError("rollout / reference mismatch")
    (-aq.mean()).backward()
    active = [v for v in base.parameters() if v.requires_grad]
    if not all(v.grad is not None and v.grad.isfinite().all() for v in active):
        raise ValueError("unusable adapter gradients")
    if not any(torch.count_nonzero(v.grad) > 0 for v in active):
        raise ValueError("no adapter gradient")
    out = dict(
        status="cpu-preflight",
        model=key,
        snapshot_sha256=digest(cache / (key + ".json")),
        revision=receipt["revision"],
        params=receipt["parameters"],
        tokenizer=receipt["tokenizer"],
        data=data_id(data),
        cases={k: v["n"] for k, v in splits.items()},
        max_prompt_tokens=len(prompts[0]),
        normalization_error=abs(float(initial.exp().sum()) - 1),
        parity_max_abs=gap,
        trainable_qv=sum(v.numel() for v in active),
        steps=0,
        probe_rollouts=4,
        baseline_scores=16 * len(rows),
        wall_s=time.monotonic() - t0,
        cpu_s=time.process_time() - tick,
        peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    put(cache / (key + "-preflight.json"), out)
    return out


def check_receipt(key, cache, approval):
    path = cache / (key + "-preflight.json")
    if not path.is_file() or digest(path) != approval.get("cpu_preflight_sha256"):
        raise PermissionError("missing approved CPU compatibility receipt")
    record = json.loads(path.read_text())
    if (
        record.get("status") != "cpu-preflight"
        or record["model"] != key
        or record["revision"] != hub.PINS[key][1]
        or record["snapshot_sha256"] != digest(cache / (key + ".json"))
        or record["max_prompt_tokens"] > 128
        or not 0 <= record["parity_max_abs"] < 5e-5
        or not 0 <= record["normalization_error"] < 2e-5
    ):
        raise ValueError("stale or failed preflight")
    hub.inspect_files(key, cache)
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=hub.PINS)
    p.add_argument("cache", type=Path)
    p.add_argument("--opt-in", action="store_true")
    p.add_argument("--offline", action="store_true")
    a = p.parse_args()
    print(json.dumps(check(a.model, a.cache, opt_in=a.opt_in, offline=a.offline), indent=2))
    print("cpu_preflight_sha256", digest(a.cache / (a.model + "-preflight.json")))
