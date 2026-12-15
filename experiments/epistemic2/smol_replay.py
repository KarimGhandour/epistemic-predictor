"""Opt-in CPU inference replay of CHECK_08's archived Hellinger adapter, with independent scoring.

Requires an exact RADAR-010 archive and the public SmolLM2 model. No restart or
training of the upstream model, no token argument and no GPU option.
"""

import argparse
import hashlib
import itertools
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import log_softmax

from . import hub
from .benchmarks import posterior_report
from .decoding import CausalDecoder, attach, reference
from .features import digest
from .permit import CpuLimit
from .reconcile import ADAPTER, PARTNER, RESULTS, cases, groups, membership, verified
from .storage import put, seeded


def backbone(lm):
    # Match upstream's name + native bytes order. The projection wrapper is also called base.
    h = hashlib.sha256()
    for name, p in sorted(lm.named_parameters()):
        if not p.requires_grad:
            h.update(name.encode())
            h.update(memoryview(p.detach().contiguous().view(torch.uint8).numpy()))
    return h.hexdigest()


@torch.no_grad()
def adapt(lm, state):
    names = {
        n.removesuffix(".left") + ".lora_A"
        if n.endswith(".left")
        else n.removesuffix(".right") + ".lora_B": p
        for n, p in lm.named_parameters()
        if p.requires_grad
    }
    if set(names) != set(state):
        raise ValueError("wrong adapter topology")
    for n, p in names.items():
        val = state[n]
        if val.shape != p.shape or val.dtype != p.dtype or not torch.isfinite(val).all():
            raise ValueError("wrong adapter shape or values")
    for n, p in names.items():
        p.copy_(state[n])


@torch.no_grad()
def predict(model, prompts, guard):
    rows = []
    for x in prompts:
        guard.check()
        raw = model.score([x], torch.arange(16)[None, :])[0].double().numpy()[0]
        if not np.isfinite(raw).all() or abs(np.exp(raw).sum() - 1) > 2e-5:
            raise ValueError("unnormalized terminal table")
        rows.append(raw)
    return log_softmax(np.stack(rows), axis=1)


def panel_metrics(worlds, lq, archived, matched=None):
    ids = [o.world_id for o in worlds]
    if matched is not None and list(matched) != ids:
        raise ValueError("training equivalence order")
    lp = np.log(np.stack([o.p_star for o in worlds]))
    results = posterior_report(lp, lq)
    p = np.exp(lp)
    q = np.exp(lq)
    errors = [
        abs(results[a] - archived[b])
        for a, b in [
            ("tv", "tv_mean"),
            ("fkl", "forward_kl_mean"),
            ("risk_mae", "risk_mae"),
            ("rare_mae", "rare_mode_mae"),
        ]
    ]
    if matched is not None:
        split = groups(np.array([bool(matched[o]) for o in ids]))
        results["by_equivalence"] = {
            key: posterior_report(lp[m], lq[m]) for key, m in split.items() if m.sum() > 1
        }
        raw = archived["rows"]
        if [r["world_id"] for r in raw] != ids:
            raise ValueError("archived ID order")
        for name, x in (
            ("tv", 0.5 * abs(p - q).sum(1)),
            ("forward_kl", (p * (lp - lq)).sum(1)),
            ("pred_risk", q[:, 10:].sum(1)),
            ("true_risk", p[:, 10:].sum(1)),
        ):
            errors.append(float(abs(x - np.array([a[name] for a in raw])).max()))
    return dict(ids=ids, logq=lq.tolist(), metrics=results, max_archive_abs_error=max(errors))


def replay(cache, root, out, *, opt_in=False, offline=False):
    if not opt_in:
        raise PermissionError("explicit CPU verification opt-in required")
    if out.exists():
        raise FileExistsError("use a new destination for this verification")
    guard = CpuLimit(900)
    clock, tick = time.monotonic(), time.process_time()
    torch.set_num_threads(2)
    seeded(20261008)
    verified(root)
    worlds = cases(root)
    twins = membership(worlds)
    files = root / RESULTS
    published = json.loads((files / "pretrained_smollm2_results.json").read_text())["R10_CHECK_08"]
    if (published["model_id"], published["model_hf_sha"]) != hub.PINS["smol"][:2]:
        raise ValueError("partner and runner revisions differ")
    if not offline and not (cache / "smol.json").exists():
        hub.fetch("smol", cache)
    guard.check()
    lm, tok, rec = hub.load("smol", cache)
    attach(lm, layers=8)
    sha = backbone(lm)
    audited = published["reference_policy_qualification"]
    if sha != audited["backbone_sha256_before"] or sha != audited["backbone_sha256_after"]:
        raise ValueError("backbone differs from partner fingerprint, preserve cache for review")
    grammar = hub.grammar(tok)
    if [tok.decode(list(row)).strip() for row in itertools.product(*grammar.slots)] != published[
        "grammar_labels"
    ]:
        raise ValueError("different language labels")
    model = CausalDecoder(lm, grammar).eval()
    # Use the same automatic BOS policy as the original tokenizer call.
    panels = {}
    for k, rows in worlds.items():
        if k == "train":
            continue
        panels[k] = []
        for row in rows:
            hub.check_prompt(tok, grammar, row.prompt_text)
            panels[k].append(tuple(tok(row.prompt_text)["input_ids"]))
    saved = torch.load(files / ADAPTER, map_location="cpu", weights_only=True)
    if saved["step"] != 28 or saved["meta"]["arm"] != "devgrad_hellinger":
        raise ValueError("unexpected run")
    runs = {}
    for arm in ("frozen", "devgrad_hellinger"):
        if arm != "frozen":
            adapt(lm, saved["lora_state"])
        obs = published["arms"][arm]
        runs[arm] = {}
        for k, prompts in panels.items():
            ref = (
                {**obs["final_eval"], "rows": obs["per_context_final"]}
                if k == "numerical"
                else obs["final_" + k + "_eval"]
            )
            lq = predict(model, prompts, guard)
            runs[arm][k] = panel_metrics(worlds[k], lq, ref, twins[k] if k == "numerical" else None)
    with reference(model):
        off = predict(model, panels["numerical"], guard)
    ref_gap = float(abs(off - runs["frozen"]["numerical"]["logq"]).max())
    error = max(r["max_archive_abs_error"] for panels_ in runs.values() for r in panels_.values())
    accepted = error <= 0.0001 and ref_gap <= 1e-7 and sha == backbone(lm)
    report = dict(
        status="CPU inference replay only",
        pass_checks=accepted,
        partner=PARTNER,
        model=rec,
        adapter_sha256=digest(files / ADAPTER),
        backbone_sha256=sha,
        runs=runs,
        threads=torch.get_num_threads(),
        membership=twins,
        disabled_adapter_logp_max_abs=ref_gap,
        max_archive_abs=error,
        wall_seconds=time.monotonic() - clock,
        cpu_seconds=time.process_time() - tick,
        rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    put(out, report)
    if not accepted:
        raise ValueError("archive parity tolerance failed, see saved diagnostics")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--partner", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--opt-in", action="store_true")
    p.add_argument("--offline", action="store_true")
    a = p.parse_args()
    result = replay(a.cache, a.partner, a.out, opt_in=a.opt_in, offline=a.offline)
    print(json.dumps(result["runs"]["devgrad_hellinger"]["numerical"]["metrics"], indent=2))
