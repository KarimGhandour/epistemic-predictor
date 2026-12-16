"""No optimizer. Recreate the first profile draw and compare execution paths."""

import copy
import time
from contextlib import nullcontext

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .decoding import CausalDecoder, PrefixDecoder, gather
from .storage import Streams, put, tensor_hash


def differences(grammar, ids, sampled, rescored, start, end):
    digits = grammar.unpack(ids)
    report = {"terminal": ids.tolist(), "digits": digits.tolist()}
    for i, name in enumerate(("target", "behavior")):
        left, right, gaps = [], [], []
        for j, (a, b) in enumerate(zip(sampled, rescored, strict=True)):
            left.append(gather(a[i], digits[..., j]))
            right.append(gather(b[i], digits[..., j]))
            gaps.append((a[i] - b[i]).abs().amax())
        before, after = torch.stack(left, -1), torch.stack(right, -1)
        delta = start[i].detach() - end[i].detach()
        report[name] = dict(
            sampled_token=before.tolist(),
            rescored_token=after.tolist(),
            max_selected_by_slot=(before - after).abs().amax((0, 1)).tolist(),
            max_all_by_slot=torch.stack(gaps).tolist(),
            sampled=start[i].tolist(),
            rescored=end[i].detach().tolist(),
            trajectory_delta=delta.tolist(),
            max_abs=delta.abs().max().item(),
        )
    return report


def compare(model, ctx, cfg, check):
    device = next(model.parameters()).device
    sample, score = [], []
    gen = Streams(cfg.seed, device).sampling
    h, *before = model.sample(ctx, cfg.group, gen, cfg.temp, cfg.eps, trace=sample)
    check()
    after = model.score(ctx, h, cfg.temp, cfg.eps, trace=score)
    result = differences(model.grammar, h, sample, score, before, after)
    with torch.no_grad():
        ids = torch.arange(model.grammar.size, device=device).expand(len(ctx), -1)
        dense = model.score(ctx, ids, cfg.temp, cfg.eps)
        result["normalization_error"] = max(
            (q.double().exp().sum(-1) - 1).abs().max().item() for q in dense
        )
        result["dense_logq"] = dense[0].tolist()
        result["dense_gap"] = max(
            (q.gather(1, h) - v.detach()).abs().max().item()
            for q, v in zip(dense, after, strict=True)
        )
    if isinstance(model, PrefixDecoder):
        # Exercise the complete adapter graph without simulator queries or an update.
        params = [p for p in model.lm.parameters() if p.requires_grad]
        grads = torch.autograd.grad(-after[0].mean(), params)
        result["gradient_norm"] = torch.cat([g.flatten() for g in grads]).double().norm().item()
    check()
    return result


def qualify(model, data, cfg, check, path, revision):
    if not isinstance(model, PrefixDecoder) or cfg.seed != 715101 or cfg.arm != "hellinger":
        raise ValueError("expected A Hellinger initialization")
    start = time.monotonic()
    device = next(model.parameters()).device
    idx = (
        Streams(cfg.seed, device)
        .context.choice(len(data["train"]), cfg.batch, replace=False)
        .tolist()
    )
    rows = [data["train"][i] for i in idx]
    ctx = [r.observation for r in rows]
    fingerprint = tensor_hash(model.named_parameters())
    record = dict(
        revision=revision,
        seed=cfg.seed,
        indices=idx,
        keys=[r.case.key for r in rows],
        token_ids=ctx,
        lengths=list(map(len, ctx)),
        group=cfg.group,
        temperature=cfg.temp,
        epsilon=cfg.eps,
        attention=model.lm.config._attn_implementation,
        weights=fingerprint,
        dtype=str(model.lm.lm_head.weight.dtype),
        updates=0,
        torch=str(torch.__version__),
        device=str(device),
        hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        diagnostic_draws=5 * cfg.batch * cfg.group,
        simulator_queries=0,
        decision_positions=[[len(c) - 1 + i for i in range(3)] for c in ctx],
        passed=False,
    )
    if any(m.training for m in model.lm.modules()):
        raise ValueError("dropout must be disabled")
    legacy = CausalDecoder(model.lm, model.grammar).eval()
    for key, decoder, backend in [
        ("legacy", legacy, nullcontext()),
        ("legacy_math", legacy, sdpa_kernel(SDPBackend.MATH)),
        ("prefix", model, nullcontext()),
    ]:
        with backend:
            record[key] = compare(decoder, ctx, cfg, check)
        put(path, record)
        print(
            key,
            "max target / behavior gap",
            *[record[key][k]["max_abs"] for k in ("target", "behavior")],
            flush=True,
        )
    # Match weights exactly, including any quantization on loading. Only arithmetic changes.
    fp = copy.deepcopy(legacy).float()
    with sdpa_kernel(SDPBackend.MATH):
        record["legacy_fp32_math"] = compare(fp, ctx, cfg, check)
        record["prefix_fp32_math"] = compare(
            PrefixDecoder(fp.lm, fp.grammar).eval(), ctx, cfg, check
        )
    record["max_fp32_dense_difference"] = float(
        (
            torch.tensor(record["legacy_fp32_math"]["dense_logq"])
            - torch.tensor(record["prefix_fp32_math"]["dense_logq"])
        )
        .abs()
        .max()
    )
    # Compare every prefix via the same 16 ordered leaves even if two policies
    # drew different digits using identical random numbers.
    record["dense_contrasts"] = {}
    for a, b in [
        ("legacy", "legacy_math"),
        ("legacy_math", "prefix"),
        ("legacy_math", "legacy_fp32_math"),
        ("prefix", "prefix_fp32_math"),
    ]:
        delta = torch.tensor(record[a]["dense_logq"]) - torch.tensor(record[b]["dense_logq"])
        record["dense_contrasts"][a + " minus " + b] = dict(
            max_abs=delta.abs().max().item(), per_terminal=delta.tolist()
        )
    record["weights_intact"] = fingerprint == tensor_hash(model.named_parameters())
    record["wall_s"] = time.monotonic() - start

    def valid(v):
        return (
            v["normalization_error"] < 2e-5
            and v["dense_gap"] <= 5e-5
            and 0 < v["gradient_norm"] < float("inf")
            and all(
                max(v[k]["max_all_by_slot"] + [v[k]["max_abs"]]) <= 5e-5
                for k in ("target", "behavior")
            )
        )

    record["passed"] = (
        record["weights_intact"]
        and record["max_fp32_dense_difference"] <= 5e-5
        and all(valid(record[key]) for key in ("prefix", "prefix_fp32_math"))
    )
    put(path, record)
    print(
        "Parity",
        record["passed"],
        "FP32 dense cross-path gap",
        record["max_fp32_dense_difference"],
        path,
        flush=True,
    )
    if not record["passed"]:
        raise FloatingPointError("prefix qualification failed")
    return record
