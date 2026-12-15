"""Public input panels and disjoint exact evaluation. No training labels in Input."""

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np
import torch
from scipy.special import logsumexp, xlogy

from .decoding import reference
from .features import STYLES
from .worlds import Case, masks, render, score


def identity(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


@dataclass(frozen=True)
class Input:
    case: Case
    observation: tuple | int
    style: str


def panels(splits, style="plain", *, bundle=None, encode=None, augmented=True):
    """All alternate verbalizations refer back to their original scientific group."""
    if (bundle is None) == (encode is None):
        raise ValueError("supply a feature cache or a tokenizer")
    if style not in STYLES[:2]:
        raise ValueError("development style")
    cache = {str(k): i for i, k in enumerate(bundle["keys"])} if bundle is not None else {}

    def build(cs, s):
        def convert(c):
            return cache[c.key + "-" + s] if cache else tuple(encode(render(c, s)))

        return [Input(c, convert(c), s) for c in cs]

    data = {k: build(cs, style) for k, cs in splits.items()}
    if augmented:
        for st in STYLES:
            if st != style:
                data["dev_" + st] = build(splits["dev"], st)
    obs = [o.observation for rows in data.values() for o in rows]
    if len(set(obs)) != len(obs):
        raise ValueError("token collisions")
    return data


def data_id(data):
    return identity({k: [asdict(x) for x in rows] for k, rows in data.items()})


def posterior_metrics(log_joint, logq, rare, risk):
    """Stable forward KL. NLL is target expectation of minus log q in nats."""
    p = log_joint - logsumexp(log_joint, axis=-1, keepdims=True)
    y = np.exp(p)
    q = np.exp(logq)
    norm_error = float(np.max(np.abs(1 - q.sum(1))))
    if not (norm_error < 2e-5 and np.isfinite(logq).all() and np.isfinite(y).all()):
        raise FloatingPointError("invalid terminal law")
    # Correct roundoff only after verifying normalization.
    logq = logq - logsumexp(logq, axis=-1, keepdims=True)
    q = np.exp(logq)
    nll = -(y * logq).sum(1)
    kl = nll + xlogy(y, y).sum(1)
    mr = y[:, rare].sum(1)
    qr = q[:, rare].sum(1)
    diff = np.abs(mr - qr)
    return dict(
        tv=0.5 * np.abs(y - q).sum(1),
        fkl=kl,
        nll=nll,
        rare_target=mr,
        rare_q=qr,
        rare_mae=diff,
        rare_relative=diff / mr,
        risk_target=y[:, risk].sum(1),
        risk_q=q[:, risk].sum(1),
        norm_error=norm_error,
    )


@torch.no_grad()
def evaluate(model, rows, arm, batch=8, chunk=64, raw=False, check=lambda: None):
    if not rows:
        raise ValueError("empty evaluation")
    case = rows[0].case
    if case.size > 4096:
        raise ValueError("use collapsed evaluation above tier 2")
    h = np.arange(case.size)
    rare, risk = masks(case, h)
    if not rare.any() or not risk.any():
        raise ValueError("empty adverse mask")
    device = next(model.parameters()).device
    estimates = []
    details = []
    for i in range(0, len(rows), batch):
        group = rows[i : i + batch]
        ctx = [x.observation for x in group]
        target = np.stack([np.stack(score(o.case, h)) for o in group])

        def dense(ctx=ctx):
            result = []
            for j in range(0, case.size, chunk):
                check()
                cand = torch.arange(j, min(j + chunk, case.size), device=device).expand(
                    len(ctx), -1
                )
                result.append(model.score(ctx, cand)[0].double().cpu().numpy())
            return np.concatenate(result, axis=1)

        if arm == "rtb":
            with reference(model):
                target[:, 0] = dense()
        joint = target.sum(1)
        lp = joint - logsumexp(joint, axis=1, keepdims=True)
        if arm == "risk":
            logits = model.risk(ctx)
            if not logits.isfinite().all():
                raise FloatingPointError("scalar risk")
            qr = logits.double().sigmoid().cpu().numpy()
            stats = {"risk_q": qr, "risk_target": np.exp(lp)[:, risk].sum(1)}
            logq = None
        else:
            logq = dense()
            stats = posterior_metrics(joint, logq, rare, risk)
        stats["risk_mae"] = np.abs(stats["risk_target"] - stats["risk_q"])
        stats["risk_squared"] = np.square(stats["risk_mae"])
        estimates.append((len(ctx), stats))
        if raw:
            for j, o in enumerate(group):
                entry = {
                    "key": o.case.key,
                    "style": o.style,
                    "risk": float(stats["risk_q"][j]),
                    "truth": float(stats["risk_target"][j]),
                }
                if logq is not None:
                    entry["logq"] = logq[j].tolist()
                    if arm == "rtb":
                        entry["logp_reference"] = lp[j].tolist()
                details.append(entry)
    agg = {
        k: float(sum(n * np.mean(s[k]) for n, s in estimates) / len(rows)) for k in estimates[0][1]
    }
    if "norm_error" in agg:
        agg["norm_error"] = float(max(s["norm_error"] for _, s in estimates))
    agg.update(n=len(rows), offline_scores=len(rows) * case.size)
    if raw:
        agg["rows"] = details
    return agg
