"""Offline controls for the launcher. These labels never enter the rollout stream."""

import time

import numpy as np
import torch
from scipy.special import log_softmax

from .attention import AttentionDecoder
from .decoding import CausalDecoder, reference
from .diagnostic import LAMBDA, reassignment, ridge
from .panels import data_id, identity
from .rebuild import clearance, fixed_controls, scalar_joint
from .symbolic import numeric


def truth(data):
    return {
        k: log_softmax(np.stack([scalar_joint(o.case) for o in rows]), axis=1)
        for k, rows in data.items()
    }


def check_support(data, lp):
    """Check both public inputs and exact target equivalences. Keep renderings paired."""

    def labels(a):
        return [tuple(x) for x in np.exp(a).round(12)]

    train_targets = set(labels(lp["train"]))
    train_observations = {x.observation for x in data["train"]}
    audit = {}
    for k, values in lp.items():
        rows = data[k]
        targets = labels(values)
        if k.startswith("dev_") and [x.case for x in rows] != [x.case for x in data["dev"]]:
            raise ValueError("unpaired rendering")
        public = [x.observation for x in rows]
        if len(set(public)) != len(rows) or (
            k != "train" and train_observations.intersection(public)
        ):
            raise ValueError("prompt collisions")
        matches = [rows[i].case.key for i, v in enumerate(targets) if v in train_targets]
        if len(set(targets)) != len(rows) or (k != "train" and matches):
            raise ValueError("target equivalence requires a different split")
        audit[k] = dict(
            n=len(rows),
            distinct=len(set(targets)),
            match_train=matches if k != "train" else None,
            order=[o.case.key for o in rows],
        )
    return audit


def loss_report(lp, q):
    """Each row is a scientific context, not a sampled hypothesis."""
    expected = np.exp(lp)
    r = expected[:, 10:].sum(1)
    return dict(
        risk_mae=float(abs(r - q).mean()),
        clearance=clearance(r, q),
        risk_reassignment_gain=float(
            abs(r[:, None] - q[None, :])[~np.eye(len(q), dtype=bool)].mean() - abs(r - q).mean()
        ),
    )


def posterior_report(lp, lq):
    if not np.isfinite(lq).all() or np.max(abs(np.exp(lq).sum(1) - 1)) > 2e-5:
        raise FloatingPointError("invalid measure")
    lq = log_softmax(lq, axis=1)
    out = reassignment(lp, lq)
    p = np.exp(lp)
    q = np.exp(lq)
    out.update(
        n=len(q),
        nll=float(-(p * lq).sum(1).mean()),
        rare_mae=float(abs(q[:, 12:].sum(1) - p[:, 12:].sum(1)).mean()),
        reassigned_tv=out["tv"] + out["gain_tv"],
        **loss_report(lp, q[:, 10:].sum(1)),
    )
    return out


def probe(x, lp):
    # Each distinct training case has one rendering. Select on training folds only.
    train = x["train"].astype(np.float64)
    b = lp["train"] - lp["train"].mean(1, keepdims=True)
    folds = np.random.default_rng(714122).permutation(len(b)) % 4
    values = []
    for reg in LAMBDA:
        errors = []
        for k in range(4):
            pred = ridge(train[folds != k], b[folds != k], train[folds == k], reg)
            errors.append(
                float(0.5 * abs(np.exp(pred) - np.exp(lp["train"][folds == k])).sum(1).mean())
            )
        values.append(float(np.mean(errors)))
    use = LAMBDA[np.argmin(values)]
    out = {}
    for k, features in x.items():
        if k == "train":
            continue
        lq = ridge(train, b, features, use)
        out[k] = dict(**posterior_report(lp[k], lq), logq=lq.tolist())
    return dict(reg=use, cv_tv=values, reg_grid=LAMBDA, train_folds=folds.tolist(), panels=out)


@torch.no_grad()
def frozen_features(model, data, guard):
    device = next(model.parameters()).device
    features = {}
    with reference(model):
        for k, rows in data.items():
            blocks = []
            for i in range(0, len(rows), 4):
                guard.check()
                contexts = [o.observation for o in rows[i : i + 4]]
                if isinstance(model, CausalDecoder):
                    prefix = torch.empty(len(contexts), 1, 0, dtype=torch.long, device=device)
                    z = model.hidden(contexts, prefix)[:, 0, 0]
                elif isinstance(model, AttentionDecoder):
                    z = model.hidden(contexts, 1)[:, 0]
                else:
                    raise TypeError("unsupported prompt representation")
                blocks.append(z.double().cpu().numpy())
            features[k] = np.concatenate(blocks)
    return features


def controls(model, data, guard, plan):
    t = time.monotonic()
    lp = truth(data)
    splits = check_support(data, lp)
    exact_s = time.monotonic() - t
    fields = {k: np.array([numeric(o.case) for o in rows]) for k, rows in data.items()}
    constants = fixed_controls(np.exp(lp["train"]), {k: v for k, v in lp.items() if k != "train"})
    symbolic = probe(fields, lp)
    start = time.monotonic()
    representation = probe(frozen_features(model, data, guard), lp)
    return dict(
        plan=identity(plan),
        data=data_id(data),
        splits=splits,
        reference="exact scalar enumeration, TV zero by definition",
        pooled_train_scores=16 * len(data["train"]),
        audit_scores=16 * sum(len(rows) for k, rows in data.items() if k != "train"),
        constant=constants,
        numeric=symbolic,
        frozen_probe=representation,
        timing=dict(
            reference_s=exact_s,
            reference_includes_audit=True,
            frozen_probe_s=time.monotonic() - start,
            wall_s=time.monotonic() - t,
        ),
    )


def evidence(report, data, lp):
    """Check final labels, retained disjointness, identities and per-arm target before comparison."""
    if report["metadata"]["data"] != data_id(data):
        raise ValueError("data drift")
    relative = report["metadata"]["target"] == "reference_times_likelihood"
    out = {}
    for k, block in report["evaluation"].items():
        rows = block["rows"]
        if [(x["key"], x["style"]) for x in rows] != [(x.case.key, x.style) for x in data[k]]:
            raise ValueError("case/key order")
        truth_k = np.stack([x["logp_reference"] for x in rows]) if relative else lp[k]
        p = np.exp(truth_k)
        np.testing.assert_allclose(p[:, 10:].sum(1), [x["truth"] for x in rows], rtol=0, atol=1e-10)
        if "logq" in rows[0]:
            fields = posterior_report(truth_k, np.stack([x["logq"] for x in rows]))
            if abs(fields["tv"] - block["tv"]) > 1e-10:
                raise ValueError("TV reconstruction")
        else:
            fields = loss_report(truth_k, np.array([x["risk"] for x in rows]))
        if abs(fields["risk_mae"] - block["risk_mae"]) > 1e-10:
            raise ValueError("risk reconstruction")
        out[k] = fields
    return out
