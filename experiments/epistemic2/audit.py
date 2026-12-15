"""Numerical qualification. Optional partner pack stays external to this project."""

import argparse
import hashlib
import importlib
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax

from .objectives import deviation, iid_importance, loss

R10 = "b46d88c55acc46e1b5afc6810fa47e2a80e61f7c"
PACKAGE = "radar010_epistemic2"


def import_partner(path):
    """Import original read-only modules after byte verification, outside this repository."""
    import experiments

    root = Path(path).resolve()
    manifest = json.loads(Path(__file__).with_name("partner.json").read_text())
    if root.name != PACKAGE or not root.is_dir():
        raise ValueError("supply .../experiments/radar010_epistemic2")
    for name, digest in manifest.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError("partner snapshot differs: " + name)
    if str(root.parent) not in experiments.__path__:
        experiments.__path__.append(str(root.parent))

    def read(name):
        key = f"experiments.{PACKAGE}.{name}"
        if key in sys.modules and Path(sys.modules[key].__file__).resolve() != root / (
            name + ".py"
        ):
            raise ValueError("another radar package was already imported")
        mod = importlib.import_module(key)
        if Path(mod.__file__).resolve() != root / (name + ".py"):
            raise ValueError("partner path mismatch")
        return mod

    return read


def maxabs(x):
    return float(x.detach().abs().max())


def gradients(partner=None):
    """Integrate every ordered group, treating the sampling law as stop-gradient."""
    target = torch.tensor([0.12, 0.18, 0.70], dtype=torch.float64)
    q = torch.tensor([0.55, 0.35, 0.10], dtype=torch.float64)
    b = torch.tensor([0.88, 0.11, 0.01], dtype=torch.float64)
    z = q.log().requires_grad_()
    logq = z.log_softmax(0)
    log_r = target.log() + 3.5
    # Closed-form gradients w.r.t. logits, independently of any surrogate.
    rev = q * (q.log() - target.log() - (q @ (q.log() - target.log())))
    fwd = q - target
    mid = (q * target).sqrt()
    hell = 2 * (q - mid / mid.sum())
    expected = {
        "entropy": rev,
        "vargrad": rev,
        "forward": fwd,
        "hellinger": hell,
        "is": rev,
        "offpolicy_sn": rev,
        "reference_sn": rev,
    }

    def grad(v):
        return torch.autograd.grad(v, z, retain_graph=True)[0]

    rows = {}
    for g in (2, 4, 8):
        indices = torch.tensor(list(itertools.product(range(3), repeat=g)))
        ell = logq[indices]
        joint = log_r[indices]
        wt, other = q[indices].prod(1), b[indices].prod(1)
        row = {}
        for mode in ("vargrad", "entropy", "hellinger", "forward", "is", "offpolicy_sn"):
            if mode == "is":
                estimate = grad(other @ iid_importance(ell, joint, b[indices].log()))
            elif mode == "offpolicy_sn":
                # Partner's positive clipped, self-normalized off-policy ablation.
                weights = (ell.detach() - b[indices].log()).clamp(-20, math.log(5)).exp()
                normalized = weights / (weights.mean(1, keepdim=True) + 1e-12)
                delta = (ell - joint).detach()
                center = (normalized * delta).sum(1, keepdim=True) / (
                    normalized.sum(1, keepdim=True) + 1e-12
                )
                estimate = grad(other @ (normalized * (delta - center) * ell).mean(1))
            else:
                estimate = grad(wt @ loss(mode, ell, joint=joint))
            row[mode] = {
                "expected": estimate.tolist(),
                "max_error": maxabs(estimate - expected[mode]),
            }
            if mode in ("entropy", "is"):
                assert row[mode]["max_error"] < 1e-12
            if mode == "vargrad":
                assert maxabs(estimate - (1 - 1 / g) * rev) < 1e-12
        if partner:
            module = partner("objectives")
            # Differentiate all independent context rows then sum by mixture weight.
            local = z.detach().repeat(indices.shape[0], 1).requires_grad_()
            elicited = local.log_softmax(1).gather(1, indices)
            for name, res, weights in [
                ("entropy", module.entropy_reg_pg_loss(elicited, joint), wt),
                (
                    "offpolicy_sn",
                    module.entropy_reg_pg_loss(elicited, joint, b[indices].log()),
                    other,
                ),
                ("hellinger", module.devgrad_ftb_loss(elicited, joint), wt),
                ("forward", module.devgrad_ftb_loss(elicited, joint, alpha=0), wt),
                ("vargrad", module.vargrad_tb_loss(elicited, joint), wt),
            ]:
                signed = torch.autograd.grad(res.loss, local, retain_graph=True)[0]
                diff = maxabs(
                    weights @ signed * len(wt)
                    - torch.tensor(row[name]["expected"], dtype=torch.double)
                )
                row[name]["partner_abs_diff"] = diff
                assert diff < 1e-11
        rows[str(g)] = row
    # Autograd through the optimizer of the group shift vs the envelope gradient.
    base = torch.tensor(
        [[0.2, -1.0, 0.3], [2.0, 4.0, 3.0]], dtype=torch.float64, requires_grad=True
    )
    errs = []
    for alpha in [0, 0.5, 1]:

        def f(x, alpha=alpha):
            return deviation(x, alpha).sum()

        assert torch.autograd.gradcheck(f, (base,))
        e1 = torch.autograd.grad(f(base), base)[0]
        e2 = torch.autograd.grad(deviation(base, alpha, detach=False).sum(), base)[0]
        errs.append(maxabs(e1 - e2))
        assert torch.allclose(
            deviation(base, alpha), deviation(base + base.new_tensor([[50], [-50]]), alpha)
        )
    return {
        "q": q.tolist(),
        "p": target.tolist(),
        "proposal": b.tolist(),
        "reverse_KL": rev.tolist(),
        "forward_KL": fwd.tolist(),
        "scaled_Hellinger": hell.tolist(),
        "groups": rows,
        "shift_error": max(errs),
    }


def partner_audit(read):
    w = read("worlds")
    suite = w.build_epistemic_worlds_suite()

    def sample(key, n):
        return [o for env in "ABCF" for o in [a for a in suite[key] if a.env_type == env][:n]]

    selected = sample("train", 4)
    dev = sample("locked_test_numerical", 3)

    def signature(o):
        return tuple(o.p_star.round(12))

    def overlap(train, test):
        return {
            k: sum(f(o) in {f(t) for t in train} for o in test)
            for k, f in {
                "id": lambda t: t.world_id,
                "text": lambda t: t.prompt_text,
                "tokens": lambda t: t.prompt_tokens,
                "posterior_12dp": signature,
            }.items()
        }

    mapping = {}
    for key, vs in suite.items():
        mapping[key] = {
            "worlds": len(vs),
            "distinct_posteriors": len({signature(o) for o in vs}),
            "distinct_texts": len({o.prompt_text for o in vs}),
            "overlap_with_train": overlap(suite["train"], vs),
        }
    # Integrate each environment over its full alphabet, conditioning on purchase.
    support = {}
    for env in "ABCDEFG":
        for active in [False, True] if env in "CDFG" else [False]:
            accum = np.zeros(16)
            for bits in itertools.product([0, 1], repeat=4):
                for probe in [1, 2] if active else [0]:
                    accum += np.exp(w.score_hyp16_world(list(bits), 2, probe, env)[1])
            support[env + ("_active" if active else "")] = float(abs(accum - 1).max())
    total = sum(
        math.exp(w._shared_root_loglik(list(x), 0.2, 1.0))
        for x in itertools.product([0, 1], repeat=4)
    )
    # Mechanism E has identical likelihood under benign and rare. F's probe breaks equality.
    gaps = {}
    for env, probe in [("E", 0), ("F", 2)]:
        ll = w.score_hyp16_world([1, 1, 0, 1], 0, probe, env)[1]
        gaps[env] = float(abs(ll[:4] - ll[12:]).max())
    # Verify the arithmetic for one independently generated finite reference.
    r = read("posterior_oracle").exact_posterior_from_log_unnorm
    err = max(abs(r(o.log_unnorm).p_star - softmax(o.log_unnorm)).max() for o in selected + dev)
    g = read("grammar")
    model = read("tiny_transformer")
    torch.manual_seed(3920)
    tiny = model.TinyCausalLM().eval()
    base = torch.tensor([selected[0].prompt_tokens])
    grammar = g.build_variable_length_grammar()
    with torch.no_grad():
        prob = g.teacher_forced_grammar_logprobs(tiny, base, grammar.hypotheses, grammar).exp()
    lora = read("pretrained_adapter")
    # meta device is a structural placement check, not a CUDA measurement.
    wrapped = lora.ToggleableLoRALinear(torch.nn.Linear(2, 3, device="meta"))
    out = {
        "pin": R10,
        "suite": mapping,
        "smol_16_vs_12": overlap(selected, dev),
        "matched_targets": {
            o.world_id: [v.world_id for v in selected if signature(o) == signature(v)] for o in dev
        },
        "train_ids": [v.world_id for v in selected],
        "eval_ids": [v.world_id for v in dev],
        "integrated_error": support,
        "four_exact_copy_mass": total,
        "loglik_gap": gaps,
        "oracle_difference": float(err),
        "tiny_params": sum(p.numel() for p in tiny.parameters()),
        "variable_length_sum": float(prob.sum()),
        "base_device": str(wrapped.base.weight.device),
        "adapter_device": str(wrapped.lora_A.device),
    }
    assert abs(total - 1.000014) < 1e-10 and abs(float(prob.sum()) - 1) < 1e-6
    assert max(support.values()) < 1e-10 and gaps["E"] == 0 and gaps["F"] > 0
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partner", type=Path)
    args = parser.parse_args()
    read = import_partner(args.partner) if args.partner else None
    print(
        json.dumps(
            {"math": gradients(read), "source": partner_audit(read) if read else None}, indent=2
        )
    )
