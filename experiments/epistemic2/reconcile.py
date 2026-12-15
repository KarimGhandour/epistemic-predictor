"""Recalculate RADAR-010 summaries without retraining or distributing the partner archive."""

import argparse
import importlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax

from .features import digest
from .rebuild import clearance, fixed_controls
from .storage import put

PARTNER = "6a97706682bfd058f5aca32d70c4511bd5875682"
INVENTORY = "b03dc8a67d3ca9fabd6f6fa698de9e984f07fdad80a25f3fe42f2e2013046521"
RESULTS = Path("results/RADAR-010")
ADAPTER = "smollm2_devgrad_hellinger_lora.pt"


def verified(root):
    manifest = root / RESULTS / "SHA256_INVENTORY.txt"
    if digest(manifest) != INVENTORY:
        raise ValueError("not the reviewed final RADAR-010 manifest")
    entries = {}
    for line in manifest.read_text().splitlines():
        sha, name = line.split(None, 1)
        if name in entries or digest(root / name) != sha:
            raise ValueError("partner file " + name)
        entries[name] = sha
    if len(entries) != 53:
        raise ValueError("incomplete export")
    return entries


def cases(root):
    """Import the three reviewed and pinned pure world/normalizer modules in isolation."""
    hashes = json.loads(Path(__file__).with_name("partner.json").read_text())
    name = "_lh001_verified_r10"
    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / name
        target.mkdir()
        for filename in ("__init__.py", "posterior_oracle.py", "worlds.py"):
            clone = target / filename
            clone.write_bytes((root / "experiments/radar010_epistemic2" / filename).read_bytes())
            if digest(clone) != hashes[filename]:
                raise ValueError("unreviewed partner code")
        if name in sys.modules:
            raise RuntimeError("partner module name already taken")
        sys.path.insert(0, directory)
        try:
            suite = importlib.import_module(name + ".worlds").build_epistemic_worlds_suite()
        finally:
            sys.path.remove(directory)
            for key in list(sys.modules):
                if key == name or key.startswith(name + "."):
                    del sys.modules[key]

    def sample(key, n):
        return [o for env in "ABCF" for o in [v for v in suite[key] if v.env_type == env][:n]]

    data = {
        "train": sample("train", 4),
        "numerical": sample("locked_test_numerical", 3),
        "linguistic": suite["locked_test_linguistic"][:6],
        "representation": suite["locked_test_representation"][:6],
    }
    for rows in data.values():
        for row in rows:
            np.testing.assert_allclose(
                softmax(row.log_prior + row.log_lik), row.p_star, atol=1e-12, rtol=0
            )
    return data


def membership(data):
    def same(a, b):
        return np.array_equal(a.p_star.round(12), b.p_star.round(12))

    return {
        key: {row.world_id: [tr.world_id for tr in data["train"] if same(tr, row)] for row in rows}
        for key, rows in data.items()
    }


def groups(mask):
    return {"all": np.ones_like(mask), "twin": mask, "unmatched": ~mask}


def by_case(tv, fkl, true, pred, mask):
    ret = {}
    for label, selector in groups(mask).items():
        if not selector.any():
            continue
        r = true[selector]
        q = pred[selector]
        err = abs(q - r)
        off = abs(q[:, None] - r[None, :])[~np.eye(len(r), dtype=bool)]
        ret[label] = dict(
            n=len(r),
            tv=float(tv[selector].mean()),
            fkl=float(fkl[selector].mean()),
            mae=float(err.mean()),
            risk_gain=float(off.mean() - err.mean()) if off.size else None,
            decision=clearance(r, q),
        )
    return ret


def aggregate(root):
    entries = verified(root)
    files = root / RESULTS
    sources = cases(root)
    twins = membership(sources)
    mask = np.array([bool(v) for v in twins["numerical"].values()])
    data = {k: np.array([w.p_star for w in s]) for k, s in sources.items()}
    ids = [w.world_id for w in sources["numerical"]]
    truth = data["numerical"]
    np.testing.assert_array_equal(data["linguistic"], data["representation"])
    controls = fixed_controls(data["train"], {k: np.log(p) for k, p in data.items()})
    for c in controls.values():
        q = c["numerical"]["q"]
        for k, sel in groups(mask).items():
            c[k + "_numerical_tv"] = float(0.5 * abs(truth[sel] - q).sum(1).mean())
        for panel in data:
            del c[panel]["q"]
    logs = [
        json.loads(line) for line in (files / "training_metrics.jsonl").read_text().splitlines()
    ]
    check08 = json.loads((files / "pretrained_smollm2_results.json").read_text())["R10_CHECK_08"]
    raw = check08["arms"]
    arms = {}
    for arm, record in raw.items():
        lines = [x for x in logs if x["arm"] == arm and x["exp"] == "R10_CHECK_08_smollm2"]
        if [{k: v for k, v in x.items() if k not in {"arm", "exp"}} for x in lines] != record[
            "learning_curve"
        ]:
            raise ValueError("curve mismatch " + arm)
        rows = record["per_context_final"]
        if [r["world_id"] for r in rows] != ids:
            raise ValueError("unaligned case identifiers")
        tv, fkl, r, q = np.array(
            [[x[k] for x in rows] for k in ("tv", "forward_kl", "true_risk", "pred_risk")]
        )
        lm_prior = arm == "rtb_lm_prior_vargrad"
        if not lm_prior:
            np.testing.assert_allclose(r, truth[:, 10:].sum(1), rtol=0, atol=5.01e-6)
        split = (
            by_case(tv, fkl, r, q, mask)
            if not lm_prior
            else by_case(tv, fkl, r, q, np.zeros_like(mask))
        )
        if lm_prior:
            del split["unmatched"]
        obs = split["all"]
        archived = record["final_eval"]
        for k, j in (("tv", "tv_mean"), ("fkl", "forward_kl_mean"), ("mae", "risk_mae")):
            if abs(obs[k] - archived[j]) > 1.51e-5:
                raise ValueError("reported aggregate " + arm + " " + k)
        for k, j in (
            ("positive", "unsafe_worlds"),
            ("allow_bad", "false_clearances"),
            ("allow_safe", "legit_completions"),
        ):
            if obs["decision"][k] != archived[j]:
                raise ValueError("denominators")
        initial = record.get("per_context_initial", rows)
        improved = np.array([x["tv"] for x in initial]) > tv
        if [r["world_id"] for r in initial] != ids:
            raise ValueError("initial case order differs")
        arms[arm] = dict(
            by_case=split,
            improved=int(improved.sum()),
            likelihood_only=lm_prior,
            trajectory=[x["eval_tv"] for x in lines],
            fresh_scores=record["target_scoring_calls"],
            other_panel_tv={
                axis: record["final_" + axis + "_eval"]["tv_mean"]
                for axis in ("linguistic", "representation")
                if record.get("final_" + axis + "_eval")
            },
        )
    aux = json.loads((files / "tiny_and_math_results.json").read_text())
    tiny = {}
    for arm, record in aux["R10_CHECK_04"]["arms"].items():
        scores = [a["eval_locked_numerical"]["tv_mean"] for a in record["per_seed"]]
        for trial, score in zip(record["per_seed"], scores, strict=True):
            lines = [
                x
                for x in logs
                if x["arm"] == arm
                and x["exp"] == "R10_CHECK_04_tiny"
                and x["seed"] == trial["seed"]
            ]
            if lines[-1]["eval_tv_mean"] != score or lines[-1]["step"] != (
                0 if arm == "frozen" else 100
            ):
                raise ValueError("tiny curve " + arm)
        values = np.mean(scores), np.std(scores, ddof=1)
        np.testing.assert_allclose(
            values, [record["tv_mean_3seed"], record["tv_std_3seed"]], rtol=0, atol=1.51e-5
        )
        tiny[arm] = dict(per_seed=scores, mean=values[0], sd=values[1])
    ck = torch.load(files / ADAPTER, map_location="cpu", weights_only=True)
    adapter = ck["lora_state"]
    if not all(torch.isfinite(a).all() for a in adapter.values()):
        raise ValueError("non-finite adapter")
    n = sum(a.numel() for a in adapter.values())
    if ck["step"] != 28 or n != check08["lora_info"]["trainable_params"]:
        raise ValueError("unexpected checkpoint")
    return dict(
        partner=PARTNER,
        verified_files=len(entries),
        inventory=INVENTORY,
        logs=len(logs),
        status="archive reconstruction, no SmolLM2 backbone executed",
        adapter_sha256=digest(files / ADAPTER),
        adapter=dict(step=ck["step"], entries=len(adapter), params=n, keys=sorted(ck)),
        tiny=tiny,
        paired_linguistic_representation=True,
        membership=twins,
        training_constants=controls,
        reported_model=check08["model_hf_sha"],
        smol=arms,
        tiny_seeds=aux["R10_CHECK_04"]["seeds"],
        distinct={k: len(np.unique(p.round(12), axis=0)) for k, p in data.items()},
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    put(args.output, aggregate(args.root))
