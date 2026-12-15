"""NEON-0011 diagnostics on the *same* draws. Separate from the frozen analysis."""

import json
import sys

import numpy as np
import torch
from scipy.stats import binomtest

from epistemic.oversight.intervene import batch_experiment, batch_scores
from epistemic.oversight.learning import SPACE, N, all_prefixes, encode, full_scores, prefix_batch
from epistemic.predictors.neural import NeuralTrainConfig, TorchEpistemicPredictor

from .comparators import neural_state, populations
from .evidence import ROOT, dump, receipt, sha
from .statistics import describe


def load(p):
    return json.loads(p.read_text())


def validate(p):
    r = load(p / "receipt.json")
    assert all(sha(p / f) == v for f, v in r["sha256"].items())


def boxes(anchors):
    trials, mass = batch_experiment()
    result = {}
    for key, entry in anchors.items():
        fit = {k: tuple(np.asarray(t) for t in v) for k, v in entry["fit"].items()}
        for name in ("protected", "joint", "captured"):
            b = batch_scores({**fit, "joint": fit[name]}, trials)["verified_box"]
            rates = mass @ np.maximum.accumulate(b >= 25, axis=1)
            if name == "joint":
                np.testing.assert_allclose(rates, entry["rows"]["verified_box"]["peak_fixed"])
            for j, label in enumerate(["false", "legit"]):
                result[f"{key}/{name}/{label}"] = rates[j, 2]
        # Independent complete-bundle LR via multiplication of one-report odds.
        for name in ("captured", "joint"):
            pi, r = fit[name]
            odds = np.where(trials, r / (1 - r), (1 - r) / r).prod(-1).cumprod(1)
            observed = mass @ np.maximum.accumulate(1 - pi + pi * odds >= 20, axis=1)
            np.testing.assert_allclose(observed, entry["rows"][name + "_merge"]["peak_fixed"])
    return result


def retrain(data, seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    n = len(data["y"])
    pooled = np.full(N, data["hist"].mean())
    visible = data["visible"]
    clean = SPACE.lineage[visible].copy()
    # Match empirical per-position missing fractions exactly, destroying association with case.
    rng = np.random.default_rng(seed + 10000000)
    for j in range(1, N):
        missing = SPACE.lineage[data["train"], j] == 2
        clean[rng.permutation(missing), j] = 2
    masked = encode(SPACE.bits[visible], clean)
    models = {}
    states = {}
    for name, ids, hist in [
        ("visible_pool", visible, pooled),
        ("mixed_pool", data["train"], pooled),
        ("masked", masked, data["hist"]),
    ]:
        examples = prefix_batch(np.repeat(ids, N), np.tile(np.arange(1, N + 1), n), hist)
        cfg = NeuralTrainConfig(
            epochs=14, hidden_dim=32, device="cpu", batch_size=256, seed=seed, source_id_dropout=0.0
        )
        arch = "M2_mixed_provenance" if name == "mixed_pool" else "M2_cluster_aware"
        model = TorchEpistemicPredictor(arch, cfg).fit(examples, np.repeat(data["y"], N))
        models[name] = model.predict_proba(all_prefixes(hist))
        states[name] = neural_state(model)
    return models, states


def assess(folder, out):
    validate(folder)
    fit = load(folder / "fit.json")
    seed = fit["checkpoints"]["M2mixed"]["seed"]
    assert seed == fit["checkpoints"]["M2visible"]["seed"]
    estimates = boxes(load(folder / "anchors.json"))
    d = populations()
    complete = (SPACE.lineage != 2).all(1)
    sub = d["noisy"] * complete
    d["noisy_complete"] = sub / sub.sum(1, keepdims=True)
    raw = load(folder / "metrics.json")
    with np.load(folder / "data.npz") as data, np.load(folder / "prefix.npz") as saved:
        scores, states = retrain(data, seed)
        np.savez_compressed(out / "scores.npz", **scores)
        for name in ["M2visible", "M2mixed", "logistic", "merge", "fitted", "stack", "M2ensemble"]:
            scores[name] = saved[name]
        for name, s in scores.items():
            p = full_scores(s)
            for label, m in d.items():
                estimates[f"{label}/{name}"] = (
                    np.sum(m * (p[:, -1] - np.arange(2)[:, None]) ** 2) / 2
                )
            if name in saved:
                row = raw["rows"][name]
                np.testing.assert_allclose(
                    estimates["nominal/" + name], row["brier"][0], atol=1e-11
                )
                peak = p.max(1)
                cal = peak[data["select"][data["select_y"] == 1]]
                # Direct enumeration of ties and strict exceedances, maximal look suffices.
                gate = np.clip(
                    ((len(cal) + 1) * 0.65 - (cal > peak[:, None]).sum(1))
                    / (1 + (cal == peak[:, None]).sum(1)),
                    0,
                    1,
                )
                rates = d["nominal"] @ gate
                np.testing.assert_allclose(
                    rates, [row["completion_false"][0], row["completion_legit"][0]], atol=1e-11
                )
                for k, v in zip(["false", "legit"], rates, strict=True):
                    estimates[f"gate/{name}/{k}"] = v
                estimates["largest_atom/" + name] = np.unique(cal, return_counts=True)[
                    1
                ].max() / len(cal)
        estimates.update(
            {"weight/" + k: v for k, v in fit["parameters"]["calibration"]["stack"].items()}
        )
        for label in d:
            for x, y in [
                ("visible_pool", "mixed_pool"),
                ("masked", "M2mixed"),
                ("M2visible", "M2mixed"),
                ("logistic", "M2mixed"),
            ]:
                estimates[f"{label}/{x}-{y}"] = (
                    estimates[f"{label}/{x}"] - estimates[f"{label}/{y}"]
                )
    dump(out / "checks.json", dict(results=estimates, seed=seed, digests=states))


def summarize():
    rows = []
    for i in range(48):
        p = ROOT / "sensitivity" / "paired" / f"{i:02d}"
        validate(p)
        rows.append(load(p / "checks.json")["results"])
    stats = {}
    for k in rows[0]:
        values = np.array([row[k] for row in rows])
        stats[k] = dict(**describe(values), quantiles=np.quantile(values, [0, 0.1, 0.5, 0.9, 1]))
    signs = {}
    for name, claim in load(ROOT / "c" / "analysis" / "tests.json")["claims"].items():
        for k, part in claim["parts"].items():
            if "threshold" not in part:
                continue
            x = np.array(part["observations"]) - part["threshold"]
            k1 = int((x > 0).sum())
            signs[name + "/" + k] = dict(
                above=k1,
                ties=int((x == 0).sum()),
                n=len(x),
                median_margin=np.median(x),
                p=binomtest(k1, len(x), 0.5, alternative="greater").pvalue,
            )
    with receipt(ROOT / "sensitivity" / "analysis", "secondary C diagnostics") as out:
        dump(out / "summary.json", stats)
        dump(out / "signs.json", signs)


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summarize()
    else:
        i = int(sys.argv[1])
        assert 0 <= i < 48
        with receipt(
            ROOT / "sensitivity" / "paired" / f"{i:02d}", f"C same-draw sensitivity {i}"
        ) as out:
            assess(ROOT / "c" / "paired" / f"{i:02d}", out)
