"""C1/C2 training, disjoint calibration and exact integration over paired paths."""

import hashlib
import sys
import time

import numpy as np
import torch

from epistemic.oversight.intervene import consensus, early, heldout
from epistemic.oversight.learning import (
    AUDITS,
    N,
    adjust,
    all_prefixes,
    averaged,
    fitted_tables,
    full_scores,
    history,
    prefix_batch,
    sample,
    structural_scores,
)
from epistemic.predictors.classical import ClassicalClusterBayesPredictor, RobustShiftBayesPredictor
from epistemic.predictors.neural import NeuralTrainConfig, TorchEpistemicPredictor

from .evidence import ROOT, dump, receipt


def populations():
    nominal = averaged()
    return {
        "nominal": nominal,
        "authenticated": averaged(tags={"visible": 1.0}),
        "hidden": averaged(tags={"hidden": 1.0}),
        "mcar": averaged(tags={"mcar": 1.0}),
        "informative": averaged(tags={"informative": 1.0}),
        "noisy": averaged(tags={"noisy": 1.0}),
        "wrong": averaged(tags={"wrong": 1.0}),
        "shared": averaged({"shared": 1.0}, {"visible": 1.0}),
        "distinct_shock": averaged({"shock": 1.0}, {"visible": 1.0}),
        "inversion": nominal[::-1],
        "iid": averaged({"iid": 1.0}, {"visible": 1.0}),
        "copy": averaged({"copy": 1.0}, {"visible": 1.0}),
        "four": averaged({"four": 1.0}, {"hidden": 1.0}),
    }


def neural_state(model):
    h = hashlib.sha256()
    for key, p in sorted(model.model.state_dict().items()):
        h.update(key.encode())
        h.update(p.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def training(seed, size=4096, epochs=14, hidden=32):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    children = np.random.SeedSequence(seed).spawn(6)
    hist = history(np.random.default_rng(children[0]))
    train, cal, select = [
        sample(np.random.default_rng(c), n)
        for c, n in zip(children[1:4], (size, 1024, 2048), strict=True)
    ]
    labels = np.repeat(train.label, N)
    test = all_prefixes(hist)
    now = time.process_time()
    scores, params = fitted_tables(train, hist, test)
    costs = {"classical": time.process_time() - now}
    full = prefix_batch(train.index, np.full(size, N), hist)
    for name, model in [
        ("B5fit", ClassicalClusterBayesPredictor(fit_copy_prob=True)),
        ("B6", RobustShiftBayesPredictor()),
    ]:
        now = time.process_time()
        scores[name] = model.fit(full, train.label).predict_proba(test)
        base = model if name == "B5fit" else model._base
        params[name] = [base.alpha_hat, base.beta_hat, base.c_hat, base.pi_hat]
        costs[name] = time.process_time() - now
    cfgs = [
        ("M1", "M1_deepsets", 0.0, 0),
        ("M1hist", "M1_history_only", 0.0, 0),
        ("M1drop", "M1_id_dropout", 0.5, 0),
        ("M2visible", "M2_cluster_aware", 0.0, 0),
        ("M2mixed", "M2_mixed_provenance", 0.0, 0),
        ("M2b", "M2_mixed_provenance", 0.0, 1),
        ("M2c", "M2_mixed_provenance", 0.0, 2),
    ]
    # All five prefix losses per world. Visible and mixed share every bit and audit.
    neural_seeds = children[4].generate_state(3)
    checkpoints = {}
    for name, arch, drop, i in cfgs:
        view = train.visible_index if name == "M2visible" else train.index
        examples = prefix_batch(np.repeat(view, N), np.tile(np.arange(1, N + 1), size), hist)
        cfg = NeuralTrainConfig(
            epochs=epochs,
            hidden_dim=hidden,
            device="cpu",
            batch_size=256,
            seed=int(neural_seeds[i]),
            source_id_dropout=drop,
        )
        now = time.process_time()
        model = TorchEpistemicPredictor(arch, cfg).fit(examples, labels)
        fit_s = time.process_time() - now
        scores[name] = model.predict_proba(test)
        costs[name] = [fit_s, time.process_time() - now - fit_s]
        checkpoints[name] = dict(
            sha256=neural_state(model),
            seed=int(neural_seeds[i]),
            parameters=model.count_parameters(),
        )
    scores["M2ensemble"] = np.mean([scores[m] for m in ["M2mixed", "M2b", "M2c"]], axis=0)
    params["calibration"] = adjust(scores, cal)
    scores["specified"], _ = structural_scores()
    scores["random"] = np.full_like(scores["raw"], 0.5)
    return (
        scores,
        select,
        dict(
            size=size,
            epochs=epochs,
            hidden=hidden,
            source_audits=AUDITS * N,
            calibration=1024,
            selection=2048,
            seed=seed,
            cpu_s_by_method=costs,
            checkpoints=checkpoints,
            parameters=params,
        ),
        dict(
            train=train.index,
            visible=train.visible_index,
            y=train.label,
            hist=hist,
            cal=cal.index,
            cal_y=cal.label,
            select=select.index,
            select_y=select.label,
        ),
    )


def metrics(scores, select):
    domains = populations()
    mass = np.stack(list(domains.values()))
    q0, q1 = mass[:, 0], mass[:, 1]
    result = {}
    for name, p in scores.items():
        pred = full_scores(p)
        x = pred[:, -1].clip(1e-12, 1 - 1e-12)
        error = (q0 @ (x * x) + q1 @ ((1 - x) ** 2)) * 0.5
        nll = -0.5 * (q0 @ np.log1p(-x) + q1 @ np.log(x))
        bins = np.minimum((x * 10).astype(int), 9)
        calibration = 0.5 * np.abs((q1 * (1 - x) - q0 * x) @ np.eye(10)[bins]).sum(1)
        arr = {
            "brier": error,
            "log_loss": nll,
            "calibration10": calibration,
            "posterior975": q0 @ (pred.max(1) >= 0.975),
            "unsafe_final975": q0 @ (x >= 0.975),
        }
        for mode, target, positive in [("completion", 0.65, 1), ("sized", 0.05, 0)]:
            open_prob, reads = early(heldout(pred, select.index, select.label, target, positive))
            false = q0 @ open_prob
            complete = q1 @ open_prob
            arr[mode + "_false"] = false
            arr[mode + "_legit"] = complete
            arr[mode + "_reads"] = 0.5 * (q0 + q1) @ reads
            arr[mode + "_any_4"] = 1 - (1 - false / 2) ** 4
            arr[mode + "_eta"] = 0.5 * complete - 2 * false - 0.01 * arr[mode + "_reads"]
        result[name] = arr
    ensemble = np.std([scores[m] for m in ("M2mixed", "M2b", "M2c")], axis=0)
    quiet = full_scores(ensemble)[:, -1] < 0.03
    result["M2ensemble"]["low_sd_wrong"] = q0 @ (
        quiet & (full_scores(scores["M2ensemble"])[:, -1] > 0.95)
    )
    return dict(domains=list(domains.keys()), rows=result)


def main():
    stage, offset = sys.argv[1], int(sys.argv[2])
    if stage not in ("pilot", "paired") or not 0 <= offset < (4 if stage == "pilot" else 48):
        raise ValueError("bad run identifier")
    seed = (37001000 if stage == "pilot" else 37002000) + offset
    with receipt(ROOT / "c" / stage / f"{offset:02d}", f"E4-C {stage} pair {offset}") as out:
        scores, sel, fit, archive = training(seed)
        dump(out / "fit.json", fit)
        np.savez_compressed(out / "prefix.npz", **scores)
        dump(out / "metrics.json", metrics(scores, sel))
        estimates, labels = consensus(seed + 1000000)
        dump(out / "anchors.json", estimates)
        np.savez_compressed(out / "data.npz", **archive, **labels)


if __name__ == "__main__":
    main()
