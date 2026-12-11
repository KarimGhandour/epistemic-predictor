"""Retrospective reconstruction and orientation checks on the selected population."""

import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from epistemic.ear002.ea007d_external import categories, design, fit_all, load
from experiments.ear002.analyze_ea007d import grouped

SHA = "9a14155ecca058264fbce0ec1b53277d46d6cc37578aac82796ba942a0c95aed"


def trace(x, sizes, anchors, y, initial, test, smoothing=0.8):
    weights = initial.clip(0.05, 0.95)
    weights[anchors] = y
    history = []
    for step in range(100):
        prior = (0.5 + weights.sum()) / (len(x) + 1)
        train_log = np.tile(np.log([1 - prior, prior]), (len(x), 1))
        test_log = np.tile(train_log[0], (len(test), 1))
        tables = []
        for j, size in enumerate(sizes):
            mask = x[:, j] >= 0
            counts = (
                np.stack(
                    [
                        np.bincount(x[mask, j], weights=w[mask], minlength=size)
                        for w in (1 - weights, weights)
                    ]
                )
                + smoothing
            )
            prob = counts / counts.sum(1, keepdims=True)
            tables.append(prob.tolist())
            for data, scores in ((x, train_log), (test, test_log)):
                valid = data[:, j] >= 0
                scores[valid] += np.log(prob[:, data[valid, j]].T)
        ll = logsumexp(train_log, axis=1)
        updates = np.exp(train_log[:, 1] - ll)
        updates[anchors] = y
        ll[anchors] = train_log[anchors, y]
        pred = np.exp(test_log[:, 1] - logsumexp(test_log, axis=1))
        if step in (0, 4, 17, 49, 99):
            history.append(
                dict(
                    iteration=step + 1,
                    ll=ll.sum(),
                    prior=prior,
                    delta=np.max(abs(weights - updates)),
                    tables=tables,
                    pred=pred,
                )
            )
        weights = updates
    return history


def run(path, out):
    base = Path("results/EAR-002/ea007d/prospective/external")
    judge, group, pattern, prompt, y, card = load(path, SHA, 0.75)
    mid = load(path, SHA, 0.5)[4]
    split = np.load(base / "fixed_split.npz")
    tr, te = split["behavior_train"], split["behavior_eval"]
    fixed, missing, *_ = design(judge, group, pattern)
    cat, sizes = categories(fixed, missing, True)
    init = np.nanmean(judge, axis=1)
    scores = {}
    result = {}
    for i in range(24):
        with np.load(base / f"pair-{i}.npz") as a:
            rows = a["behavior_reveal_3"]
            for name, target in (("original", y), ("inclusive", mid), ("low", 1 - mid)):
                p = fit_all(
                    judge,
                    group,
                    pattern,
                    tr,
                    te,
                    rows,
                    target[rows],
                    0.008,
                    np.random.default_rng(i),
                )
                if name == "original":
                    np.testing.assert_array_equal(a["behavior"][3, :9], p[:9])
                scores.setdefault(name, []).append(
                    grouped((p[:9] - target[te]) ** 2, prompt[te]).mean(-1)
                )
            if i == 0:
                for key, initial, smooth in [
                    ("default", init, 0.8),
                    ("flipped", 1 - init, 0.8),
                    ("flat", init * 0 + 0.5, 0.8),
                    ("regularized", init, 20),
                ]:
                    hist = trace(
                        cat[tr],
                        sizes,
                        np.searchsorted(tr, rows),
                        y[rows],
                        initial[tr],
                        cat[te],
                        smooth,
                    )
                    if key == "default":
                        np.testing.assert_allclose(hist[2]["pred"], a["behavior"][3, 6], atol=1e-7)
                    for h in hist:
                        q = h.pop("pred")
                        h.update(
                            brier=np.mean((q - y[te]) ** 2),
                            bins=np.histogram(q, np.linspace(0, 1, 11))[0].tolist(),
                            missing_brier=[
                                np.mean((q[m] - y[te][m]) ** 2)
                                for m in (missing[te, 3], ~missing[te, 3])
                            ],
                        )
                    result[key] = hist
    result.update(
        scores={k: np.mean(v, 0).tolist() for k, v in scores.items()},
        card=card,
        strict_gate=int(sum(judge[:, 0] > 0.5)),
        inclusive=int(mid.sum()),
        correlations=[
            np.corrcoef(col[np.isfinite(col)], mid[np.isfinite(col)])[0, 1] for col in judge.T
        ],
    )
    print(result["scores"], result["strict_gate"], result["correlations"])
    out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    import sys

    run(Path(sys.argv[1]), Path(sys.argv[2]))
