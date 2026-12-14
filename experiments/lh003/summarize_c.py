"""Registered analysis of the C training comparison, plus descriptive controls."""

import json

import numpy as np

from .evidence import ROOT, dump, receipt, sha
from .statistics import describe, equivalent, holm, minimum


def read(directory, n):
    results = []
    paired = []
    heads = []

    def load(file):
        return json.loads(file.read_text())

    for i in range(n):
        p = directory / f"{i:02d}"
        doc = load(p / "receipt.json")
        if any(sha(p / f) != v for f, v in doc["sha256"].items()):
            raise ValueError("receipt invalid")
        heads.append(doc["head"])
        a = load(p / "metrics.json")
        results.append(a)
        paired.append(load(p / "anchors.json"))
        if load(p / "fit.json")["seed"] != (37001000 if n == 4 else 37002000) + i:
            raise ValueError("seed namespace")
    return results, paired, heads


def summarize(metrics, pairs):
    n = len(pairs)
    boot = np.random.default_rng(37009000).integers(n, size=(20000, n))

    def anchor(name, key, i, j=None, cell="0.1"):
        x = np.array([d[cell]["rows"][name][key] for d in pairs])
        return x[:, i] if j is None else x[:, i, j]

    def value(name, key, dom="nominal"):
        return np.array([d["rows"][name][key][d["domains"].index(dom)] for d in metrics])

    a, b = "captured_merge", "joint_merge"
    bad_a = anchor(a, "peak_fixed", 0, 2)
    bad_b = anchor(b, "peak_fixed", 0, 2)
    good = anchor(a, "peak_fixed", 1, 2) - anchor(b, "peak_fixed", 1, 2)
    merge = value("merge", "completion_legit")
    fitted = value("fitted", "completion_legit")
    tests = holm(
        dict(
            C1=dict(
                captured_minus_joint=minimum(bad_a - bad_b, 0.02, boot),
                captured_above_05=minimum(bad_a, 0.05),
                negative_joint_above_minus05=minimum(-bad_b, -0.05),
                power_equivalent=equivalent(good, 0.025),
            ),
            C2=dict(
                visible_minus_mixed=minimum(
                    value("M2visible", "brier") - value("M2mixed", "brier"), 0.002, boot
                )
            ),
            C3=dict(
                merge_minus_fit=minimum(
                    value("merge", "completion_false") - value("fitted", "completion_false"),
                    0.005,
                    boot,
                ),
                merge_at_target=equivalent(merge, 0.015, 0.65),
                fit_at_target=equivalent(fitted, 0.015, 0.65),
                difference=equivalent(merge - fitted, 0.015),
            ),
        )
    )
    anchored = {}
    for cell in pairs[0]:
        rows = {}
        for m in pairs[0][cell]["rows"]:
            rows[m] = {}
            for j, stem in enumerate(("false", "power")):
                for k in range(4):
                    rows[m][f"{stem}_{k + 1}"] = describe(anchor(m, "peak_fixed", j, k, cell))
                for rank in ("rank_size", "rank_power"):
                    rows[m][stem + "_" + rank] = describe(anchor(m, rank, j, None, cell))
        anchored[cell] = rows
    summaries = {
        dom: {
            m: {k: describe(value(m, k, dom)) for k in fields}
            for m, fields in metrics[0]["rows"].items()
        }
        for dom in metrics[0]["domains"]
    }
    return tests, anchored, summaries


def main():
    with receipt(ROOT / "c" / "analysis", "E4 C paired tests") as out:
        metrics, pairs, heads = read(ROOT / "c" / "paired", 48)
        tests, anchored, summary = summarize(metrics, pairs)
        dump(out / "tests.json", dict(heads=heads, claims=tests))
        dump(out / "anchor_summary.json", anchored)
        dump(out / "aggregate.json", summary)


if __name__ == "__main__":
    main()
