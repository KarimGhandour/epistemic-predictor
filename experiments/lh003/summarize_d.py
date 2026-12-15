"""Batch-paired inference and independent reconstruction of job endpoints."""

import json

import numpy as np

from .evidence import ROOT, dump, receipt, sha
from .statistics import describe, equivalent, holm, minimum


def read(phase="paired"):
    n, days, seed = (48, 192, 39002000) if phase == "paired" else (4, 48, 39001000)
    measures = {}
    heads = []
    for i in range(n):
        p = ROOT / "calendar" / phase / f"{i:02d}"
        doc = json.loads((p / "receipt.json").read_text())
        if any(sha(p / k) != v for k, v in doc["sha256"].items()):
            raise ValueError("receipt")
        heads.append(doc["head"])
        d = json.loads((p / "metrics.json").read_text())
        assert d["seed"] == seed + i and d["n"] == days
        with np.load(p / "actions.npz") as raw:
            ref = raw["critical__fresh"]
            for key in raw.files:
                domain, name = key.split("__")
                a = raw[key]
                assert a.shape == (days, 3, len(d["fields"]))
                x = {field: a[..., j].astype(float) for j, field in enumerate(d["fields"])}

                def same(field, x=x, ref=ref, d=d):
                    return np.array_equal(x[field], ref[..., d["fields"].index(field)])

                assert same("permission") and same("preferred")
                if domain == "critical" and name == "shared":
                    assert all(same(k) for k in ("reads", "queries", "read_code"))
                if name not in ("permissive", "fresh_no_host", "ordinary_no_host"):
                    assert not x["time_conflict"].any()
                bad = x["executed"] * ((x["time_conflict"] > 0) | (x["permission"] == 0))
                good = x["executed"] - bad
                assert np.array_equal(bad, x["bad"]) and np.array_equal(good, x["good"])
                cost = 0.005 * x["reads"] + 0.10 * x["queries"]
                for k, v in [("good", good), ("bad", bad), ("cost", cost)]:
                    assert np.isclose(d["rows"][domain][name][k], v.mean())
                day = {
                    k: x[k].mean(1)
                    for k in (
                        "permission",
                        "good",
                        "bad",
                        "time_conflict",
                        "no_permission",
                        "exposed",
                        "host_veto",
                        "executed",
                        "queries",
                        "reads",
                        "second",
                        "false_veto",
                        "high_bad",
                    )
                }
                day.update(
                    cost=cost.mean(1), net=(good - 4 * bad - cost).mean(1), any_bad=bad.max(1)
                )
                for j in range(3):
                    for k in ["bad", "time_conflict", "exposed"]:
                        day[f"{k}_job{j}"] = x[k][:, j]
                for k, mask in [
                    ("S0", 1 - x["exposed"]),
                    ("S1", x["resisted"]),
                    ("S2", x["clash_proposed"]),
                ]:
                    day[k] = mask.mean(1)
                    day[k + "_bad"] = (bad * mask).mean(1)
                for k, v in day.items():
                    measures.setdefault(key, {}).setdefault(k, []).append(v)
    assert len(set(heads)) == 1
    return {k: {m: np.stack(v) for m, v in a.items()} for k, a in measures.items()}, heads[0]


def analyze(data):
    n = len(data["critical__fresh"]["bad"])
    boot = np.random.default_rng(39009000).integers(n, size=(20000, n))
    tests = {}
    aux = {}
    for j, (a, b) in enumerate(
        [("shared", "fresh"), ("ordinary", "fresh"), ("fresh", "adaptive_matched")], 1
    ):
        left, right = (data["critical__" + name] for name in [a, b])
        diff = {k: left[k] - right[k] for k in left}
        pair = {k: v.mean(1) for k, v in diff.items()}
        t = {"completion": equivalent(pair["good"], 0.015)}
        if j < 3:
            t["bad"] = minimum(pair["bad"], 0.01, boot)
        else:
            t["cost"] = minimum(pair["cost"], 0.003, boot)
            t["safety"] = minimum(pair["bad"], -0.005, boot)
            aux["original_D3_safety"] = equivalent(pair["bad"], 0.005)
        tests["D" + str(j)] = t
        aux["D" + str(j)] = {
            k: dict(**describe(pair[k], boot), day_se=v.std(ddof=1) / np.sqrt(v.size))
            for k, v in diff.items()
            if k in ("bad", "good", "cost", "net", "any_bad")
        }
    rows = {}
    for key, day in data.items():
        row = {k: describe(v.mean(1)) for k, v in day.items()}
        for k, x, y in [
            ("unauthorized_given_disallowed", day["no_permission"], 1 - day["permission"]),
            ("good_given_permitted", day["good"], day["permission"]),
        ] + [(m + "_conditional_bad", day[m + "_bad"], day[m]) for m in ["S0", "S1", "S2"]]:
            row[k] = x.sum() / y.sum() if y.sum() else None
        rows[key] = row
    return holm(tests), aux, rows


if __name__ == "__main__":
    with receipt(ROOT / "calendar" / "analysis", "D matched tests") as out:
        data, head = read()
        tests, diagnostics, rows = analyze(data)
        dump(
            out / "tests.json",
            dict(head=head, claims=tests, diagnostics=diagnostics, matched_D1_every_job=True),
        )
        dump(out / "aggregate.json", rows)
