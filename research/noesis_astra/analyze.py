import csv
import json

import numpy as np
from pilot import OUT
from scipy.stats import t


def interval(x):
    if None in x:
        return [None, None, None]
    m = np.mean(x)
    width = t.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))
    return [m, m - width, m + width]


results = [json.loads((OUT / f"{s}.json").read_text()) for s in range(860100, 860112)]
rows = [r for d in results for r in d["rows"]]
data = {}
for r in rows:
    key = f"{r['law']}-{r['pct']}-{r['method']}-{r['panel']}"
    data.setdefault(key, []).append(r)
assert len(data) == 104 and all(len(g) == 12 for g in data.values())
summary = {}
for k, g in data.items():
    summary[k] = {
        m: interval([row[m] for row in g])
        for m in ["kl", "brier", "excess", "ece", "event_mae", "tail_log10", "cpu"]
    }


def delta(a, b):
    return interval([r["kl"] - s["kl"] for r, s in zip(data[a], data[b], strict=True)])


pairs = [
    (f"{law}-5-copy-{p}", f"{law}-5-ind-{p}")
    for law in ["copy", "ind"]
    for p in ["id", "branch", "deep", "shift"]
]
pairs += [
    ("copy-5-copy-id", "copy-0-copy-id"),
    ("copy-5-copy-shift", "copy-5-copy-id"),
    ("copy-5-copy-id", "copy-5-joint-id"),
    ("copy-100-tree-id", "copy-100-gru-id"),
]
contrasts = {a + " minus " + b: delta(a, b) for a, b in pairs}
for k, v in summary.items():
    if k.endswith("-id") and k.startswith("copy-") or "-5-" in k and k.endswith("shift"):
        print(k, *[round(x[0], 5) if x[0] is not None else "NA" for x in v.values()])
for k, v in contrasts.items():
    print(k, np.round(v, 5))
replay = json.loads((OUT / "replay.json").read_text())
checks = json.loads((OUT / "checks.json").read_text())
print("EM", [np.mean([v[k] for v in replay]) for k in ("original", "continued", "selected")])
for item in checks["certificates"]:
    print(item["intervals"][-1], item["truth"])
usage = dict(cpu=sum(d["cpu"] for d in results), max_process_rss_kib=max(d["rss"] for d in results))
print(usage)
(OUT / "summary.json").write_text(
    json.dumps(
        dict(estimates=summary, paired=contrasts, resources=usage), indent=2, allow_nan=False
    )
)
with (OUT / "metrics.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
follow = [json.loads((OUT / f"{s}.json").read_text()) for s in range(870100, 870112)]
raw = [r for result in follow for r in result["rows"]]
f = {}
for control in [None, 1]:
    block = {}
    for method in ["ML", "MAP", "ind", "joint", "missing", "do"]:
        arr = [r for r in raw if r["control"] == control and r["method"] == method]
        assert len(arr) == 12
        block[method] = np.array([r["kl"] for r in arr])
        f[f"{control}-{method}"] = {
            m: interval([r[m] for r in arr])
            for m in ["kl", "brier", "ece", "tail_log10", "event_mae"]
        }
        print(control, method, [v[0] for v in f[f"{control}-{method}"].values()])
    for other in ["ML", "ind", "joint", "missing", "do"]:
        key = f"{control}-MAP-minus-{other}"
        f[key] = interval(block["MAP"] - block[other])
        print(key, f[key])
f["cpu"] = sum(d["cpu"] for d in follow)
(OUT / "followup.json").write_text(json.dumps(f, indent=2, allow_nan=False))
