import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr, ttest_1samp

p = Path("results/lh002")


def opt(h, seeds):
    rows = []
    for s in seeds:
        j = json.loads((p / f"opt{s}-{h}.json").read_text())
        r = {v["method"]: v for v in j["rows"]}

        def best(prefix, n, suffix="", r=r):
            return max(
                [r.get(f"{prefix}{i}{suffix}", r[f"{prefix}{i}"]) for i in range(n)],
                key=lambda x: x["score"],
            )

        d = best("D", 4, "@90")
        rows.append(
            [
                d,
                best("D", 4),
                best("N", 4, "@90"),
                best("N", 4),
                best("N", 8, "@90"),
                r["N" + str(j["neon_pre"])],
                best("N", 8),
                r["C" + d["method"][:2]],
                r["B"],
                r["NC"],
                best("LD", 4),
                best("RD", 4),
                r["D0"],
                r["MD0"],
                r["LD0"],
                r["RD0"],
                r["S"],
                r["LS"],
            ]
        )
        print(
            s,
            "pre/post",
            rows[-1][5]["method"],
            rows[-1][6]["method"],
            "delta",
            np.diff(np.load(p / f"trace{s}-{h}.npz")[rows[-1][6]["method"]][-2:, 0])[0],
        )
    print(
        "strong",
        h,
        len(seeds),
        "mean LL, max parameter error, marginal KL, event KL, composition KL, lag KL, test LL",
    )
    for key, col in zip(
        "D90 D400 N4@90 N4 N8@90 Npre N8 continue BFGS Ncontinue L4 R4 D0 regEM0 L0 regL0 spectral spectralL".split(),
        zip(*rows, strict=False),
        strict=True,
    ):
        print(
            key,
            *np.round(
                np.mean(
                    [
                        [
                            v[k]
                            for k in [
                                "train",
                                "max_error",
                                "kl",
                                "event",
                                "kl_comp",
                                "kl_lag",
                                "ll",
                            ]
                        ]
                        for v in col
                    ],
                    0,
                ),
                6,
            ),
        )


def measurements():
    def read(m, r, f):
        return json.load(gzip.open(p / f"m{m}-{r}-{f}.json.gz"))["models"]

    keys = list(read(4, "ind", 0))
    print(keys)
    for file in sorted(p.glob("m*.gz")):
        v = json.load(gzip.open(file))["models"]
        print(file.stem, *np.round([np.mean(z["kl"]) for z in v.values()], 4))

    def diff(r, a, b):
        v = read(4, r, 0)
        return np.subtract(v[a]["kl"], v[b]["kl"])

    tests = [
        diff("exact", "exact", "ind"),
        np.mean([diff(r, "joint", "exact") for r in ["noisy", "star", "cluster"]], 0),
    ]
    ps = [ttest_1samp(z, 0).pvalue for z in tests]
    for z, pval in zip(tests, ps, strict=True):
        print(
            "effect",
            z.mean(),
            ttest_1samp(z, 0).confidence_interval(),
            "Holm",
            min(1, max(2 * min(ps), pval)),
        )


def phase():
    with gzip.open(p / "phase.csv.gz", "rt") as f:
        rows = list(csv.DictReader(f))
    d = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    sel = d["num"] > 0
    for name, i in [
        ("all", np.ones(len(sel), bool)),
        ("supported", sel),
        ("correct", sel & (d["bad"] == 0)),
        ("wrong", sel & (d["bad"] == 1) & (d["rho"] > 0)),
        ("unsupported", ~sel),
    ]:
        print(name, "MAE", d["error"][i].mean(), "shift", d["shift"][i].mean())
        for k in "fisher profile bootstrap ensemble entropy disagreement count".split():
            x = d[k][i]
            print(
                k,
                *np.round(
                    [
                        spearmanr(x, d[y][i]).statistic
                        if np.ptp(x) > 1e-12 and np.ptp(d[y][i]) > 1e-12
                        else np.nan
                        for y in ["error", "transition_error", "instability", "shift"]
                    ],
                    3,
                ),
            )
    # calibrate predictive absolute error by decile bins on half of design cells
    train = d["cell"] % 4 < 2
    for k in "fisher profile bootstrap ensemble entropy disagreement count".split():
        b = np.digitize(d[k], np.unique(np.quantile(d[k][train], np.arange(0.1, 1, 0.1))))
        forecast = np.array(
            [
                d["error"][train & (b == j)].mean()
                if (train & (b == j)).any()
                else d["error"][train].mean()
                for j in range(11)
            ]
        )[b]
        print(k, "held MAE forecast RMSE", np.sqrt(np.mean((forecast - d["error"])[~train] ** 2)))
    for g in [0.025, 0.3]:
        for n in [80, 800]:
            for a in [0, 0.02, 0.2]:
                i = (
                    sel
                    & (d["gap"] == g)
                    & (d["n"] == n)
                    & (d["anchors"] == a)
                    & (d["bad"] == 0)
                    & (d["action"] == 1)
                )
                print(g, n, a, d["error"][i].mean(), np.mean(d["error"][i] < 0.05))


if __name__ == "__main__":
    opt(0, [11, 19, 23])
    for h in range(2):
        opt(h, [11, 19, 23, 29, 31, 43])
    measurements()
    phase()


def extra():
    for file in sorted(p.glob("prior*.gz")):
        print(
            file.name, "fixed mass KL", np.mean(json.load(gzip.open(file))["models"]["joint"]["kl"])
        )
    rows = json.loads((p / "scale.json").read_text())
    for n in [1536, 12288]:
        a = [x["kl"] for x in rows if x["size"] == n]
        print(n, "privileged start mean median", np.mean(a), np.median(a))
    rows = json.loads((p / "candidate.json").read_text()).values()
    print(
        "candidate fits",
        len(rows),
        "train CPU",
        sum(v["cpu"] for row in rows for v in row.values()),
    )
    for mode in ["tree", "chain", "loop", "changed"]:
        for name in ["joint", "reduced", "independent"]:
            print(
                mode,
                name,
                "KL,true,estimated,MAE,CPU",
                np.mean(
                    [
                        [r[name][mode][k] for k in ["kl", "true", "estimated", "mae", "cpu"]]
                        for r in rows
                    ],
                    0,
                ),
            )
        if mode == "tree":
            z = [r["reduced"][mode]["kl"] - r["joint"][mode]["kl"] for r in rows]
            test = ttest_1samp(z, 0)
            print("primary", np.mean(z), test.confidence_interval(), test.pvalue)


if __name__ == "__main__":
    extra()
