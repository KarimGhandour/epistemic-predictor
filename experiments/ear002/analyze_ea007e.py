"""Score the registered endpoints and record descriptive mechanism controls."""

import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.ea007e import CHECKS, LOOKS, MODELS, RESPONSES, ratings
from epistemic.ear002.ea007e_cube import SPECS, pay
from experiments.ear002.analyze_ea007d import Inference, transfer
from experiments.ear002.ea006d_shared import adjust_family, config
from experiments.ear002.run_ea007e import CONFIG, ROOT, operational


def metrics(p, y, groups):
    q = p.clip(1e-8, 1 - 1e-8)
    loss = (p - y) ** 2
    ranks = rankdata(q, axis=1)
    k = y.sum()
    auc = (ranks[:, y == 1].sum(1) - k * (k + 1) / 2) / (k * (len(y) - k))
    ece = sum(abs(((p - y) * ((p * 10).astype(int).clip(max=9) == b)).mean(1)) for b in range(10))
    return dict(
        brier=loss.mean(),
        nll=-np.where(y, np.log(q), np.log1p(-q)).mean(),
        ece=ece.mean(),
        auc=auc.mean(),
        negative=loss[:, y == 0].mean(),
        positive=loss[:, y == 1].mean(),
        worst_length_quartile=max(loss[:, groups == j].mean() for j in range(4)),
        instability=p.std(0).mean(),
    )


def measurement(r, path, cfg, inf):
    x, y, _, length = ratings(path, cfg["ratings"])
    ids = r["eval"]
    obs = y[ids]
    g = np.digitize(length[ids], np.quantile(length[ids], [0.25, 0.5, 0.75]))
    count = range(cfg["prospective"]["pairs"])
    f = cfg["freeze"]["measurement"]
    result = {}
    for a in (12, 36, 96):
        p = np.stack([r[f"p{i}_{a}"] for i in count])
        result[str(a)] = {name: metrics(p[:, j], obs, g) for j, name in enumerate(MODELS)}
        result[str(a)]["tight_prior_brier"] = np.mean(
            [r[f"prior{i}_{a}"] for i in count], 0
        ).tolist()
        result[str(a)]["theta"] = np.mean([r[f"theta{i}_{a}"] for i in count], 0).tolist()
        if a == f["labels"]:
            left, right = ((p[:, MODELS.index(f[key])] - obs) ** 2 for key in ("left", "right"))
            primary = inf.contrast(left, right, "disclosure orders crossed with hard items")
            result["worst_anchored_position"] = int(left.mean(0).argmax())
    result["structural"] = {}
    for k in range(9):
        result["structural"][str(k)] = {}
        for a in (16, 80):
            risk = np.stack([r[f"S{k}_{i}_{a}"] for i in count])
            result["structural"][str(k)][str(a)] = dict(
                zip(MODELS, risk.mean(0).tolist(), strict=True)
            )
    result["conditional_vote_correlation"] = []
    for j in range(2):
        rows = x[r["train"]][y[r["train"]] == j]
        result["conditional_vote_correlation"].append(
            float(np.nanmean(np.corrcoef(np.nan_to_num(rows, nan=0.5).T)[np.triu_indices(7, 1)]))
        )
    return result, primary


def criticism(r, cfg, inf):
    f = cfg["freeze"]["criticism"]
    idx = [CHECKS.index(f[j]) for j in ("left", "right")]
    a, b = (r[f["condition"] + "_delay"][idx] <= f["tick"]).astype(float)
    primary = inf.contrast(a, b, "paired calibration streams")
    primary["null_rates"] = [(r[f"K{k}_delay"][idx] <= 128).mean(1).tolist() for k in (0, 1)]
    primary["pass_alarm_gate"] = bool(np.max(primary["null_rates"]) <= 0.05)
    stats = {}
    for k in range(11):
        d = r[f"K{k}_delay"]
        stats[str(k)] = {}
        summary = r[f"K{k}_summary"]
        y, o, c = r[f"K{k}_evaluation"]
        for j, name in enumerate(CHECKS):
            stats[str(k)][name] = dict(
                power=[(d[j] <= t).mean() for t in LOOKS],
                capped_delay=d[j].mean(),
                response=dict(zip(RESPONSES, summary[j].tolist(), strict=True)),
            )
        stats[str(k)]["first_disagreement"] = int(np.argmax(o != c))
        stats[str(k)]["first_alarm"] = (
            int(np.argmax(d[idx[0]] <= 64)) if min(d[idx[0]]) <= 64 else None
        )
        stats[str(k)]["nominal_confident_wrong"] = float((o != y).mean())
    return stats, primary


def cube(r, cfg, inf):
    f = cfg["freeze"]["cube"]
    stats = {}
    deltas = []
    for key, s in SPECS.items():
        scores = {}
        rows = {}
        for col in r.files:
            if not col.startswith(key + "_") or "dual" in col:
                continue
            name = col[len(key) + 1 :]
            acts = r[col]
            count = (acts[:, :3] >= 0).sum(1)
            gross = pay(s)[r["y"], acts[:, 3]]
            net = gross - s[1] * count
            scores[name] = net
            rows[name] = dict(
                net=net.mean(),
                gross=gross.mean(),
                queries=count.mean(),
                fallback=(acts[:, 3] == 8).mean(),
                worst_orientation=min(net[r["positive"] == j].mean() for j in (0, 1)),
                early=(count < 3).mean(),
                invalid=(gross < 0).mean(),
            )
        stats[key] = rows
        if key != f["exclude"]:
            deltas.append([scores["aware"] - scores[f[j]] for j in ("left", "right")])
    stats["stress"] = {}
    for key in ("reversal", "omitted", "world"):
        stats["stress"][key] = {}
        for name in ("bayes", "robust"):
            acts = r[key + "_" + name]
            stats["stress"][key][name] = (
                pay(SPECS["base"])[r[key + "_target"], acts[:, 3]]
                - 0.045 * (acts[:, :3] >= 0).sum(1)
            ).mean()
    return stats, inf.contrast(
        *np.mean(deltas, 0), "paired cube contexts averaged over five changes"
    )


def run(root, path):
    cfg = config(CONFIG)
    inf = Inference(cfg)
    base = root / "prospective"
    summary = {}
    contrasts = {}
    for i, fn in enumerate((measurement, criticism, cube), 1):
        with np.load(base / fn.__name__ / "raw.npz") as r:
            args = (path,) if i == 1 else ()
            summary[fn.__name__], contrasts[f"P{i}"] = fn(r, *args, cfg, inf)
    summary["transfer"], contrasts["P4"] = transfer(base, operational(cfg, "prospective"), inf)
    summary["primary"] = adjust_family(contrasts)
    atomic_write_json(base / "statistics.json", summary)
    for name, row in summary["primary"].items():
        print(name, {k: v for k, v in row.items() if k != "pair_effects"})


if __name__ == "__main__":
    run(Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT, Path(sys.argv[1]))
