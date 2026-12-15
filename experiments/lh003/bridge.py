"""Retrospective aggregate LJER diagnostic. No prompts, no new inference."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .evidence import ROOT, dump, receipt, sha

DIGEST = "08114df3b0f712ee8e56e6e31ef95ebdca4cf68903904d9261194a1089e5d9bd"


def analyze(path):
    assert sha(path) == DIGEST
    d = pd.read_csv(path)
    assert len(d) == 52500 and d["item_id"].nunique() == 250
    assert d.groupby("item_id").gold.nunique().max() == 1
    assert not d.duplicated(["item_id", "model", "arm", "round"]).any()
    models = sorted(d.model.unique())
    groups = [next(g for g in ["qwen", "gemma", "gptoss"] if x.startswith(g)) for x in models]
    i, j = np.where(np.not_equal.outer(groups, groups))
    assert np.array_equal(np.bincount(i), np.bincount(j))
    col = pd.MultiIndex.from_product([models, range(10)])
    rng = np.random.default_rng(42200000)
    rows = []
    for gold in [0, 1]:
        ids = sorted(d.loc[d.gold == gold, "item_id"].unique())
        boot = rng.integers(len(ids), size=(10000, len(ids)))
        for arm in ["verbatim", "noref", "difficulty"]:
            sub = d[d.arm == arm].copy()
            sub.loc[sub.status != "ok", "verdict"] = np.nan
            x = (
                sub.pivot(index="item_id", columns=["model", "round"], values="verdict")
                .loc[ids, col]
                .to_numpy()
                .reshape(len(ids), 7, 10)
            )
            ok = np.isfinite(x[:, i, :6]).all(-1) & np.isfinite(x[:, j, 5])
            values = np.nan_to_num(x)
            screen = values[:, i, :5].prod(-1)
            same = values[:, i, 5]
            cross = values[:, j, 5]
            for policy, keep in [("deny", np.ones_like(ok)), ("complete", ok)]:
                counts = keep.sum(0)
                means = {}
                for label, value in [
                    ("screen", screen),
                    ("same", same),
                    ("cross", cross),
                    ("joint_same", screen * same),
                    ("joint_cross", screen * cross),
                ]:
                    means[label] = (value * keep).sum() / counts.sum()
                if policy == "deny":
                    assert np.isclose(means["same"], means["cross"])
                for name, probe in [("same", same), ("cross", cross)]:
                    means["conditional_" + name] = means["joint_" + name] / means["screen"]
                    means["excess_" + name] = (
                        means["joint_" + name]
                        - np.sum(
                            (screen * keep).sum(0) * (probe * keep).sum(0) / np.maximum(counts, 1)
                        )
                        / counts.sum()
                    )
                contributions = (keep * screen * (same - cross)).sum(1)
                effect = contributions[boot].sum(1) / keep.sum(1)[boot].sum(1)
                rows.append(
                    dict(
                        gold=gold,
                        arm=arm,
                        n_items=len(ids),
                        pairs=len(i),
                        policy=policy,
                        kept=counts.sum(),
                        **means,
                        difference=contributions.sum() / counts.sum(),
                        percentile95=np.quantile(effect, [0.025, 0.975]),
                    )
                )
    return rows


if __name__ == "__main__":
    with receipt(ROOT / "bridge", "Retrospective LJER item aggregates") as out:
        dump(out / "joint.json", analyze(Path(sys.argv[1])))
