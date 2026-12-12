"""Reconstruct the manuscript inputs. Partner archive and two CSV paths as for c2_external."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.ear002.c2 import cross, out, save
from experiments.ear002.ea007f import panel


def verify(root, main, stress):
    hist = Path("results/EAR-002/ea007e")
    src = Path("results/EA007F")
    data = panel(main, stress)
    mask, h, index, ref = data[5:]
    assert np.array_equal(h[index], ref)
    f = np.load(src / "external.npz")
    assert np.array_equal(mask, f["stress"])
    for record in f["records"]:
        lab = record[-386:].astype(int)
        assert not mask[lab].any() and not (f["fold"][lab] == record[1]).any()
    g = f["group"][mask]
    losses = (f["p"][:, 0, mask, :] - (h[mask] >= 0.5)[None, :, None]) ** 2
    delta = losses[:, :, 5] - losses[:, :, 0]
    prompt = cross(np.array([delta[:, g == j].mean(1) for j in np.unique(g)]).T, 9050000)
    a = np.load(hist / "prospective/measurement/raw.npz")
    control = [
        np.mean([a[f"S{k}_{i}_16"][[2, 6, 8]] for i in range(32)], 0).tolist() for k in [0, 1]
    ]
    fit = json.loads((hist / "history/replay.json").read_text())["default"]
    e = json.loads((hist / "prospective/statistics.json").read_text())["primary"]["P4"]
    np.testing.assert_allclose(np.mean(e.pop("pair_effects")), e["left_mean"] - e["right_mean"])
    a = (
        pd.read_csv(src / "exact.csv")
        .query('copies>1 and cap==.25 and check=="none"')
        .pivot(index=["t", "r", "copies"], columns=["fitted", "repeated"], values="excess")
    )
    assert (a[0, 1] > a[1, 0]).sum() == 26
    results = root / "results/EA-007F"
    family = json.loads((results / "prospective_summary.json").read_text())["contrasts"]
    contrasts = json.loads((out / "contrasts.json").read_text())
    for i, (_key, r) in enumerate(family.items()):
        v = contrasts[["p1_diff_matrix", "p2_diff_vec", "p3_nll_diff_matrix", "p4_blocked"][i]]
        np.testing.assert_allclose(
            [*v, contrasts["holm"][i]],
            [r[k] for k in ["mean", "ci_lo", "ci_hi", "raw_p_primary", "holm_p"]],
            atol=1e-9,
        )
    for name in ["p3", "ladder"]:
        assert json.loads((out / (name + ".json")).read_text())["max_error"] < 1e-8
    cells = json.loads((results / "f2_overconfidence_results.json").read_text())["factorial_4way"]
    m = np.array(
        [
            [
                v["n32_clean"][k]["brier_mean"]
                for k in ["full__ci_naive", "cut__ci_naive", "cut__dep_aware", "cut__temp_soft"]
            ]
            for v in cells.values()
        ]
    )
    assert abs(2 * m[1, 1] - m[1, 2] - m[1, 0] - family["P2"]["mean"]) < 1e-9
    return dict(
        prompt=prompt,
        structural=control,
        trajectory=[[v["iteration"], v["ll"], v["brier"]] for v in fit],
        familiar=e,
        relative=-e["difference"] / e["right_mean"],
        binary=m.tolist(),
        stable=pd.read_csv(src / "stable.csv")
        .query('arm=="verbatim"')
        .groupby(["concentration", "averaged"])
        .nll.mean()
        .tolist(),
    )


if __name__ == "__main__":
    save("verified", lambda: verify(*map(Path, sys.argv[1:])))
