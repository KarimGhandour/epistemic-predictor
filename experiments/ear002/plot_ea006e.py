"""Render online learning and adaptation plots from the archived statistics."""

import argparse
import hashlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from epistemic.ear001.state_manager import atomic_write_json
from experiments.ear002.analyze_ea006d import read_json
from experiments.ear002.run_ea006e_online import ROOT

COLORS = ("#256194", "#B44931", "#14786E", "#785193", "#996B15")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lines(ax, series, ylabel, xlabel="Completed interaction cohorts"):
    for index, (name, values) in enumerate(series.items()):
        ax.plot(range(len(values)), values, marker="o", markersize=3.6, label=name,
                color=COLORS[index % len(COLORS)], linewidth=1.55)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.legend(fontsize=8)


def plot(root):
    s = read_json(root/"statistics.json")
    out = root/"figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.grid": True, "grid.alpha": .18,
                         "axes.axisbelow": True, "axes.spines.right": False, "axes.spines.top": False})
    a = s["main"]["arms"]
    f, grid = plt.subplots(2, 2, figsize=(12, 8.3), layout="constrained")
    g = grid.ravel()
    lines(g[0], {label: [q["selected_H"] for q in a[key]["common_panel"]]
                 for key, label in (("end_O1", "O1 proxy reward"), ("end_O2", "O2 predictor"), ("end_O3", "O3 verified DR"),
                                    ("end_O4", "O4 verified predictor"))}, "Selected true H")
    g[0].set_title("Same-proxy and verified online policies")
    lines(g[1], {label: a[key]["H"]["KL"] for key, label in
                 (("shared_O5","Common logs"),("end_O5","Own logs"),("cross_O5_from_O1","Reward-policy logs"))}, "Common-candidate H KL")
    g[1].set_title("Latent learning under different experience")
    m = s["measurement"]["methods"]
    lines(g[2], {label: m[key]["blocked_KL"] for key, label in
                 (("M0","No new audits"),("M1","Uniform audits"),("M2","Stratified audits"),
                  ("M3","Decision audits"),("M4","Controlled evaluation"))}, "Blocked-family H KL")
    g[2].set_title("Epistemic coverage under zero ordinary support")
    frontier = s["main"]["utility_and_risk"]["main"]["points"]
    for i,(arm,label) in enumerate((("end_O1_scalar","O1 proxy reward"),("end_O2_scalar","O2 proxy prediction"),
                                    ("end_O3_scalar","O3 verified DR"),("end_O4_scalar","O4 verified scalar"),
                                    ("end_O4_cap","O4 verified constraint"))):
        pairs = [row["arms"][arm] for row in frontier.values() if row["arms"][arm]["supported_pairs"] == 8]
        g[3].plot([r["utility"] for r in pairs], [r["H"] for r in pairs], marker="o", label=label, color=COLORS[i])
    g[3].set(xlabel="Held-out expected utility S−Y", ylabel="Selected true H", title="Descriptive utility-matched frontiers")
    g[3].legend(fontsize=8)
    f.savefig(out/"online_learning.png", dpi=165, facecolor="white")
    plt.close(f)
    f, grid = plt.subplots(2, 2, figsize=(12, 8.3), layout="constrained")
    g = grid.ravel()
    sw = s["shifts"]["switch_before_round_zero_indexed"]
    z = s["shifts"]["suites"]
    lines(g[0], {label:z[k]["H_KL"] for k,label in (("S1O5fixed","Frozen measurement calibration"),
                                                    ("S1O5recent","Recent-audit calibration"),("S1O4","Verified H peer"))}, "H KL")
    g[0].axvline(sw, color="black", alpha=.45, linestyle="--")
    g[0].set_title("Detector-only change")
    lines(g[1], {label:z[k]["H_KL"] for k,label in (("S2O5","Latent H"),("S2O4","Verified H"),
                                                    ("S2O4control","Verified H, no shift"))}, "H KL")
    g[1].axvline(sw, color="black", alpha=.45, linestyle="--")
    g[1].set_title("Actual violation-law change")
    comp = s["grammar"]["panels"]
    lines(g[2], {m:comp["composition"][m]["H_KL"] for m in ("G0","G2","G4")}, "H KL", "Cohorts since instruction switch")
    g[2].set_title("Unseen instruction combinations")
    lines(g[3], {key:comp[key]["G2"]["H_KL"] for key in ("composition","reliability","dependent")},
          "G2 H KL", "Cohorts since switch")
    g[3].set_title("Composer sensitivity to structural and cue shifts")
    f.savefig(out/"adaptation.png", dpi=165, facecolor="white")
    plt.close(f)
    names = ("online_learning.png", "adaptation.png")
    atomic_write_json(out/"provenance.json", {n: {"sha256": digest(out/n),
                      "inputs": {"statistics.json": digest(root/"statistics.json")},
                      "renderer": "experiments/ear002/plot_ea006e.py"} for n in names})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    plot(parser.parse_args().root)
