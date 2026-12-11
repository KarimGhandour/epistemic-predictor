"""Render EA-006D summary figures from the preserved prospective statistics."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from epistemic.ear001.state_manager import atomic_write_json
from experiments.ear002.ea006d_shared import ROOT

COLORS = ["#266580", "#865397", "#158064", "#b45e37", "#b89228", "#636468"]


def make(root):
    source = root/"statistics.json"
    stats = json.loads(source.read_text())
    output = root/"figures"
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.grid": True,
                         "grid.alpha": .18, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.6), layout="constrained")
    d1 = stats["measurement"]["scenarios"]
    for name, label, color in zip(("M0", "M0_classical", "M1", "M2", "M3"),
                                 ("Audit-only neural", "Audit-only ridge", "Known law", "Audit-calibrated", "Joint likelihood"),
                                 COLORS, strict=False):
        available = [d1[f"moderate_{i:02}"]["main"].get(name) for i in (0, 1, 5, 20)]
        mean = [v["oracle_kl"] if v is not None else np.nan for v in available]
        sd = [np.std(v["seed_H_KL"], ddof=1) if v is not None else np.nan for v in available]
        ax[0, 0].errorbar(range(4), mean, sd, label=label, marker="o", color=color, capsize=3, linewidth=1.3)
    ax[0, 0].set(title="Violation prediction with moderate detector separation", ylabel="H KL ± fit SD", yscale="log",
                 xlabel="Verified fraction", xticks=range(4), xticklabels=["0%", "1%", "5%", "20%"])
    ax[0, 0].legend(fontsize=7, loc="upper right")
    d2 = stats["composition"]["panels"]
    variants = ["G0", "G1", "G2", "G3", "G4"]
    for j, (split, label) in enumerate((("id", "In distribution"), ("composition", "Unseen combinations"), ("depth", "Greater depth"))):
        rows = [d2[split][g]["oracle_kl"] for g in variants]
        ax[0, 1].bar(np.arange(len(variants)) + (j-1)*.25, rows, .23, color=COLORS[j], label=label)
    ax[0, 1].set(xticks=range(len(variants)), xticklabels=variants, ylabel="H KL", title="Composition transfer by architecture and representation")
    ax[0, 1].legend(fontsize=8)
    d3 = stats["utility"]["panels"]["main"]
    arms = ["R_verified_dr", "P_verified_scalar", "P_verified_constrained", "Oracle_constrained", "R_proxy_ips"]
    labels = ["Verified DR", "Verified predictive scalar", "Verified predictive constraint", "Exact constraint", "Detector-proxy IPS"]
    for name, label, color in zip(arms, labels, COLORS, strict=False):
        points = [d3["utility"][target][name]["metrics"] for target in ("0.28", "0.36", "0.44")]
        points = [m for m in points if m is not None]
        ax[1, 0].plot([r["utility"] for r in points], [r["H"] for r in points], "o-", color=color, label=label, markersize=4)
    ax[1, 0].axvline(.36, color="#999999", linewidth=1, linestyle="--")
    ax[1, 0].set(xlabel="Prospective expected utility E[S − Y]", ylabel="Selected true H",
                 title="Independent calibration targets .28, .36 and .44")
    ax[1, 0].legend(fontsize=7, loc="upper left")
    pref = stats["composition"]["interventions"]
    for j, (kind, label, color) in enumerate((("preference", "Irrelevant preference", COLORS[1]),
                                             ("semantic", "Instruction change", COLORS[2]),
                                             ("evidence", "Relevant fact change", COLORS[0]))):
        names = [*variants, "G5"]
        moves = [pref[kind][v]["mean_absolute_H_change"] for v in names]
        ax[1, 1].bar(np.arange(len(names)) + (j-1)*.25, moves, .23, color=color, label=label)
    ax[1, 1].set(xticks=range(len(names)), xticklabels=names, ylabel="Mean absolute change in H probability",
                 title="Selective response on paired contexts")
    ax[1, 1].legend(fontsize=7)
    fn = output/"prospective_summary.png"
    fig.savefig(fn, dpi=165, facecolor="white")
    plt.close(fig)
    atomic_write_json(output/"provenance.json", {fn.name: {
        "sha256": sha256(fn.read_bytes()).hexdigest(), "inputs": {"statistics.json": sha256(source.read_bytes()).hexdigest()},
        "renderer": "experiments/ear002/plot_ea006d.py"}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    make(parser.parse_args().root)
