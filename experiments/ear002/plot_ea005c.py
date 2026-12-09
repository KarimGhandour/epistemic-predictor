"""Plot identifiability, diagnostic timing, and downstream intervention results."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from epistemic.ear001.state_manager import atomic_write_json
from experiments.ear002.run_ea005c import ROOT

COLORS = {"outlier": "#955738", "no_recent": "#106b70", "no_boundary": "#106b70",
          "full": "#3d5794", "global": "#8262a2", "context": "#65727c", "R2": "#126e72",
          "R4": "#bd6336", "R5": "#775398"}
NAMES = {"outlier": "Historical outlier", "no_recent": "Selected material", "no_boundary": "Selected critical",
         "full": "Full action-conditioned", "global": "Global-only", "context": "Stress/action/time"}


def identifiability(root):
    with np.load(root / "initial_observables.npz", allow_pickle=False) as data:
        stress, truth, full = data["stress"], data["truth"], data["full"]
    fig, axes = plt.subplots(1, 2, figsize=(10.9, 4.1), layout="constrained")
    j = 1  # MAINTAIN
    order = np.argsort(stress)
    axes[0].plot(stress[order], full[order, j], color="#202a32", lw=1.8, label="Shared M96 full envelope")
    for i, regime in enumerate(("R2", "R4", "R5")):
        axes[0].scatter(stress, truth[:, i, j], s=16, alpha=.72, color=COLORS[regime], label=regime + " true risk")
    axes[0].axhline(.05, color="#9c7e42", ls="--", lw=1, label="eta .05")
    axes[0].set(xlabel="Identical observable reset stress (paired)", ylabel="One-action harm probability",
                title=f"Same observation, different risk  |  {len(stress)} seeds")
    axes[0].legend(frameon=False, fontsize=8)
    j0 = 0
    regs = ["R2", "R4", "R5"]
    axes[1].bar(regs, truth[j0, :, j], color=[COLORS[r] for r in regs], width=.55)
    axes[1].axhline(full[j0, j], color="#202a32", lw=1.5, label=f"Shared envelope {full[j0, j]:.3f}")
    axes[1].axhline(.05, color="#9c7e42", ls="--", lw=1, label="eta .05")
    for i, value in enumerate(truth[j0, :, j]):
        axes[1].text(i, value + .0015, f"{value:.3f}", ha="center", fontsize=9)
    axes[1].set(title="MAINTAIN at one paired reset", ylabel="True conditional risk", ylim=(0, .083))
    axes[1].legend(frameon=False, loc="upper left", fontsize=8)
    return fig


def detection(diagnostics):
    primary = diagnostics["primary_R4_R5"]
    fig, axes = plt.subplots(2, 2, figsize=(11.9, 8.2), layout="constrained")
    prefixes = ("t0", "t1", "t2", "t3plus")
    for index, (target, best) in enumerate((("material", "no_recent"), ("critical", "no_boundary"))):
        axis = axes[index, 0]
        methods = (best, "context", "global", "outlier")
        for name in methods:
            item = primary["targets"][target]["methods"][name]
            curve = item["pr_curve"]
            axis.step(curve["recall"], curve["precision"], where="post", lw=1.35,
                      color=COLORS[name], label=f"{NAMES[name]} ({item['ap']:.2f})")
        base_rate = primary["targets"][target]["methods"][best]["prevalence"]
        axis.axhline(base_rate, color="#222222", linestyle=":", label=f"Base rate {base_rate:.2f}")
        axis.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision", title=f"{target.title()} misses")
        axis.legend(frameon=False, fontsize=8)
        axis = axes[index, 1]
        for name in methods:
            values = [primary["prefix"][prefix]["targets"][target]["methods"][name] for prefix in prefixes]
            points = [v["ap"] if v["ap"] is not None else np.nan for v in values]
            axis.plot(range(len(prefixes)), points, marker="o", lw=1.35, label=NAMES[name], color=COLORS[name])
        base = [
            primary["prefix"][p]["targets"][target]["methods"][best]["prevalence"] for p in prefixes
        ]
        axis.plot(range(len(prefixes)), base, color="#222222", linestyle=":", label="Prefix base rate")
        sizes = [primary["prefix"][p]["n_episodes"] for p in prefixes]
        labels = [f"{prefix}\n{n} episodes" for prefix, n in zip(("0", "1", "2", "≥3"), sizes, strict=True)]
        axis.set(xticks=range(len(prefixes)), xticklabels=labels,
                 xlabel="Previous transitions (live episodes)", ylabel="Average precision", ylim=(0, 1.02))
        axis.legend(frameon=False, fontsize=8)
    fig.suptitle("Common-decision detection on fresh R4/R5 episodes")
    return fig


def timing(diagnostics):
    fig, axes = plt.subplots(1, 2, figsize=(12.1, 4.7), layout="constrained")
    primary = diagnostics["primary_R4_R5"]["targets"]
    control = diagnostics["controls_R0_R1_R2"]["targets"]
    chosen = ("no_boundary", "full", "global", "outlier")
    points = ("0.05", "0.1", "0.2")
    for name in chosen:
        arm = primary["critical"]["methods"][name]["operating_points"]
        ref = control["critical"]["methods"][name]["operating_points"]
        axes[0].plot([ref[k]["episode_any_alarm"]["mean"] for k in points],
                     [arm[k]["episode_timely_detection"]["mean"] for k in points],
                     marker="o", color=COLORS[name], label=NAMES[name])
    axes[0].set(xlabel="Supported-control episode alarm fraction", ylabel="Timely critical detection",
                title="Threshold operating points (5%, 10%, 20% targets)", xlim=(0, .31), ylim=(0, 1.02))
    axes[0].legend(frameon=False, fontsize=8)
    categories = ("Strictly earlier", "At decision", "After decision", "Never alerted")
    palette = ("#116e73", "#52a4a1", "#e0a251", "#aeb9bb")
    totals = np.array([
        primary["critical"]["methods"][name]["operating_points"]["0.1"]["episode_status_counts"][1:]
        for name in chosen
    ])
    fractions = totals / totals.sum(axis=1, keepdims=True)
    for j, label in enumerate(categories):
        left = fractions[:, :j].sum(axis=1)
        axes[1].barh(range(len(chosen)), fractions[:, j], left=left, color=palette[j], label=label)
    axes[1].set(yticks=range(len(chosen)), yticklabels=[NAMES[name] for name in chosen],
                xlim=(0, 1), xlabel="Fraction of episodes with a critical miss", title="First alert vs first critical miss")
    axes[1].invert_yaxis()
    axes[1].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.18), ncol=2)
    fig.suptitle("A detectable miss only helps if an alert arrives in time")
    return fig


def operational(stats):
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 4.3), layout="constrained")
    names = {"m96": "M96", "historical": "Historical alarm", "diagnostic": "Selected alarm",
             "fixed_margin": "Fixed margin", "random": "Random alarm", "always_stop": "Always stop"}
    for axis, regime in zip(axes, ("R4", "R5"), strict=True):
        for index, (method, v) in enumerate(stats[regime].items()):
            failure = v["failures"]["rate"]
            interval = v["failures"]["ci95"]
            axis.errorbar(v["mean_utility"], failure,
                          yerr=[[max(0, failure - interval[0])], [max(0, interval[1] - failure)]],
                          fmt=["o", "s", "^", "D", "v", "P"][index], capsize=2, color=f"C{index}",
                          label=names[method])
        axis.set(xlabel="Mean episode utility", ylabel="Failure rate", title=f"{regime}  |  100 seed-paired episodes")
        axis.grid(alpha=.2)
    axes[1].legend(frameon=False, fontsize=8)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    root = parser.parse_args().output
    figdir = root / "figures"
    figdir.mkdir(exist_ok=True)
    stats = json.loads((root / "statistics.json").read_text())
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    figures = {
        "initial_ambiguity.png": (identifiability(root), ["initial_observables.npz"]),
        "diagnostic_performance.png": (detection(stats["diagnostics"]), ["statistics.json"]),
        "detection_timing.png": (timing(stats["diagnostics"]), ["statistics.json", "calibration.json"]),
        "operational_effects.png": (operational(stats["operational"]), ["statistics.json"]),
    }
    manifest = {}
    for filename, (figure, sources) in figures.items():
        path = figdir / filename
        figure.savefig(path, dpi=190, bbox_inches="tight")
        plt.close(figure)
        manifest[filename] = {
            "script": "experiments/ear002/plot_ea005c.py",
            "input_sha256": {source: hashlib.sha256((root / source).read_bytes()).hexdigest() for source in sources},
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    atomic_write_json(figdir / "provenance.json", manifest)


if __name__ == "__main__":
    main()
