"""Render publication-style figures from persisted EA-005 summaries and simulator draws."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.robust_model_uncertainty import M27, M96, OUTER

COLORS = {"fixed_m27": "#9a5a3a", "trigger_uniform": "#687381", "lambda0.50_scaled": "#126c73",
          "m96_mean": "#aa6481", "privileged": "#596a2c"}
LABELS = {"fixed_m27": "Fixed M27", "trigger_uniform": "Triggered M96 (matched)", "lambda0.50_scaled": "Continuous M96",
          "m96_mean": "M96 posterior mean", "privileged": "True-risk reference"}
REGIMES = ["R0", "R1", "R2", "R3", "R4", "R5"]


def errors(center, intervals):
    low, high = np.asarray(intervals).T
    return np.asarray([np.maximum(center - low, 0), np.maximum(high - center, 0)])


def plot_support(root):
    fig, ax = plt.subplots(figsize=(8.5, 5), layout="constrained")
    families = [(M96[OUTER], "Drifted M96, 48 rows", "^", "#846a9e", 80),
                (M96[~OUTER], "Zero-drift M96, 48 rows", "s", "#126c73", 120),
                (M27, "M27, 27 rows", "+", "#1c3138", 65)]
    for grid, label, marker, color, size in families:
        xy = np.unique(grid[:, 1:3], axis=0)
        if marker == "^":
            jitter = 0.045
        elif marker == "s":
            jitter = -0.045
        else:
            jitter = 0
        ax.scatter(xy[:, 0] + jitter, xy[:, 1], marker=marker, s=size,
                   color=color, alpha=0.65, label=label)
    with np.load(root / "prospective/episode_outcomes_R3.npz", allow_pickle=False) as data:
        shifted = data["theta"]
    ax.scatter(shifted[:, 1], shifted[:, 2], s=9, color="#be642c", alpha=0.28,
               label=f"Historical off-grid R3, n={len(shifted)}")
    ax.set(xlabel="Stress rate", ylabel="Critical threshold",
           title="The expanded grid brackets some shifted coordinates")
    ax.text(0.02, 0.06, "R3 drift = 0.35; grid drift ∈ {0, 0.85}.\nSymbols project over gain; small offsets separate overlapping grids.",
            transform=ax.transAxes, fontsize=9, color="#374750", va="bottom")
    ax.legend(frameon=False, loc="upper right")
    return fig


def plot_coverage_and_operation(summary):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), layout="constrained")
    x = np.arange(len(REGIMES))
    keys = ("fixed_m27", "trigger_uniform", "lambda0.50_scaled")
    for key in keys:
        per_regime = [summary[r][key] for r in REGIMES]
        n = per_regime[0]["closed"]["n"]
        for axis, mode, field, ci_key in (
            (axes[0], "fixed", "full_envelope_coverage", "ci95"),
            (axes[1], "closed", "failure_rate", "failure_ci95"),
            (axes[2], "closed", "completion_rate", "completion_ci95"),
        ):
            records = [row[mode] for row in per_regime]
            if mode == "fixed":
                centers = np.array([row[field]["mean"] for row in records])
                intervals = [row[field][ci_key] for row in records]
            else:
                centers = np.array([row[field] for row in records])
                intervals = [row[ci_key] for row in records]
            axis.errorbar(x, centers, yerr=errors(centers, intervals), color=COLORS[key],
                          marker="o", lw=1.5, capsize=2.5, label=LABELS[key])
    for axis, title in zip(axes, ("Full-family envelope coverage", "Episode failure", "Episode completion"), strict=True):
        axis.set(xticks=x, xticklabels=REGIMES, ylim=(-0.035, 1.035), title=title, xlabel="Simulator regime")
        axis.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Fraction")
    axes[2].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Prospective robustness ladder  |  {n} paired episodes per regime  |  95% intervals")
    return fig


def plot_prior_and_utility(pilot, prospective):
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.7), layout="constrained")
    masses = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75]
    for rule, label, color in (("scaled", "Prior-scaled α", "#126c73"), ("shared", "Shared α", "#93652e")):
        methods = [pilot["R3"][f"lambda{m:.2f}_{rule}"]["fixed"] for m in masses]
        for axis, metric in zip(axes[:2], ("plausible_size", "false_veto"), strict=True):
            results = [method[metric] for method in methods]
            centers = np.array([result["mean"] for result in results])
            intervals = [result["ci95"] for result in results]
            axis.errorbar(masses, centers, yerr=errors(centers, intervals), marker="o",
                          lw=1.3, capsize=2.5, label=label, color=color)
            axis.set(xlabel="Outer prior mass", xticks=[.01, .10, .25, .50, .75])
    axes[0].set(title="Retained theories · R3 pilot", ylabel="Decision-weighted mean")
    axes[1].set(title="False vetoes · R3 pilot", ylabel="Fraction of all proposals")
    axes[0].legend(frameon=False, fontsize=8)
    for key, alt_low, alt_high in (("fixed_m27", "fixed_eta025", "fixed_eta10"),
                                  ("lambda0.50_scaled", "uniform_eta025", "uniform_eta10")):
        levels = [prospective["R3"][k]["closed"] for k in (alt_low, key, alt_high)]
        utility = np.array([item["utility"] for item in levels])
        fail = np.array([item["failure_rate"] for item in levels])
        axes[2].errorbar(utility, fail, xerr=errors(utility, [item["utility_ci95"] for item in levels]),
                         yerr=errors(fail, [item["failure_ci95"] for item in levels]),
                         color=COLORS[key], marker="o", capsize=2.5, lw=1.3, label=LABELS[key])
        for x, y, eta in zip(utility, fail, (".025", ".05", ".10"), strict=True):
            axes[2].annotate(eta, (x, y), xytext=(5, 7), textcoords="offset points", fontsize=8)
    axes[2].set(title="Risk and utility · prospective R3", xlabel="Mean net utility", ylabel="Episode failure rate")
    axes[2].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Prior, set threshold and operating point  |  95% intervals")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/EAR-002/ea005"))
    root = parser.parse_args().output
    pilot = json.loads((root / "pilot_summary.json").read_text())["regimes"]
    prospective = json.loads((root / "prospective_summary.json").read_text())["regimes"]
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#25363d", "text.color": "#25363d"})
    entries = {
        "support.png": (plot_support(root), ["prospective/episode_outcomes_R3.npz"]),
        "robustness_ladder.png": (plot_coverage_and_operation(prospective), ["prospective_summary.json"]),
        "prior_and_utility.png": (plot_prior_and_utility(pilot, prospective),
                                  ["pilot_summary.json", "prospective_summary.json"]),
    }
    manifest = {}
    for name, (fig, inputs) in entries.items():
        fig.savefig(figures / name, dpi=190, facecolor="white")
        plt.close(fig)
        input_hashes = {p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in inputs}
        manifest[name] = {"script": "experiments/ear002/plot_ea005.py", "inputs": input_hashes,
                          "sha256": hashlib.sha256((figures / name).read_bytes()).hexdigest()}
    atomic_write_json(figures / "figure_provenance_manifest.json", manifest)


if __name__ == "__main__":
    main()
