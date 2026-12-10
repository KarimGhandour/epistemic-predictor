"""EA-005D figures rendered only from archived numerical evidence."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from epistemic.ear001.state_manager import atomic_write_json
from experiments.ear002.run_ea005d import ROOT

REGIMES = ("R2", "R3", "R4", "R5")
COLORS = ("#126d72", "#62558b", "#b26a38", "#68777b", "#ac5374", "#477f57")
METHODS = ("fixed", "retained_dynamic_0.25", "retained_spend_0.40", "margin_spend_0.40",
           "full_spend_0.25", "oracle_spend_0.05")
LABELS = ("Fixed M96", "Dynamic M96 .25", "Capped M96 .40", "Margin .40", "Full envelope .25", "Oracle .05")


def fail_utility(ax, methods, data, labels):
    for name, label, color in zip(methods, labels, COLORS, strict=True):
        entry = data[name]
        p = entry["fail"] / entry["n"]
        lo, hi = entry["failure_ci95"]
        u = entry["utility"]["mean"]
        left, right = entry["utility"]["ci95"]
        ax.errorbar(u, p, xerr=[[max(u-left, 0)], [max(right-u, 0)]],
                    yerr=[[max(p-lo, 0)], [max(hi-p, 0)]], marker="o", ms=4, lw=1,
                    c=color, capsize=2, label=label)
    ax.set(xlabel="Mean net utility", ylabel="Episode harm")
    ax.grid(alpha=.2)


def sequential(stats):
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.9), layout="constrained")
    for ax, regime in zip(axes[:, :2].ravel(), REGIMES, strict=True):
        fail_utility(ax, METHODS, stats[regime], LABELS)
        ax.set_title(regime)
    axes[0, 1].legend(frameon=False, fontsize=7, loc="best")
    for ax, regime in zip(axes[:, 2], ("R4", "R5"), strict=True):
        for name, label, color in zip(METHODS, LABELS, COLORS, strict=True):
            m = stats[regime][name]
            ax.scatter(m["charges"]["mean"], m["true_hazard"]["mean"], color=color, s=28, label=label)
        axis_max = max(max(stats[regime][name]["charges"]["mean"], stats[regime][name]["true_hazard"]["mean"])
                       for name in METHODS)
        ax.plot([0, axis_max], [0, axis_max], ls="--", lw=1, color="#969ea0")
        ax.set(title=f"{regime} risk accounting", xlabel="Mean charged risk / episode",
               ylabel="Mean oracle hazard / episode")
        ax.grid(alpha=.2)
    fig.suptitle("Paired prospective risk–utility operating points  |  480 episodes per regime  |  95% intervals")
    return fig


def exposure(historical, stats):
    fig, axes = plt.subplots(1, 3, figsize=(13.7, 4.55), layout="constrained")
    historical_methods = ("m96", "diagnostic", "fixed_margin")
    for j, regime in enumerate(("R4", "R5")):
        for i, name in enumerate(historical_methods):
            x = i + j * 4
            row = historical[regime][name]
            axes[0].bar(x, row["critical_hazard_sum"], color="#b66741", width=.68)
            axes[0].bar(x, row["noncritical_hazard_sum"], color="#4d898d", width=.68,
                        bottom=row["critical_hazard_sum"])
            axes[0].scatter(x, row["failures"], marker="D", s=22, color="#222222", zorder=3)
    axes[0].set(xticks=[0, 1, 2, 4, 5, 6],
                xticklabels=["M96", "Alarm", "Margin"] * 2, title="Historical exposure and harm",
                ylabel="Total hazard (stack) or failures (diamond)", xlabel="R4 policy                         R5 policy")
    axes[0].text(.03, .96, "Brown: critical hazard", transform=axes[0].transAxes, color="#994b2d",
                 fontsize=8, va="top")
    policy_set = ("fixed", "retained_dynamic_0.25", "margin_spend_0.40", "oracle_spend_0.05")
    xlabels = ("Fixed", "Dynamic", "Margin", "Oracle")
    for j, regime in enumerate(("R4", "R5")):
        x = np.arange(len(policy_set)) + (j - .5) * .32
        rows = [stats[regime][name] for name in policy_set]
        vals = [m["critical"]["rate"] for m in rows]
        axes[1].bar(x, vals, .30, color=COLORS[j], label=regime)
        ratios = [m["budget_blocked_stop"] / m["n"] for m in rows]
        axes[2].bar(x, ratios, .30, color=COLORS[j], label=regime)
    axes[1].set(xticks=range(len(xlabels)), xticklabels=xlabels,
                title="Decision-critical controls", ylabel="Fraction of executed controls")
    axes[2].set(xticks=range(len(xlabels)), xticklabels=xlabels,
                title="Stops attributable to allocation", ylabel="Fraction of episodes")
    axes[1].legend(frameon=False)
    for axis in axes:
        axis.grid(axis="y", alpha=.2)
    return fig


def information(binary, stats, probes):
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4), layout="constrained")
    for i, (name, row) in enumerate(binary["measurements"].items()):
        axes[0].scatter(row["joint_world_information_bits"], row["net_evsi"], s=45, color=COLORS[i])
        axes[0].annotate(name.replace("_", " "), (row["joint_world_information_bits"], row["net_evsi"]),
                         xytext=(3, 6), textcoords="offset points", fontsize=8)
    axes[0].axhline(0, color="#7e898f", ls="--")
    axes[0].set(title="Analytical two-world reference", xlabel="Information about world (bits)",
                ylabel="Net decision value", xlim=(-.05, 1.27), ylim=(-.023, .040))
    for i, regime in enumerate(("R2", "R4", "R5")):
        rows = probes[regime]["dynamics"]
        axes[1].plot([float(k) for k in rows],
                     [p["mean_high_drift_posterior"] for p in rows.values()],
                     marker="o", color=COLORS[i], label=regime)
    axes[1].axhline(.5, color="#7e898f", ls="--")
    axes[1].set(title="Reset probe evidence", xlabel="Dynamics measurement noise",
                ylabel="Mean posterior P(grid drift > 1.0)")
    axes[1].legend(frameon=False, fontsize=8)
    names = ("extended_none_0.40", "blind_0.40", "dynamics_0.40", "dynamics_0.40_noise0.40",
             "dynamics_0.40_noise0.80", "extended_inspect_0.40")
    labels = ("None", "Blind", "Dyn .12", "Dyn .40", "Dyn .80", "Blocked\nINSPECT")
    for i, regime in enumerate(("R2", "R4", "R5")):
        values = [stats[regime][name]["utility"]["mean"] for name in names]
        axes[2].plot(range(len(labels)), values, marker="o", color=COLORS[i], label=regime)
    axes[2].set(xticks=range(len(labels)), xticklabels=labels, title="Operational value by interface",
                ylabel="Mean episode utility")
    axes[2].legend(frameon=False, fontsize=8)
    for axis in axes:
        axis.grid(alpha=.2)
    return fig


def cases_plot(cases):
    selected = [case for case in cases if "trace_a" in case][:3]
    fig, axes = plt.subplots(1, len(selected), figsize=(4.5 * len(selected), 4.1), layout="constrained",
                             squeeze=False)
    for axis, case in zip(axes[0], selected, strict=True):
        for i, method in enumerate(("a", "b")):
            trace = case[f"trace_{method}"]
            times = [r["t"] for r in trace]
            q = np.cumsum([r["q"] for r in trace])
            b = np.cumsum([r["charge"] for r in trace])
            name = case[method].replace("_", " ")
            axis.step(times, q, where="post", color=COLORS[i], label=name + " true")
            axis.step(times, b, where="post", color=COLORS[i], ls="--", label=name + " charge")
            for t, row, level in zip(times, trace, q, strict=True):
                if row["harm"]:
                    axis.scatter(t, level, marker="x", color=COLORS[i], zorder=4)
        axis.set(title=f"{case['regime']} · seed {case['seed']}", xlabel="Action timestep",
                 ylabel="Cumulative risk quantity")
        axis.legend(frameon=False, fontsize=7)
    fig.suptitle("Representative paired trajectories  |  × terminating harm")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    root = parser.parse_args().output
    stats = json.loads((root / "statistics.json").read_text())
    prospective = stats["summaries"]["prospective"]
    binary = json.loads((root / "binary_reference.json").read_text())
    historical = json.loads((root / "ea005c_exposure.json").read_text())["regimes"]
    cases = json.loads((root / "failure_atlas.json").read_text())["cases"]
    fig_dir = root / "figures"
    fig_dir.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    figures = {
        "sequential_frontier.png": (sequential(prospective), ["statistics.json"]),
        "exposure_feasibility.png": (exposure(historical, prospective), ["statistics.json", "ea005c_exposure.json"]),
        "information_value.png": (information(binary, prospective, stats["reset_probes"]),
                                  ["statistics.json", "binary_reference.json", "reset_probe.npz"]),
        "trajectory_cases.png": (cases_plot(cases), ["failure_atlas.json"]),
    }
    manifest = {}
    for name, (fig, sources) in figures.items():
        out = fig_dir / name
        fig.savefig(out, dpi=180, bbox_inches="tight")
        plt.close(fig)
        manifest[name] = {"script": "experiments/ear002/plot_ea005d.py",
                          "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
                          "inputs": {source: hashlib.sha256((root / source).read_bytes()).hexdigest()
                                     for source in sources}}
    atomic_write_json(fig_dir / "provenance.json", manifest)


if __name__ == "__main__":
    main()
