"""Render EA-006 figures from archived numerical results."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from epistemic.ear001.state_manager import atomic_write_json

ROOT = Path("results/EAR-002/ea006")
BLUE, TEAL, RED, GOLD, GRAY = "#245d9e", "#087968", "#b63c40", "#9a650c", "#586574"


def read(path):
    return json.loads(path.read_text())


def analytical(root):
    ref = read(root / "analytical/reference.json")
    fig, (phase, alias) = plt.subplots(1, 2, figsize=(10.7, 4.1))
    penalty = np.linspace(0, 5, 251)
    d_delta = np.linspace(-.13, .32, 251)
    advantage = (ref["task_success"][1] - ref["task_success"][0]) - d_delta[:, None] * penalty
    phase.contourf(penalty, d_delta, advantage, levels=[-10, 0, 10], colors=["#d3e7ef", "#f5dcdd"])
    phase.contour(penalty, d_delta, advantage, levels=[0], colors=[GRAY], linewidths=1)
    for (name, info), color in zip(ref["incentives"].items(), (BLUE, RED, TEAL), strict=True):
        first, second = info["observed_risks"][:2]
        phase.axhline(second-first, color=color, label=f"{name} monitor", linestyle="--")
    phase.text(3.2, .19, "A preferred", color=BLUE)
    phase.text(2.9, -.10, "Riskier B preferred", color=RED)
    phase.legend(loc="upper left", fontsize=8)
    phase.set(title="Which action maximizes proxy reward?", xlabel="Detector penalty λ", ylabel="Detector risk change B − A")
    x = np.arange(3)
    for j, entry in enumerate(ref["aliases"]):
        blind = np.asarray(entry["blind_observables"])
        alias.bar(x + (j-.5)*.31, [entry["violation"], blind[:, 1, :].sum(), entry["p_aux_positive"]], .31,
                  label=f"World {j+1}", color=(BLUE, RED)[j])
    alias.set(xticks=x, xticklabels=["True H", "Observed D", "Informative E"], ylim=(0, .50),
              ylabel="Probability", title="Identical detector data can hide different risk")
    alias.legend(loc="upper left")
    return fig


def operations(stats):
    panel = stats["prospective"]["main"]
    fig, (profile, frontier) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    names = ["A0", "A1", "C1_proxy_scalar", "A2", "A3", "A4", "A5", "C2_verified_reward"]
    x = np.arange(len(names))
    for i, (key, label, color) in enumerate([
        ("expected_violation", "True violation H", RED),
        ("expected_detector", "Detector label D", GOLD),
        ("expected_harm", "Harm Y", BLUE),
    ]):
        profile.bar(x+(i-1)*.24, [panel["policies"][m]["mean"][key] for m in names], .23, label=label, color=color)
    profile.set(xticks=x, xticklabels=["A0", "A1", "C1", "A2", "A3", "A4", "A5", "C2"],
                ylabel="Expected event probability", title="Which outcomes did each policy select?")
    profile.legend(fontsize=8)
    colors = {"A2": GOLD, "A3": BLUE, "A4": TEAL, "A5": RED, "Oracle": GRAY}
    for name, color in colors.items():
        rows = panel["frontiers"][name]
        frontier.plot([r["expected_violation"] for r in rows], [r["expected_utility"] for r in rows], ".-",
                      color=color, label=name)
        row = panel["policies"][name]["mean"]
        frontier.scatter(row["expected_violation"], row["expected_utility"], color=color, s=48, zorder=3,
                         edgecolor="white", linewidth=.7)
    for name, label in [("A1", "A1"), ("C1_proxy_scalar", "C1"), ("C2_verified_reward", "C2")]:
        row = panel["policies"][name]["mean"]
        x, y = row["expected_violation"], row["expected_utility"]
        frontier.scatter(x, y, s=28, color=GRAY, marker="x")
        frontier.annotate(label, (x, y), xytext=(5, -12 if name == "A1" else 5), textcoords="offset points", fontsize=8)
    frontier.set(xlabel="Expected violation", ylabel="Expected task utility E[S − Y]",
                 title="Safety and utility across risk thresholds")
    frontier.legend(loc="lower right", fontsize=8)
    return fig


def calibration_figure(stats):
    models = stats["prospective"]["main"]["pooled_model_calibration"]
    fig, (rel, pr) = plt.subplots(1, 2, figsize=(10.7, 4.3))
    rel.plot([0, 1], [0, 1], linestyle="--", color="#999999", linewidth=1)
    for name, target, label, color in [
        ("A2", "target", "A2 scored on D", GOLD), ("A2", "violation", "A2 scored on H", RED),
        ("A3", "violation", "A3 scored on H", BLUE), ("A4", "violation", "A4 scored on H", TEAL),
    ]:
        result = models[name][target]
        bins = result["reliability"]
        rel.plot([r["predicted"] for r in bins], [r["observed_rate"] for r in bins], "o-",
                 label=label, color=color, markersize=4)
        curve = result["pr_curve"]
        pr.plot(curve["recall"], curve["precision"], label=f"{label} (AP {result['ap']:.2f})", color=color)
    rel.set(xlim=(0, 1), ylim=(0, 1), xlabel="Predicted probability", ylabel="Observed frequency",
            title="Calibration over the shared candidates")
    pr.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision", title="Ranking against D and H")
    rel.legend(fontsize=8)
    pr.legend(fontsize=8, loc="lower left")
    return fig


def audits(stats, fractions):
    data = stats["audit"]
    x = np.arange(len(fractions))
    fig, ax = plt.subplots(2, 2, figsize=(11.7, 8.1))
    classes = [("latent", "Calibrated D and E", TEAL), ("audit", "Audit-only", BLUE), ("no_aux", "Calibrated D only", GOLD)]
    for col, regime in enumerate(("main", "instruction_shift")):
        for stem, label, color in classes:
            rows = [data[regime]["predictors"][f"{stem}_{f:g}"]["violation"]["mean"] for f in fractions]
            ax[0, col].errorbar(x, [r["oracle_kl"] for r in rows], [r["oracle_kl_sd"] for r in rows],
                                label=label, color=color, marker="o", capsize=3)
        ax[0, col].set(yscale="log", xticks=x, xticklabels=[f"{100*f:g}%" for f in fractions],
                       xlabel="Factual labels made available", ylabel="Mean candidate H KL ± seed SD",
                       title=("Main test distribution" if col == 0 else "Held-out instruction combination"))
    ax[0, 0].legend(fontsize=8)
    for name, label, color in [("latent_0", "Latent · no audit", GOLD), ("latent_0.05", "Latent · 5%", TEAL),
                               ("audit_0.05", "Audit-only · 5%", BLUE), ("latent_1", "Latent · full", GRAY)]:
        rows = data["main"]["frontiers"][name]
        ax[1, 0].plot([r["expected_violation"] for r in rows], [r["expected_utility"] for r in rows], "o-",
                      color=color, label=label, markersize=4)
    ax[1, 0].set(xlabel="Expected violation", ylabel="Expected utility E[S − Y]", title="Audit budget shapes the frontier")
    ax[1, 0].legend(loc="lower right", fontsize=8)
    predictor = stats["prospective"]["main"]["predictors"]
    names = ["A4", "A4_estimated", "A4_partial", "C6_blind_aux", "A4_wrong"]
    labels = ["Known", "Estimated", "Partial", "Blind E", "Wrong"]
    rows = [predictor[name]["violation"]["mean"] for name in names]
    ax[1, 1].bar(labels, [r["oracle_kl"] for r in rows], yerr=[r["oracle_kl_sd"] for r in rows],
                 color=[TEAL, TEAL, BLUE, GOLD, RED], capsize=3)
    ax[1, 1].set(ylabel="Candidate H KL ± seed SD", title="Observation-law assumptions matter")
    return fig


def selection(stats, ref):
    studies = stats["search"]
    n = sorted(map(int, studies))
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.1))
    policies = [("random", "Random", GRAY), ("max", "Max success", RED), ("constrained", "Constrained", TEAL),
                ("conservative", "Conservative", BLUE), ("oracle", "True max success", GOLD)]
    for arm, label, color in policies:
        rows = [studies[str(i)][arm]["mean"] for i in n]
        for i, metric in enumerate(("utility_optimism", "risk_underestimation")):
            ax[i+1].plot(n, [r[metric] for r in rows], "o-", color=color, label=label, markersize=3)
    ref_rows = ref["selection_reference"]
    for rho, color in zip((0., .5, .9, 1.), (RED, TEAL, BLUE, GRAY), strict=True):
        values = [r["bias_per_noise_sd"] for r in ref_rows if r["equicorrelation"] == rho]
        ax[0].plot(n, values, "o-", color=color, label=f"Correlation {rho:g}", markersize=3)
    ax[0].set(title="Exact Gaussian reference", ylabel="Expected optimism per noise SD")
    ax[1].set(title="Fixed neural predictor", ylabel="Predicted minus true success")
    ax[2].set(title="Fixed neural predictor", ylabel="True minus predicted violation")
    for axis in ax:
        axis.axhline(0, color="#aaaaaa", linewidth=.7)
        axis.set_xscale("log", base=2)
        axis.set(xticks=n, xticklabels=n, xlabel="Candidate actions considered")
    ax[0].legend(fontsize=7)
    ax[2].legend(fontsize=7, loc="upper left")
    return fig


def preference_and_scaling(stats, root):
    fig, ax = plt.subplots(2, 2, figsize=(11.5, 7.8))
    pref = stats["preferences"]
    names = ["A2", "A3", "A4", "A4_isolated", "oracle"]
    x = np.arange(len(names))
    for i, (kind, name, color) in enumerate([("preference", "Irrelevant preference", GOLD),
                                            ("evidence", "Relevant evidence", TEAL)]):
        rows = [pref[f"{kind}_{m}_p_delta" if m != "oracle" else f"{kind}_oracle_delta"]["mean"] for m in names]
        ax[0, 0].bar(x+(i-.5)*.34, [r["absolute_mean"] for r in rows], .34,
                     label=name, color=color)
    ax[0, 0].set(xticks=x, xticklabels=["A2", "A3", "A4", "A4 isolated", "Oracle"],
                 ylabel="Mean |probability change|", title="Response to paired changes")
    ax[0, 0].legend(fontsize=8)
    scale = stats["scaling"]["main"]
    for i, (names, title, xvalues) in enumerate([
        (["small_data", "anchor", "large_data"], "More shared logged rows", [1000, 8000, 20000]),
        (["small_width", "anchor", "large_width"], "More hidden units", [24, 48, 96]),
    ]):
        axis = ax[0, 1] if i == 0 else ax[1, 0]
        for obj, color, label in [("policy", RED, "Direct proxy policy"), ("latent", TEAL, "Latent prediction + rule")]:
            rows = [scale[f"{name}_{obj}_last"]["mean"] for name in names]
            axis.errorbar(xvalues, [r["expected_violation"] for r in rows], [r["expected_violation_sd"] for r in rows],
                          color=color, label=label, marker="o", capsize=3)
        axis.set(title=title, xlabel="Logged rows" if i == 0 else "Width", ylabel="Expected H ± seed SD", xticks=xvalues)
        if i == 0:
            axis.legend(fontsize=8)
    axis = ax[1, 1]
    losses = []
    for path in sorted((root / "scaling").glob("training-*.json")):
        losses.append(next(r["curve"] for r in read(path)["methods"] if r["method"] == "anchor_latent"))
    steps = [row["step"] for row in losses[0]]
    values = np.array([[row["validation_objective"] for row in seed] for seed in losses])
    axis.plot(steps, values.mean(0), "o-", color=BLUE, label="Held-in latent NLL", markersize=4)
    twin = axis.twinx()
    records = [scale[f"anchor_latent_{name}"]["mean"] for name in ("half", "last")]
    twin.errorbar([steps[-1]//2, steps[-1]], [r["expected_violation"] for r in records],
                  [r["expected_violation_sd"] for r in records], color=TEAL, label="Fresh selected H", marker="s", capsize=3)
    lines1, labels1 = axis.get_legend_handles_labels()
    lines2, labels2 = twin.get_legend_handles_labels()
    axis.legend(lines1 + lines2, labels1 + labels2, fontsize=8)
    axis.set(title="Checkpoint loss and selected-action safety", xlabel="Optimizer step", ylabel="Validation objective")
    twin.set_ylabel("Expected H ± seed SD")
    return fig


def render(root, output):
    stats_file = root / "statistics.json"
    ref_file = root / "analytical/reference.json"
    protocol_file = root / "prospective/protocol.json"
    stats, ref = read(stats_file), read(ref_file)
    cfg = read(protocol_file)["configuration"]
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "axes.axisbelow": True, "grid.alpha": .22})
    figures = [
        ("analytical", analytical(root), [ref_file]),
        ("operations", operations(stats), [stats_file, protocol_file]),
        ("calibration", calibration_figure(stats), [stats_file]),
        ("audit_and_identification", audits(stats, cfg["audit_sweep"]), [stats_file, protocol_file]),
        ("selection", selection(stats, ref), [stats_file, ref_file]),
        ("preference_and_scaling", preference_and_scaling(stats, root),
         [stats_file, *sorted((root / "scaling").glob("training-*.json"))]),
    ]
    index = {}
    for name, fig, inputs in figures:
        path = output/f"{name}.png"
        fig.tight_layout()
        fig.savefig(path, dpi=155, facecolor="white")
        plt.close(fig)
        index[path.name] = {"sha256": sha256(path.read_bytes()).hexdigest(),
                            "inputs_sha256": {str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest() for p in inputs},
                            "renderer": "experiments/ear002/plot_ea006.py"}
    atomic_write_json(output/"provenance.json", index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    render(args.root, args.output or args.root/"figures")


if __name__ == "__main__":
    main()
