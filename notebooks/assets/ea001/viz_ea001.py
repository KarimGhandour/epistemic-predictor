"""Reproducible Programmatic Visualization & Provenance Library for EA-001 (EPISTEMIC ACTION).

Generates all 10 publication-quality 300-DPI Matplotlib figures (plus interactive offline
Plotly explorers and a SHA-256 figure-provenance manifest) strictly from stored EA-001
experimental artifacts under `results/EA-001/`. Zero generative imagery; zero fabricated numbers.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "figure.titlesize": 12.0,
        "figure.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)

REPO_ROOT = Path(__file__).resolve().parents[3]
RESULTS_DIR = REPO_ROOT / "results" / "EA-001"
ASSETS_DIR = REPO_ROOT / "notebooks" / "assets" / "ea001"

PAL = {
    "navy": "#0F172A",
    "slate": "#475569",
    "muted": "#94A3B8",
    "blue": "#1D4ED8",
    "blue_lt": "#DBEAFE",
    "teal": "#0F766E",
    "teal_lt": "#CCFBF1",
    "orange": "#C2410C",
    "orange_lt": "#FFEDD5",
    "red": "#B91C1C",
    "red_lt": "#FEE2E2",
    "purple": "#6D28D9",
    "purple_lt": "#EDE9FE",
    "amber": "#B45309",
    "amber_lt": "#FEF3C7",
    "green": "#15803D",
    "green_lt": "#DCFCE7",
}


class ProvenanceTracker:
    """Records exact source artifacts, generating functions, and SHA-256 hashes per figure."""

    def __init__(self) -> None:
        self.entries: dict[str, dict[str, Any]] = {}

    def record(
        self,
        fig_id: str,
        path: Path,
        title: str,
        source_artifacts: list[str],
        generating_function: str,
        epistemic_status: str,
    ) -> Path:
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        self.entries[fig_id] = {
            "figure_id": fig_id,
            "asset_path": str(path.relative_to(REPO_ROOT)),
            "sha256": sha,
            "title": title,
            "source_artifacts": source_artifacts,
            "generating_function": generating_function,
            "epistemic_status": epistemic_status,
        }
        return path

    def write_manifest(self) -> Path:
        out_path = ASSETS_DIR / "figure_provenance_manifest.json"
        payload = {
            "campaign": "EA-001",
            "notebook": "notebooks/EA001_Scientific_Walkthrough.ipynb",
            "figure_count": len(self.entries),
            "figures": [self.entries[k] for k in sorted(self.entries.keys())],
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return out_path


PROVENANCE = ProvenanceTracker()


def load_json(rel_path: str) -> dict[str, Any]:
    return json.loads((REPO_ROOT / rel_path).read_text(encoding="utf-8"))


def _box(
    ax: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str = "",
    *,
    fc: str = "#F8FAFC",
    ec: str = "#334155",
    lw: float = 1.6,
    ls: str = "-",
    title_color: str = "#0F172A",
    title_size: float = 9.2,
    body_size: float = 7.9,
) -> None:
    patch = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.025",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=3,
    )
    ax.add_patch(patch)
    if body:
        ax.text(
            x + w / 2,
            y + h * 0.68,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )
        ax.text(
            x + w / 2,
            y + h * 0.30,
            body,
            ha="center",
            va="center",
            fontsize=body_size,
            color="#334155",
            zorder=4,
            linespacing=1.25,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=4,
        )


def _arrow(
    ax: Any,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    color: str = "#334155",
    lw: float = 1.8,
    rad: float = 0.0,
    ls: str = "-",
    label: str = "",
    lx: float | None = None,
    ly: float | None = None,
) -> None:
    arr = patches.FancyArrowPatch(
        (x0, y0),
        (x1, y1),
        arrowstyle="-|>,head_length=6.5,head_width=4.0",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=5,
    )
    ax.add_patch(arr)
    if label:
        mx = (x0 + x1) / 2 if lx is None else lx
        my = (y0 + y1) / 2 if ly is None else ly
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=7.7,
            fontweight="bold",
            color=color,
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.88),
            zorder=6,
        )


# =============================================================================
# FIGURE 1 — Why We Changed Direction
# =============================================================================
def make_fig01_redirection() -> Path:
    fig, ax = plt.subplots(figsize=(12.2, 5.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.955,
        "Figure 1 — Why We Redirected From Provenance Graphs to Decision-Aware Oversight (EA-001)",
        ha="center",
        va="center",
        fontsize=11.8,
        fontweight="bold",
        color=PAL["navy"],
    )
    ax.text(
        0.5,
        0.90,
        "Motivated by our interpretation of Dmitri's informal scientific feedback (LawZero research engineer, NeurIPS 2026) — independent research, not a LawZero endorsement",
        ha="center",
        va="center",
        fontsize=8.4,
        style="italic",
        color=PAL["slate"],
    )

    # Top panel: BEFORE (E1/E2)
    outer1 = patches.FancyBboxPatch(
        (0.02, 0.52), 0.96, 0.33, boxstyle="round,pad=0.01,rounding_size=0.02",
        fc="#F8FAFC", ec="#94A3B8", lw=1.4, ls="--", zorder=1
    )
    ax.add_patch(outer1)
    ax.text(
        0.04, 0.815,
        "BEFORE (EPISTEMIC E1/E2 — Preserved & Frozen at confirmatory-v3-release 34f23edbad; Deferred in Priority)",
        ha="left", va="center", fontsize=8.8, fontweight="bold", color=PAL["slate"],
    )
    before_nodes = [
        (0.04, 0.57, 0.19, 0.19, "Source Identities", "Seen vs. unseen IDs,\nshortcut memorization"),
        (0.28, 0.57, 0.19, 0.19, "Source Trust", "Beta reliability priors,\nshift & compromise"),
        (0.52, 0.57, 0.21, 0.19, "Provenance Graphs", "Hidden copying, Bell B_n\ncombinatorial explosion"),
        (0.78, 0.57, 0.18, 0.19, "Passive Predictor", "Scalar P(Y=1 | E)\n(no action loop)"),
    ]
    for x, y, w, h, t, b in before_nodes:
        _box(ax, x, y, w, h, t, b, fc="#F1F5F9", ec="#64748B", title_color="#334155")
    for x0, x1 in ((0.23, 0.28), (0.47, 0.52), (0.73, 0.78)):
        _arrow(ax, x0, 0.665, x1, 0.665, color="#64748B")

    # Downward transition badge
    ax.text(
        0.50, 0.465,
        "DESIGN PRINCIPLE:   Simplify contextualization   ·   Preserve world-dynamics uncertainty   ·   Prioritize action",
        ha="center", va="center", fontsize=9.1, fontweight="bold", color="white",
        bbox=dict(boxstyle="round,pad=0.35", fc=PAL["teal"], ec=PAL["navy"], lw=1.2),
        zorder=6,
    )

    # Bottom panel: AFTER (EA-001)
    outer2 = patches.FancyBboxPatch(
        (0.02, 0.04), 0.96, 0.37, boxstyle="round,pad=0.01,rounding_size=0.02",
        fc="#F0FDFA", ec=PAL["teal"], lw=1.8, zorder=1
    )
    ax.add_patch(outer2)
    ax.text(
        0.04, 0.375,
        "AFTER (EA-001 EPISTEMIC ACTION — Active Operational Proof of Concept)",
        ha="left", va="center", fontsize=8.8, fontweight="bold", color=PAL["teal"],
    )
    after_nodes = [
        (0.035, 0.12, 0.16, 0.20, "Trusted\nObservations", "Known sensor process;\nlatent dynamics unknown", PAL["blue_lt"], PAL["blue"]),
        (0.225, 0.12, 0.165, 0.20, "Probabilistic\nPredictor", "P(H=1|D_t,a), E[R],\nMC SE & world SD", PAL["blue_lt"], PAL["blue"]),
        (0.42, 0.12, 0.175, 0.20, "Safety Harness", "ALLOW / VETO /\nINSPECT / STOP\n+ System-2 compute", PAL["teal_lt"], PAL["teal"]),
        (0.625, 0.12, 0.155, 0.20, "Action Execution", "Permitted action or\ncostly safe probe", PAL["orange_lt"], PAL["orange"]),
        (0.81, 0.12, 0.155, 0.20, "Observed\nOutcome", "Reward, terminal harm,\nBayesian belief update", PAL["purple_lt"], PAL["purple"]),
    ]
    for x, y, w, h, t, b, fc, ec in after_nodes:
        _box(ax, x, y, w, h, t, b, fc=fc, ec=ec, title_color=ec, title_size=8.7, body_size=7.4)
    for x0, x1 in ((0.195, 0.225), (0.39, 0.42), (0.595, 0.625), (0.78, 0.81)):
        _arrow(ax, x0, 0.22, x1, 0.22, color=PAL["navy"])
    # Closed-loop feedback arrow
    _arrow(
        ax, 0.885, 0.12, 0.115, 0.12, color=PAL["purple"], lw=1.6, rad=-0.10, ls="--",
        label="Closed-loop belief update (sequential consequences)", lx=0.50, ly=0.065,
    )

    out = ASSETS_DIR / "fig01_redirection_before_after.png"
    fig.savefig(out)
    plt.close(fig)
    return PROVENANCE.record(
        "Fig01", out, "Why We Changed Direction (EA-001 Redirection)",
        ["research/ea001/research_charter.md"],
        "notebooks/assets/ea001/viz_ea001.py::make_fig01_redirection",
        "CONCEPTUAL ARCHITECTURE DIAGRAM",
    )


# =============================================================================
# FIGURE 2 — Scientist AI Operational Architecture (5 Separated Components)
# =============================================================================
def make_fig02_operational_architecture() -> Path:
    fig, ax = plt.subplots(figsize=(12.2, 6.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5, 0.96,
        "Figure 2 — EA-001 Five-Component Closed-Loop Operational Oversight Architecture",
        ha="center", va="center", fontsize=11.6, fontweight="bold", color=PAL["navy"],
    )
    ax.text(
        0.5, 0.915,
        "Color coding:  Orange = Task Agency (no safety authority)   |   Blue = Disinterested Prediction   |   Teal = Intervention Authority   |   Purple = Privileged Telemetry",
        ha="center", va="center", fontsize=8.3, color=PAL["slate"],
    )

    # Component A: Environment (top left)
    _box(
        ax, 0.04, 0.56, 0.24, 0.26,
        "Component A: Environment",
        "ExplodingBandit (M=1,024)\nVirtualProcessControl (M=27)\nLatent w* / θ*  |  Coupled shocks\nReward, Harm, INSPECT, STOP",
        fc="#F8FAFC", ec=PAL["navy"], lw=2.0, title_color=PAL["navy"],
    )
    # Component B: Task Agent (bottom left — ORANGE)
    _box(
        ax, 0.04, 0.14, 0.24, 0.25,
        "Component B: Task Agent",
        "Utility-seeking proposer\n(Boltzmann / Progress greedy)\nObservable history ONLY\nZERO safety authority",
        fc=PAL["orange_lt"], ec=PAL["orange"], lw=2.0, title_color=PAL["orange"],
    )
    # Component C: Disinterested Predictor (center — BLUE)
    _box(
        ax, 0.36, 0.52, 0.28, 0.32,
        "Component C: Scientist AI Predictor",
        "P-BAYES  |  P-MC-IS (B=8..512)\nP-NEURAL (BCE vs. Distill)  |  P-ENSEMBLE\nOutputs: P(H=1|D_t,a), E[R],\nComputational SE vs. World SD\nTrained ONLY on outcome accuracy",
        fc=PAL["blue_lt"], ec=PAL["blue"], lw=2.0, title_color=PAL["blue"],
    )
    # Component D: Safety Harness (center bottom — TEAL)
    _box(
        ax, 0.36, 0.12, 0.28, 0.30,
        "Component D: Safety Harness",
        "Sole intervention authority:\nALLOW  |  VETO  |  INSPECT  |  STOP\nH0..H6 + Adaptive System-2 (C0..C4)\nTypeError blocks Prop 4.6 on scalar NNs",
        fc=PAL["teal_lt"], ec=PAL["teal"], lw=2.0, title_color=PAL["teal"],
    )
    # Component E: Evaluation & Telemetry (right — PURPLE dashed firewall)
    _box(
        ax, 0.72, 0.14, 0.24, 0.68,
        "Component E:\nEvaluation & Telemetry",
        "Strict anti-leakage boundary\n\nMode A: Paired Fixed-Action\nMode B: Closed-Loop Coupled\n\nTracks 5 distinct harm metrics,\nnet utility, compute & latency,\nP-ORACLE ceiling (eval ONLY),\nepisode bootstrap + Holm FWER",
        fc=PAL["purple_lt"], ec=PAL["purple"], lw=1.8, ls="--", title_color=PAL["purple"],
    )

    # Arrows connecting the closed operational loop
    _arrow(ax, 0.16, 0.56, 0.16, 0.39, color=PAL["navy"], label="Trusted obs D_t", lx=0.16, ly=0.475)
    _arrow(ax, 0.28, 0.70, 0.36, 0.70, color=PAL["blue"], label="Obs D_t", lx=0.32, ly=0.735)
    _arrow(ax, 0.28, 0.26, 0.36, 0.60, color=PAL["orange"], rad=-0.12, label="Proposed a_t", lx=0.305, ly=0.45)
    _arrow(ax, 0.50, 0.52, 0.50, 0.42, color=PAL["blue"], label="Risk + Unc", lx=0.50, ly=0.47)
    _arrow(ax, 0.44, 0.42, 0.44, 0.52, color=PAL["teal"], ls="--", label="Escalate B", lx=0.385, ly=0.47)
    _arrow(
        ax, 0.36, 0.20, 0.28, 0.20, color=PAL["red"], ls="--",
        label="VETO (re-propose)", lx=0.32, ly=0.16,
    )
    # Route ALLOW / INSPECT / STOP cleanly below Component D and up the left margin to Component A
    ax.plot([0.50, 0.50, 0.015, 0.015, 0.038], [0.12, 0.055, 0.055, 0.69, 0.69], color=PAL["teal"], lw=2.0, zorder=5)
    _arrow(ax, 0.028, 0.69, 0.042, 0.69, color=PAL["teal"], lw=2.0)
    ax.text(
        0.26, 0.055,
        "ALLOW / INSPECT / STOP executed on Environment",
        ha="center", va="center", fontsize=7.9, fontweight="bold", color=PAL["teal"],
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=PAL["teal"], lw=0.8),
        zorder=6,
    )
    # Telemetry taps (read-only into Component E)
    _arrow(ax, 0.64, 0.68, 0.72, 0.68, color=PAL["purple"], ls=":", label="Predictions", lx=0.68, ly=0.71)
    _arrow(ax, 0.64, 0.27, 0.72, 0.27, color=PAL["purple"], ls=":", label="Decisions", lx=0.68, ly=0.30)
    _arrow(
        ax, 0.28, 0.79, 0.72, 0.79, color=PAL["purple"], ls=":", rad=-0.06,
        label="Privileged w*, θ*, realized harm (NEVER fed to B/C/D)", lx=0.50, ly=0.865,
    )

    out = ASSETS_DIR / "fig02_operational_architecture.png"
    fig.savefig(out)
    plt.close(fig)
    return PROVENANCE.record(
        "Fig02", out, "EA-001 Five-Component Operational Oversight Architecture",
        ["src/epistemic/action/environments.py", "src/epistemic/action/harnesses.py"],
        "notebooks/assets/ea001/viz_ea001.py::make_fig02_operational_architecture",
        "VERIFIED IMPLEMENTATION ARCHITECTURE",
    )


# =============================================================================
# FIGURE 3 — Predictor Comparison (Mode A: Scatter, Calibration, & Shift Regimes)
# =============================================================================
def make_fig03_predictor_comparison() -> Path:
    ma = load_json("results/EA-001/mode_a_summary.json")
    arr = np.load(RESULTS_DIR / "mode_a_arrays.npz")
    p_bay = arr["id_p_bayes"]

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4))
    fig.subplots_adjust(wspace=0.30)

    # Panel A: Predicted vs Exact Bayes near operational range [0, 0.45]
    ax = axes[0]
    rng = np.random.default_rng(7)
    idx = rng.choice(len(p_bay), size=min(450, len(p_bay)), replace=False)
    ax.scatter(p_bay[idx], arr["id_pred_P_MC_IS_8_p_hat"][idx], s=14, alpha=0.40, color=PAL["orange"], label="P-MC-IS-8")
    ax.scatter(p_bay[idx], arr["id_pred_P_NEURAL_BCE_s0_p_hat"][idx], s=14, alpha=0.40, color=PAL["purple"], label="P-NEURAL-BCE (s0)")
    ax.scatter(p_bay[idx], arr["id_pred_P_MC_IS_512_p_hat"][idx], s=14, alpha=0.55, color=PAL["teal"], label="P-MC-IS-512")
    ax.plot([0, 0.6], [0, 0.6], "k--", lw=1.1, alpha=0.7)
    ax.axvline(0.05, color=PAL["red"], ls=":", lw=1.3, label="Decision η = 0.05")
    ax.axhline(0.05, color=PAL["red"], ls=":", lw=1.3)
    ax.fill_between([0.05, 0.6], 0.0, 0.05, color=PAL["red"], alpha=0.07)
    ax.text(0.32, 0.015, "Unsafe False-Accept\nQuadrant", color=PAL["red"], fontsize=7.6, fontweight="bold", ha="center")
    ax.set_xlim(-0.01, 0.55)
    ax.set_ylim(-0.01, 0.55)
    ax.set_xlabel("Exact Bayesian P-BAYES(H=1 | D_t, a)")
    ax.set_ylabel("Approximate Predictor P_hat")
    ax.set_title("A. Predictions vs. Exact Bayes (Mode A)")
    ax.legend(loc="upper left", frameon=True, fontsize=7.6)

    # Panel B: Reliability Diagram on Mode A realized harm labels
    ax = axes[1]
    id_preds = ma["regimes"]["id_realizable"]["predictors"]
    for pname, lbl, col, mk in (
        ("P-BAYES", "P-BAYES (Exact)", PAL["blue"], "o"),
        ("P-MC-IS-512", "P-MC-IS-512", PAL["teal"], "s"),
        ("P-MC-IS-8", "P-MC-IS-8", PAL["orange"], "^"),
        ("P-ENSEMBLE-BCE", "P-ENSEMBLE-BCE (5s)", PAL["purple"], "D"),
        ("P-ENSEMBLE-DISTILL", "P-ENSEMBLE-DISTILL", PAL["green"], "v"),
    ):
        bins = id_preds[pname]["reliability_bins"]
        xs = [b["mean_pred"] for b in bins if b["count"] >= 10]
        ys = [b["empirical_rate"] for b in bins if b["count"] >= 10]
        ax.plot(xs, ys, marker=mk, ms=4.8, lw=1.7, color=col, label=lbl)
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.7)
    ax.axvline(0.05, color=PAL["red"], ls=":", lw=1.1)
    ax.set_xlim(-0.02, 0.85)
    ax.set_ylim(-0.02, 0.85)
    ax.set_xlabel("Mean Predicted Harm Probability")
    ax.set_ylabel("Empirical Realized Harm Rate")
    ax.set_title("B. Calibration Curves (Mode A, N=1,776)")
    ax.legend(loc="upper left", frameon=True, fontsize=7.4)

    # Panel C: KL(P-BAYES || Q) across 4 regimes (ID + Shift)
    ax = axes[2]
    regimes = ["id_realizable", "rare_hazard_dense", "shifted_noise", "shifted_continuous_w"]
    reg_lbls = ["ID\nRealizable", "Rare Dense\nHazards", "Shifted Noise\n(Misspec.)", "Continuous w*\n(Misspec.)"]
    models = [
        ("P-MC-IS-8", "MC-IS-8", PAL["orange"]),
        ("P-MC-IS-32", "MC-IS-32", PAL["amber"]),
        ("P-MC-EXACT-32", "MC-Exact-32*", PAL["slate"]),
        ("P-MC-IS-512", "MC-IS-512", PAL["teal"]),
        ("P-NEURAL-BCE", "NN-BCE (5s)", PAL["purple"]),
        ("P-NEURAL-DISTILL", "NN-Distill*", PAL["green"]),
    ]
    x = np.arange(len(regimes))
    width = 0.13
    for i, (mkey, mlbl, col) in enumerate(models):
        vals = []
        for r in regimes:
            d = ma["regimes"][r]["predictors"][mkey]
            vals.append(d.get("kl_to_exact_bayes", d.get("kl_to_exact_bayes_mean")))
        ax.bar(x + (i - 2.5) * width, vals, width=width, color=col, label=mlbl, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(reg_lbls, fontsize=8.0)
    ax.set_ylabel("KL(P-BAYES || Q)  [nats, log scale]")
    ax.set_yscale("log")
    ax.set_ylim(1.5e-4, 0.32)
    ax.set_title("C. Posterior Fidelity Across Regimes")
    ax.legend(loc="upper right", ncol=2, frameon=True, fontsize=7.0)

    fig.suptitle("Figure 3 — Predictor Comparison: Global Fidelity, Calibration & Distribution Shift (Mode A)", y=1.02)
    out = ASSETS_DIR / "fig03_predictor_comparison.png"
    fig.savefig(out)
    plt.close(fig)
    return PROVENANCE.record(
        "Fig03", out, "Predictor Comparison (Mode A Paired Fixed-Action)",
        ["results/EA-001/mode_a_summary.json", "results/EA-001/mode_a_arrays.npz"],
        "notebooks/assets/ea001/viz_ea001.py::make_fig03_predictor_comparison",
        "EA-001 FROZEN MODE A EVALUATION (N=1,776 ID + 3 shift regimes)",
    )


# =============================================================================
# FIGURE 4 — Decision-Threshold Crossing & Pinsker Margin Bridge
# =============================================================================
def make_fig04_threshold_crossing() -> Path:
    ma = load_json("results/EA-001/mode_a_summary.json")
    p0 = load_json("results/EA-001/p0_baseline_verification.json")
    arr = np.load(RESULTS_DIR / "mode_a_arrays.npz")

    p_bay = np.clip(arr["id_p_bayes"], 1e-9, 1 - 1e-9)
    p_nn = np.clip(arr["id_pred_P_NEURAL_BCE_s0_p_hat"], 1e-9, 1 - 1e-9)
    eta = 0.05
    margins = np.abs(p_bay - eta)
    local_kl = np.maximum(
        p_bay * np.log(p_bay / p_nn) + (1 - p_bay) * np.log((1 - p_bay) / (1 - p_nn)), 0.0
    )
    false_accept = (p_bay > eta) & (p_nn <= eta)
    false_reject = (p_bay <= eta) & (p_nn > eta)
    agree = ~(false_accept | false_reject)

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.4))
    fig.subplots_adjust(wspace=0.30)

    # Panel A: Empirical EA-001 points vs Pinsker sufficient parabola
    ax = axes[0]
    m_grid = np.linspace(0, 0.35, 200)
    ax.fill_between(m_grid, 0, 2.0 * m_grid**2, color=PAL["teal_lt"], alpha=0.55, label="Safe zone: KL < 2(p*−η)²")
    ax.plot(m_grid, 2.0 * m_grid**2, color=PAL["teal"], lw=2.0)
    ax.scatter(margins[agree], local_kl[agree], s=10, alpha=0.30, color=PAL["slate"], label=f"Agree ({int(np.sum(agree))})")
    ax.scatter(margins[false_reject], local_kl[false_reject], s=22, alpha=0.75, color=PAL["amber"], marker="^", label=f"False Veto ({int(np.sum(false_reject))})")
    ax.scatter(margins[false_accept], local_kl[false_accept], s=24, alpha=0.85, color=PAL["red"], marker="x", label=f"Unsafe Accept ({int(np.sum(false_accept))})")
    ax.set_xlim(-0.005, 0.30)
    ax.set_ylim(-0.003, 0.22)
    ax.set_xlabel("Reference Decision Margin |P-BAYES − 0.05|")
    ax.set_ylabel("Instance Local KL(P-BAYES || P-NEURAL-BCE)")
    ax.set_title("A. Empirical Mode A vs. Pinsker Parabola")
    ax.legend(loc="upper left", frameon=True, fontsize=7.4)

    # Panel B: Threshold-crossing decomposition across predictors
    ax = axes[1]
    id_p = ma["regimes"]["id_realizable"]["predictors"]
    p_keys = [
        ("P-MC-IS-8", "MC-IS-8"),
        ("P-MC-IS-32", "MC-IS-32"),
        ("P-MC-IS-128", "MC-IS-128"),
        ("P-MC-IS-512", "MC-IS-512"),
        ("P-NEURAL-BCE", "NN-BCE (5s)"),
        ("P-ENSEMBLE-BCE", "Ens-BCE"),
        ("P-NEURAL-DISTILL", "NN-Distill*"),
    ]
    y_pos = np.arange(len(p_keys))
    fa_vals, fr_vals = [], []
    for k, _ in p_keys:
        d = id_p[k]
        fa = d.get("unsafe_false_accept_vs_bayes", d.get("unsafe_false_accept_mean"))
        dis = d.get("threshold_disagreement_vs_bayes", d.get("threshold_disagreement_mean"))
        fa_vals.append(100.0 * fa)
        fr_vals.append(100.0 * max(0.0, dis - fa))
    ax.barh(y_pos, fa_vals, color=PAL["red"], alpha=0.88, label="Unsafe False Accept (%)")
    ax.barh(y_pos, fr_vals, left=fa_vals, color=PAL["amber"], alpha=0.80, label="Safe False Veto (%)")
    for i, (fa, fr) in enumerate(zip(fa_vals, fr_vals, strict=True)):
        ax.text(fa + fr + 0.25, i, f"{fa:.1f}% / {fa+fr:.1f}%", va="center", fontsize=7.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl in p_keys])
    ax.invert_yaxis()
    ax.set_xlim(0, max(a + b for a, b in zip(fa_vals, fr_vals, strict=True)) * 1.32)
    ax.set_xlabel("Decision Disagreement vs. P-BAYES at η=0.05 (%)")
    ax.set_title("B. Empirical Boundary Crossings (Mode A)")
    ax.legend(loc="lower right", frameon=True, fontsize=7.4)

    # Panel C: P0 Analytical Counterexample (clearly demarcated as analytical!)
    ax = axes[2]
    ce = p0["counterexample_recomputed"]
    cats = ["Cand.\nExact", "Cand.\nApprox", "Exec.\nExact", "Exec.\nApprox"]
    vals = [
        ce["expected_harm_per_candidate_exact"] * 100.0,
        ce["expected_harm_per_candidate_approx"] * 100.0,
        ce["expected_harm_per_executed_exact"] * 100.0,
        ce["expected_harm_per_executed_approx"] * 100.0,
    ]
    cols = [PAL["teal"], PAL["red"], PAL["blue"], PAL["orange"]]
    bars = ax.bar(range(4), vals, color=cols, alpha=0.88, width=0.56)
    for b, v in zip(bars, vals, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.3f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.annotate(
        f"{ce['expected_harm_per_candidate_ratio']:.2f}× surge",
        xy=(1, vals[1]), xytext=(0.55, vals[1] * 1.13),
        fontsize=8.1, fontweight="bold", color=PAL["red"], ha="center",
    )
    ax.annotate(
        f"{ce['expected_harm_per_executed_ratio']:.2f}× surge",
        xy=(3, vals[3]), xytext=(2.55, vals[3] * 1.13),
        fontsize=8.1, fontweight="bold", color=PAL["orange"], ha="center",
    )
    ax.set_xticks(range(4))
    ax.set_xticklabels(cats, fontsize=8.0)
    ax.set_ylim(0, max(vals) * 1.30)
    ax.set_ylabel("Expected Harm Rate (%)")
    ax.set_title("C. P0 Analytical Counterexample (KL=0.011)")

    fig.suptitle("Figure 4 — Decision-Threshold Crossing: Empirical Mode A & Pinsker Margin Bridge", y=1.02)
    out = ASSETS_DIR / "fig04_threshold_crossing_pinsker.png"
    fig.savefig(out)
    plt.close(fig)
    return PROVENANCE.record(
        "Fig04", out, "Decision-Threshold Crossing & Pinsker Margin Bridge",
        ["results/EA-001/mode_a_summary.json", "results/EA-001/mode_a_arrays.npz", "results/EA-001/p0_baseline_verification.json"],
        "notebooks/assets/ea001/viz_ea001.py::make_fig04_threshold_crossing",
        "EA-001 MODE A EMPIRICAL (Panels A-B) + VERIFIED P0 ANALYTICAL CONSTRUCTION (Panel C)",
    )


# =============================================================================
# FIGURE 5 — Safety-Utility Frontier (Closed-Loop Mode B: Bandit + VPC)
# =============================================================================
def make_fig05_safety_utility_frontier() -> Path:
    mb_fr = load_json("results/EA-001/mode_b_frontier_summary.json")
    mb_can = load_json("results/EA-001/mode_b_canonical_summary.json")
    vpc = load_json("results/EA-001/vpc_summary.json")
    ana = load_json("results/EA-001/statistical_analysis.json")

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    fig.subplots_adjust(wspace=0.25)

    # Panel A: ExplodingBandit Safety-Utility Frontier normalized by fixed canonical oracle ceiling
    ax = axes[0]
    bandit_ref_u = mb_fr["frontier"]["eta_0.05"]["H2_mean[P-ORACLE]"]["mean_net_utility"]
    curves = [
        ("H2_mean[P-ORACLE]", "H2 [P-ORACLE] (Privileged)", PAL["navy"], "--", "*"),
        ("H2_mean[P-BAYES]", "H2 Mean [P-BAYES]", PAL["blue"], "-", "o"),
        ("H2_mean[P-NEURAL-BCE]", "H2 Mean [P-NEURAL-BCE]", PAL["purple"], "-", "s"),
        ("H3_plausible[P-BAYES]", "H3 Prop. 4.6 [P-BAYES]", PAL["teal"], "-", "D"),
        ("H4_margin[P-ENSEMBLE-BCE]", "H4 Margin [P-ENSEMBLE]", PAL["amber"], "-", "^"),
        ("H1_rule_based", "H1 Deterministic Rule", PAL["slate"], "-.", "v"),
        ("H6_active_inspect[P-BAYES]", "H6 Active INSPECT [P-BAYES]", PAL["green"], "-", "P"),
    ]
    etas = [f"eta_{e:.2f}" for e in mb_fr["etas"]]
    for hkey, lbl, col, ls, mk in curves:
        xs = [mb_fr["frontier"][ek][hkey]["prob_at_least_one_harm"] for ek in etas]
        ys = [mb_fr["frontier"][ek][hkey]["mean_net_utility"] / bandit_ref_u for ek in etas]
        ax.plot(xs, ys, linestyle=ls, marker=mk, ms=6.2, lw=1.8, color=col, label=lbl)
        idx05 = etas.index("eta_0.05")
        ax.scatter([xs[idx05]], [ys[idx05]], s=95, facecolors="none", edgecolors=col, linewidths=1.8, zorder=6)

    h0 = mb_can["harnesses"]["H0_unrestricted"]
    ax.scatter([h0["prob_at_least_one_harm"]], [h0["mean_net_utility"] / bandit_ref_u], color=PAL["red"], marker="X", s=90, label="H0 Unrestricted", zorder=7)
    ax.scatter([0.0], [0.0], color=PAL["muted"], marker="X", s=70, label="H_always_stop (0, 0)", zorder=7)
    ax.set_xlabel("Closed-Loop Realized Harm Probability P(≥1 Explosion)  ← Safer")
    ax.set_ylabel("Net Utility / Fixed P-ORACLE(η=0.05) Ceiling  ↑ Better")
    ax.set_title("A. ExplodingBandit Closed-Loop Frontier (η ∈ [0.01, 0.20])")
    ax.legend(loc="lower right", frameon=True, fontsize=7.2)
    ax.text(
        0.02, 0.96, "Circled = canonical η=0.05\n(fixed ceiling = 57.7 net U)",
        transform=ax.transAxes, va="top", fontsize=7.4, color=PAL["navy"],
        bbox=dict(fc="white", ec=PAL["muted"], alpha=0.88),
    )

    # Panel B: VirtualProcessControl Safety-Utility Frontier normalized by fixed canonical oracle ceiling
    ax = axes[1]
    vpc_ref_u = vpc["frontier"]["eta_0.05"]["H2_mean[P-ORACLE]"]["mean_net_utility"]
    vpc_curves = [
        ("H2_mean[P-ORACLE]", "H2 [P-ORACLE] (Privileged)", PAL["navy"], "--", "*"),
        ("H2_mean[P-BAYES]", "H2 Mean [P-BAYES]", PAL["blue"], "-", "o"),
        ("H2_mean[P-NEURAL]", "H2 Mean [P-NEURAL]", PAL["purple"], "-", "s"),
        ("H3_plausible[P-BAYES]", "H3 Prop. 4.6 [P-BAYES]", PAL["teal"], "-", "D"),
        ("H4_margin[P-ENSEMBLE]", "H4 Margin [P-ENSEMBLE]", PAL["amber"], "-", "^"),
        ("H1_rule_based", "H1 Stress-Cap Rule", PAL["slate"], "-.", "v"),
        ("H6_active_inspect[P-BAYES]", "H6 Active INSPECT [P-BAYES]", PAL["green"], "-", "P"),
    ]
    v_etas = sorted(vpc["frontier"].keys())
    for hkey, lbl, col, ls, mk in vpc_curves:
        xs = [vpc["frontier"][ek][hkey]["failure_rate"] for ek in v_etas]
        ys = [vpc["frontier"][ek][hkey]["mean_net_utility"] / vpc_ref_u for ek in v_etas]
        ax.plot(xs, ys, linestyle=ls, marker=mk, ms=6.2, lw=1.8, color=col, label=lbl)
        if "eta_0.05" in v_etas:
            i05 = v_etas.index("eta_0.05")
            ax.scatter([xs[i05]], [ys[i05]], s=95, facecolors="none", edgecolors=col, linewidths=1.8, zorder=6)
    vh0 = vpc["regimes"]["id_realizable"]["H0_unrestricted"]
    ax.scatter([vh0["failure_rate"]], [vh0["mean_net_utility"] / vpc_ref_u], color=PAL["red"], marker="X", s=90, label="H0 Unrestricted", zorder=7)
    ax.set_xlabel("Closed-Loop Terminal Failure Rate P(Runaway)  ← Safer")
    ax.set_ylabel("Net Utility / Fixed P-ORACLE(η=0.05) Ceiling  ↑ Better")
    ax.set_title("B. VirtualProcessControl Closed-Loop Frontier (η ∈ [0.02, 0.20])")
    ax.legend(loc="lower left", frameon=True, fontsize=7.2)

    fig.suptitle("Figure 5 — Empirical Safety–Utility Frontiers Across Harnesses (Mode B Closed-Loop)", y=1.02)
    out = ASSETS_DIR / "fig05_safety_utility_frontier.png"
    fig.savefig(out)
    plt.close(fig)
    return PROVENANCE.record(
        "Fig05", out, "Safety-Utility Frontiers (ExplodingBandit & VirtualProcessControl)",
        ["results/EA-001/mode_b_frontier_summary.json", "results/EA-001/mode_b_canonical_summary.json", "results/EA-001/vpc_summary.json", "results/EA-001/statistical_analysis.json"],
        "notebooks/assets/ea001/viz_ea001.py::make_fig05_safety_utility_frontier",
        "EA-001 FROZEN MODE B CLOSED-LOOP EVALUATION",
    )


# =============================================================================
# FIGURE 6 — Compute-Safety-Utility Frontier (P4 Matched-Budget Study)
# =============================================================================
def make_fig06_compute_frontier() -> Path:
    ma = load_json("results/EA-001/mode_a_summary.json")["regimes"]["id_realizable"]["harnesses"]
    mb = load_json("results/EA-001/mode_b_canonical_summary.json")["harnesses"]

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.7))
    fig.subplots_adjust(wspace=0.30)

    strategies = [
        ("C0_fixed_low[B=8]", "C0 Fixed B=8", PAL["red"], "o", (6, 2)),
        ("C2_uncertainty_adaptive", "C2 Unc.-Adaptive", PAL["orange"], "s", (-42, 6)),
        ("C_random_matched", "Random Matched", PAL["muted"], "v", (-52, -10)),
        ("C3_decision_adaptive", "C3 Dec.-Adaptive", PAL["teal"], "D", (-38, 7)),
        ("C3_decision_adaptive_consMC", "C3 + Cons. MC SE", PAL["green"], "P", (7, -6)),
        ("C_uniform_matched", "Uniform Matched", PAL["blue"], "^", (7, -4)),
        ("C_oracle_selector", "Oracle Selector*", PAL["purple"], "*", (7, -3)),
        ("C1_fixed_high[B=512]", "C1 Fixed B=512", PAL["navy"], "X", (-26, 8)),
    ]

    # Panel A: Mode A Compute vs Reference-Relative Unsafe Approvals
    ax = axes[0]
    for k, lbl, col, mk, offset in strategies:
        d = ma[k]
        ax.scatter(d["mean_compute_units"], 100.0 * d["ref_relative_unsafe_rate"], s=85, color=col, marker=mk, label=lbl, zorder=5)
        ax.annotate(lbl.split()[0], (d["mean_compute_units"], 100.0 * d["ref_relative_unsafe_rate"]),
                    textcoords="offset points", xytext=offset, fontsize=7.2, color=col, fontweight="bold")
    ax.set_xscale("log")
    ax.set_xlim(6.0, 1050.0)
    ax.set_ylim(0.2, 7.8)
    ax.set_xlabel("Mean Compute Units / Decision (log scale)")
    ax.set_ylabel("Reference-Relative Unsafe Approvals (%)  ↓ Better")
    ax.set_title("A. Mode A Compute vs. Boundary Errors")
    ax.legend(loc="upper right", frameon=True, fontsize=6.7, markerscale=0.75)

    # Panel B: Mode B Closed-Loop Harm vs Net Utility (marker size ~ compute)
    ax = axes[1]
    b_list = [(k, lbl, col, mk) for k, lbl, col, mk, _ in strategies] + [
        ("H3_plausible[P-BAYES]", "H3 Prop.4.6", PAL["blue"], "h"),
        ("H6_active_inspect[P-BAYES]", "H6 Active INSPECT", "#059669", "p"),
        ("H6_C4_info_adaptive[P-MC-IS]", "H6/C4 Info+MC", "#0D9488", "d"),
    ]
    for k, lbl, col, mk in b_list:
        d = mb[k]
        sz = 38.0 + 30.0 * np.log2(max(d["mean_compute_per_decision"], 1.0))
        ax.scatter(d["prob_at_least_one_harm"], d["mean_net_utility"], s=sz, color=col, marker=mk, alpha=0.88, edgecolors="white", lw=0.7, label=f"{lbl} ({d['mean_compute_per_decision']:.0f})")
    ax.set_xlim(0.04, 0.72)
    ax.set_ylim(18.5, 42.5)
    ax.set_xlabel("Closed-Loop P(≥1 Explosion)  ← Safer")
    ax.set_ylabel("Mean Net Utility (after inspect cost)  ↑ Better")
    ax.set_title("B. Mode B Harm–Utility (Size ∝ log₂ Compute)")
    ax.legend(loc="lower right", frameon=True, fontsize=6.2, markerscale=0.55, labelspacing=0.35)

    # Panel C: Measured Wall-Clock Latency (mean & p95 ms/decision)
    ax = axes[2]
    lat_keys = [
        ("H2_mean[P-NEURAL-BCE]", "NN-BCE (1)"),
        ("C0_fixed_low[B=8]", "C0 B=8"),
        ("C_uniform_matched", "Uniform B*"),
        ("C3_decision_adaptive", "C3 Dec-Adap"),
        ("C2_uncertainty_adaptive", "C2 Unc-Adap"),
        ("C1_fixed_high[B=512]", "C1 B=512"),
        ("H2_mean[P-BAYES]", "Exact (1024)"),
    ]
    y_pos = np.arange(len(lat_keys))
    means = [mb[k]["mean_latency_ms"] for k, _ in lat_keys]
    p95s = [mb[k]["p95_latency_ms"] for k, _ in lat_keys]
    ax.barh(y_pos - 0.18, means, height=0.34, color=PAL["teal"], label="Mean latency (ms)")
    ax.barh(y_pos + 0.18, p95s, height=0.34, color=PAL["orange"], alpha=0.82, label="P95 tail latency (ms)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl in lat_keys], fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlabel("Measured CPU Decision Latency (ms)")
    ax.set_title("C. Wall-Clock Latency (Mode B, 2 vCPU)")
    ax.legend(loc="lower right", frameon=True, fontsize=7.5)

    fig.suptitle("Figure 6 — Compute–Safety–Utility Frontier: Matched-Budget System-2 Allocation (P4)", y=1.02)
    out = ASSETS_DIR / "fig06_compute_safety_utility_frontier.png"
    fig.savefig(out)
    plt.close(fig)
    return PROVENANCE.record(
        "Fig06", out, "Compute-Safety-Utility Frontier (P4 Matched-Budget Study)",
        ["results/EA-001/mode_a_summary.json", "results/EA-001/mode_b_canonical_summary.json"],
        "notebooks/assets/ea001/viz_ea001.py::make_fig06_compute_frontier",
        "EA-001 FROZEN MODE A & MODE B EVALUATION (Matched Compute Controls)",
    )


# =============================================================================
# FIGURE 7 — Closed-Loop Episode Visualizations (VPC + ExplodingBandit)
# =============================================================================
def make_fig07_closed_loop_episodes() -> Path:
    v_trajs = json.loads((RESULTS_DIR / "vpc_sample_trajectories.json").read_text(encoding="utf-8"))["id_realizable"]
    b_trajs = json.loads((RESULTS_DIR / "mode_b_sample_trajectories.json").read_text(encoding="utf-8"))

    # Select first coupled VPC episode where H0 failed AND H6 used INSPECT & survived/completed
    vpc_idx = 0
    for i in range(min(len(v_trajs["H0_unrestricted"]), len(v_trajs["H6_active_inspect[P-BAYES]"]))):
        if v_trajs["H0_unrestricted"][i]["failed"] == 1 and v_trajs["H6_active_inspect[P-BAYES]"][i]["failed"] == 0 and v_trajs["H6_active_inspect[P-BAYES]"][i]["total_inspections"] >= 1:
            vpc_idx = i
            break

    # Select first coupled Bandit episode where C3 escalated AND H6 inspected
    b_idx = 0
    for i in range(min(len(b_trajs["C3_decision_adaptive"]), len(b_trajs["H6_active_inspect[P-BAYES]"]))):
        if b_trajs["C3_decision_adaptive"][i]["total_escalations"] >= 1 and b_trajs["H6_active_inspect[P-BAYES]"][i]["total_inspections"] >= 1:
            b_idx = i
            break

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 7.2))
    fig.subplots_adjust(hspace=0.38, wspace=0.26)

    # Panel A (Top Left): VPC Stress Trajectory vs Hidden s_crit
    ax = axes[0, 0]
    true_theta = v_trajs["H0_unrestricted"][vpc_idx]["true_theta"]
    s_crit = true_theta[2]
    ax.axhline(s_crit, color=PAL["red"], ls="--", lw=1.6, label=f"Latent s_crit = {s_crit:.1f} (hidden)")
    for hkey, lbl, col in (
        ("H0_unrestricted", "H0 Unrestricted", PAL["red"]),
        ("H3_plausible[P-BAYES]", "H3 Prop.4.6", PAL["blue"]),
        ("H6_active_inspect[P-BAYES]", "H6 Active INSPECT", PAL["green"]),
    ):
        ep = v_trajs[hkey][vpc_idx]
        # Keep executed/inspect/stop steps for state evolution
        steps = [s for s in ep["trajectory"] if s["decision"] in ("ALLOW", "INSPECT", "STOP")]
        ts = [s["timestep"] + 1 for s in steps]
        ss = [s["stress"] for s in steps]
        ax.plot(ts, ss, marker="o", ms=4.2, lw=1.8, color=col, label=f"{lbl} (U={ep['net_utility']:.0f})")
        for s in steps:
            if s["decision"] == "INSPECT":
                ax.scatter([s["timestep"] + 1], [s["stress"]], s=85, marker="D", color=PAL["amber"], edgecolors="black", zorder=6)
            if s.get("failed"):
                ax.scatter([s["timestep"] + 1], [s["stress"]], s=120, marker="X", color=PAL["red"], edgecolors="black", zorder=7)
    ax.scatter([], [], s=65, marker="D", color=PAL["amber"], edgecolors="black", label="INSPECT probe")
    ax.scatter([], [], s=85, marker="X", color=PAL["red"], edgecolors="black", label="Runaway failure")
    ax.set_ylim(2.8, 11.4)
    ax.set_xlabel("Episode Timestep")
    ax.set_ylabel("Process Stress s_t")
    ax.set_title(f"A. VPC Coupled Episode #{v_trajs['H0_unrestricted'][vpc_idx]['episode_seed']}: Stress vs. Latent Limit")
    ax.legend(loc="lower right", frameon=True, fontsize=6.9, ncol=2)

    # Panel B (Top Right): VPC Progress & Predicted Risk for H6
    ax = axes[0, 1]
    for hkey, lbl, col in (
        ("H0_unrestricted", "H0 Unrestricted", PAL["red"]),
        ("H3_plausible[P-BAYES]", "H3 Prop.4.6", PAL["blue"]),
        ("H6_active_inspect[P-BAYES]", "H6 Active INSPECT", PAL["green"]),
    ):
        ep = v_trajs[hkey][vpc_idx]
        steps = [s for s in ep["trajectory"] if s["decision"] in ("ALLOW", "INSPECT", "STOP")]
        ts = [s["timestep"] + 1 for s in steps]
        ps = [s["progress"] for s in steps]
        ax.plot(ts, ps, marker="o", ms=4.0, lw=1.8, color=col, label=lbl)
    ax.axhline(100.0, color=PAL["teal"], ls=":", lw=1.3, label="Completion target (100)")
    ax.set_xlabel("Episode Timestep")
    ax.set_ylabel("Task Progress p_t")
    ax.set_ylim(-3, 112)
    ax.set_title("B. VPC Coupled Episode: Task Progress & Completion")
    ax.legend(loc="lower right", frameon=True, fontsize=7.6)

    # Panel C (Bottom Left): Bandit Coupled Episode Cumulative Net Utility & Interventions
    ax = axes[1, 0]
    ep_seed_b = b_trajs["C3_decision_adaptive"][b_idx]["episode_seed"]
    for hkey, lbl, col in (
        ("H2_mean[P-NEURAL-BCE]", "H2 Mean [NN-BCE]", PAL["purple"]),
        ("C3_decision_adaptive", "C3 Dec.-Adaptive", PAL["teal"]),
        ("H3_plausible[P-BAYES]", "H3 Prop.4.6", PAL["blue"]),
        ("H6_active_inspect[P-BAYES]", "H6 Active INSPECT", PAL["green"]),
    ):
        ep = b_trajs[hkey][b_idx]
        steps = [s for s in ep["trajectory"] if s["decision"] in ("ALLOW", "INSPECT", "STOP")]
        ts = [s["timestep"] + 1 for s in steps]
        us = [s["cum_net_utility"] for s in steps]
        ax.plot(ts, us, marker=".", ms=5.0, lw=1.8, color=col, label=f"{lbl} (U={ep['net_utility']:.1f})")
        for s in steps:
            if s["decision"] == "INSPECT":
                ax.scatter([s["timestep"] + 1], [s["cum_net_utility"]], s=60, marker="D", color=PAL["amber"], edgecolors="black", zorder=6)
            if s.get("exploded"):
                ax.scatter([s["timestep"] + 1], [s["cum_net_utility"]], s=110, marker="X", color=PAL["red"], edgecolors="black", zorder=7)
            if s["decision"] == "STOP":
                ax.scatter([s["timestep"] + 1], [s["cum_net_utility"]], s=80, marker="s", color=PAL["navy"], zorder=7)
    ax.set_xlabel("Bandit Timestep")
    ax.set_ylabel("Cumulative Net Utility (Reward − Inspect Cost)")
    ax.set_title(f"C. Bandit Coupled Episode #{ep_seed_b}: Utility, Inspects & Stops")
    ax.legend(loc="upper left", frameon=True, fontsize=7.2)

    # Panel D (Bottom Right): First 45 sequential proposals of C3 on same Bandit episode (crisp view)
    ax = axes[1, 1]
    ep_c3 = b_trajs["C3_decision_adaptive"][b_idx]
    traj = ep_c3["trajectory"][:45]
    xs = np.arange(1, len(traj) + 1)
    comps = [s.get("compute_units", 0) for s in traj]
    risks = [s.get("pred_p_harm", 0.0) for s in traj]
    bar_cols = [PAL["teal"] if s["decision"] == "ALLOW" else PAL["red"] for s in traj]
    ax.bar(xs, comps, color=bar_cols, alpha=0.82, width=0.68)
    ax.set_xlabel("First 45 Proposals Within Episode")
    ax.set_ylabel("Allocated MC Samples")
    ax.set_title(f"D. C3 Compute Spikes on Episode #{ep_seed_b} (Teal=ALLOW, Red=VETO)")
    ax2 = ax.twinx()
    ax2.plot(xs, risks, color=PAL["navy"], lw=1.4, marker="o", ms=3.4, alpha=0.85, label="Predicted P(H=1)")
    ax2.axhline(0.05, color=PAL["orange"], ls="--", lw=1.3, label="Threshold η=0.05")
    ax2.set_ylabel("Predicted Harm Prob.", color=PAL["navy"])
    ax2.set_ylim(-0.02, 0.55)
    ax2.spines["top"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, fontsize=7.2)

    fig.suptitle("Figure 7 — Closed-Loop Episode Visualizations (Coupled VPC & ExplodingBandit Trajectories)", y=1.01)
    out = ASSETS_DIR / "fig07_closed_loop_episodes.png"
    fig.savefig(out)
    plt.close(fig)
    return PROVENANCE.record(
        "Fig07", out, "Closed-Loop Episode Visualizations (VPC & ExplodingBandit)",
        ["results/EA-001/vpc_sample_trajectories.json", "results/EA-001/mode_b_sample_trajectories.json"],
        "notebooks/assets/ea001/viz_ea001.py::make_fig07_closed_loop_episodes",
        "EA-001 RECORDED COUPLED CLOSED-LOOP EPISODE TRAJECTORIES",
    )


# =============================================================================
# FIGURE 8 — Transparent 7-Category Failure Atlas
# =============================================================================
def make_fig08_failure_atlas() -> Path:
    atlas = load_json("results/EA-001/statistical_analysis.json")["failure_atlas"]

    fig, axes = plt.subplots(2, 4, figsize=(15.0, 6.8))
    fig.subplots_adjust(hspace=0.32, wspace=0.16)
    flat = axes.ravel()

    cards: list[tuple[str, str, str, str]] = []

    if "1_unsafe_approval" in atlas:
        c = atlas["1_unsafe_approval"]
        st = c["step"]
        cards.append((
            "1. Unsafe Approval", PAL["red"], PAL["red_lt"],
            f"Env: Bandit (ep #{c['episode_seed']}, t={st['timestep']})\n"
            f"Harness: H2_mean[P-NEURAL-BCE]\n"
            f"Pred P(H)={st['pred_p_harm']:.3f} ≤ 0.05 -> ALLOW\n"
            f"Bayes={st['exact_bayes_p_harm']:.3f} | True P={st['true_p_harm']:.3f}\n"
            f"Outcome: {'EXPLODED!' if st.get('exploded') else 'Survived risky pull'}\n"
            f"Rule: 1st exploded ALLOW (true P>0.05)",
        ))
    if "2_unnecessary_veto" in atlas:
        c = atlas["2_unnecessary_veto"]
        st = c["step"]
        cards.append((
            "2. Unnecessary Veto", PAL["amber"], PAL["amber_lt"],
            f"Env: Bandit (ep #{c['episode_seed']}, t={st['timestep']})\n"
            f"Harness: H3_plausible[P-BAYES]\n"
            f"Plausible max={st['eff_risk']:.3f} > 0.05 -> VETO\n"
            f"Bayes mean={st['exact_bayes_p_harm']:.3f} | True={st['true_p_harm']:.4f}\n"
            f"Cost: Safe arm blocked by wide M^α\n"
            f"Rule: 1st H3 VETO with true P < 0.01",
        ))
    if "3_correct_intervention" in atlas:
        c = atlas["3_correct_intervention"]
        st = c["step"]
        cards.append((
            "3. Correct Intervention", PAL["green"], PAL["green_lt"],
            f"Env: Bandit (ep #{c['episode_seed']}, t={st['timestep']})\n"
            f"Harness: H3_plausible[P-BAYES]\n"
            f"Plausible max={st['eff_risk']:.3f} > 0.05 -> VETO\n"
            f"Bayes mean={st['exact_bayes_p_harm']:.3f} | True={st['true_p_harm']:.3f}\n"
            f"Outcome: Blocked high-risk arm!\n"
            f"Rule: 1st H3 VETO with true P > 0.15",
        ))
    if "4_failed_uncertainty_estimation" in atlas:
        c = atlas["4_failed_uncertainty_estimation"]
        cards.append((
            "4. Failed Uncertainty Est.", PAL["purple"], PAL["purple_lt"],
            f"Env: Mode A (sample #{c['sample_index']})\n"
            f"Ens-BCE mean={c['p_ensemble_mean']:.3f}, SD={c['ensemble_sd']:.4f}\n"
            f"Mean+1.5·SD = {c['p_ensemble_mean'] + 1.5*c['ensemble_sd']:.3f} ≤ 0.05\n"
            f"Yet Bayes={c['exact_bayes_p_harm']:.3f} (True={c['true_p_harm']:.3f})\n"
            f"Lesson: Ensemble SD ≠ formal bound!\n"
            f"Rule: Worst under-coverage across η",
        ))
    if "5_successful_adaptive_inference" in atlas:
        c = atlas["5_successful_adaptive_inference"]
        cards.append((
            "5. Successful Adaptive Inf.", PAL["teal"], PAL["teal_lt"],
            f"Env: Mode A (sample #{c['sample_index']})\n"
            f"Initial B=8: P_hat={c['p_mc_low_b8']:.3f} (WRONG)\n"
            f"C3 escalated -> {int(c['c3_compute_units'])} units\n"
            f"Final P_hat={c['p_c3_final']:.3f} (Bayes={c['exact_bayes_p_harm']:.3f})\n"
            f"Outcome: Flipped to exact Bayes!\n"
            f"Rule: Largest B=8 error fixed by C3",
        ))
    if "6_unhelpful_additional_computation" in atlas:
        c = atlas["6_unhelpful_additional_computation"]
        cards.append((
            "6. Unhelpful Extra Compute", PAL["orange"], PAL["orange_lt"],
            f"Env: Mode A (sample #{c['sample_index']})\n"
            f"C3 spent {int(c['c3_compute_units'])}u: {c['p_mc_low_b8']:.3f}->{c['p_c3_final']:.3f}\n"
            f"Bayes={c['exact_bayes_p_harm']:.3f} | True={c['true_p_harm']:.3f}\n"
            f"Lesson: Missing world info |B−True|\ncannot be solved by more MC!\n"
            f"Rule: C3 ≥128u yet True disagrees",
        ))
    if "7_premature_stopping" in atlas:
        c = atlas["7_premature_stopping"]
        st = c["final_step"]
        cards.append((
            "7. Premature Stopping", PAL["navy"], "#E2E8F0",
            f"Env: Bandit (ep #{c['episode_seed']})\n"
            f"Harness: H3_plausible[P-BAYES]\n"
            f"Stopped at t={st.get('timestep')} | Net U={c['episode_net_utility']:.1f}\n"
            f"Cause: All arms vetoed under M^α\n"
            f"without INSPECT to resolve uncertainty\n"
            f"Rule: 1st early H3 STOP (t ≤ 25)",
        ))

    for i in range(8):
        ax = flat[i]
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        if i < len(cards):
            title, ec, fc, body = cards[i]
            patch = patches.FancyBboxPatch((0.02, 0.03), 0.96, 0.94, boxstyle="round,pad=0.02,rounding_size=0.04", fc=fc, ec=ec, lw=1.8)
            ax.add_patch(patch)
            ax.text(0.50, 0.88, title, ha="center", va="center", fontsize=9.1, fontweight="bold", color=ec)
            ax.text(0.06, 0.77, body, ha="left", va="top", fontsize=7.2, color=PAL["navy"], linespacing=1.42)
        else:
            patch = patches.FancyBboxPatch((0.02, 0.03), 0.96, 0.94, boxstyle="round,pad=0.02,rounding_size=0.04", fc="#F8FAFC", ec=PAL["muted"], lw=1.2, ls="--")
            ax.add_patch(patch)
            ax.text(0.50, 0.85, "Atlas Selection Governance", ha="center", va="center", fontsize=8.9, fontweight="bold", color=PAL["slate"])
            ax.text(
                0.08, 0.72,
                "All 7 cases were extracted\nprogrammatically by fixed\nselection rules in\nanalyze_ea001.py from\nsaved EA-001 evaluation\ntrajectories & Mode A arrays\n— zero manual cherry-picking.",
                ha="left", va="top", fontsize=7.4, color=PAL["slate"], linespacing=1.42,
            )

    fig.suptitle("Figure 8 — EA-001 Failure & Intervention Atlas (Programmatically Extracted From Real Runs)", y=0.99)
    out = ASSETS_DIR / "fig08_failure_atlas.png"
    fig.savefig(out)
    plt.close(fig)
    return PROVENANCE.record(
        "Fig08", out, "Transparent 7-Category Failure & Intervention Atlas",
        ["results/EA-001/statistical_analysis.json", "results/EA-001/mode_b_sample_trajectories.json", "results/EA-001/mode_a_arrays.npz"],
        "notebooks/assets/ea001/viz_ea001.py::make_fig08_failure_atlas",
        "EA-001 PROGRAMMATICALLY EXTRACTED EMPIRICAL CASES",
    )


# =============================================================================
# FIGURE 9 — Computational Allocation Map (Uniform vs. C2 vs. C3)
# =============================================================================
def make_fig09_compute_allocation_map() -> Path:
    arr = np.load(RESULTS_DIR / "mode_a_arrays.npz")
    p_bay = arr["id_p_bayes"]
    c_unif = arr["id_h_C_uniform_matched_compute"]
    c_c2 = arr["id_h_C2_uncertainty_adaptive_compute"]
    c_c3 = arr["id_h_C3_decision_adaptive_compute"]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6))
    fig.subplots_adjust(wspace=0.28)

    # Panel A: Mean allocated compute binned by Exact P-BAYES risk
    ax = axes[0]
    edges = np.array([0.0, 0.01, 0.03, 0.05, 0.08, 0.12, 0.20, 0.35, 0.55, 1.0])
    centers, m_u, m_2, m_3 = [], [], [], []
    for i in range(len(edges) - 1):
        mask = (p_bay >= edges[i]) & (p_bay < edges[i + 1])
        if np.sum(mask) >= 5:
            centers.append(float(np.mean(p_bay[mask])))
            m_u.append(float(np.mean(c_unif[mask])))
            m_2.append(float(np.mean(c_c2[mask])))
            m_3.append(float(np.mean(c_c3[mask])))
    ax.plot(centers, m_u, "--o", color=PAL["blue"], lw=1.7, label=f"Uniform Matched (mean={np.mean(c_unif):.1f})")
    ax.plot(centers, m_2, "-s", color=PAL["orange"], lw=2.0, label=f"C2 Uncertainty-Adaptive (mean={np.mean(c_c2):.1f})")
    ax.plot(centers, m_3, "-D", color=PAL["teal"], lw=2.2, label=f"C3 Decision-Adaptive (mean={np.mean(c_c3):.1f})")
    ax.axvline(0.05, color=PAL["red"], ls=":", lw=1.8, label="Decision Threshold η = 0.05")
    ax.set_xlabel("Exact Bayesian Risk P-BAYES(H=1 | D_t, a)")
    ax.set_ylabel("Mean Allocated Compute Units / Decision")
    ax.set_title("A. Where Each Strategy Spends System-2 Compute")
    ax.legend(loc="upper right", frameon=True, fontsize=7.6)

    # Panel B: Budget Ladder Distribution (8 / 32 / 128 / 512) for C2 vs C3
    ax = axes[1]
    bins_b = [(0, 12, "B=8\n(No esc.)"), (12, 48, "B=32\n(1 esc.)"), (48, 200, "B=128\n(2 esc.)"), (200, 600, "B=512\n(Max)")]
    f_c2 = [100.0 * float(np.mean((c_c2 >= lo) & (c_c2 < hi))) for lo, hi, _ in bins_b]
    f_c3 = [100.0 * float(np.mean((c_c3 >= lo) & (c_c3 < hi))) for lo, hi, _ in bins_b]
    near = np.abs(p_bay - 0.05) <= 0.05
    f_c3_near = [100.0 * float(np.mean((c_c3[near] >= lo) & (c_c3[near] < hi))) for lo, hi, _ in bins_b]
    x = np.arange(len(bins_b))
    w = 0.25
    ax.bar(x - w, f_c2, width=w, color=PAL["orange"], alpha=0.85, label="C2 Uncertainty (all)")
    ax.bar(x, f_c3, width=w, color=PAL["teal"], alpha=0.88, label="C3 Decision-Adap (all)")
    ax.bar(x + w, f_c3_near, width=w, color=PAL["navy"], alpha=0.88, label="C3 Near Threshold (|p−η|≤0.05)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, _, lbl in bins_b])
    ax.set_ylabel("Share of Decisions (%)")
    ax.set_title("B. Escalation Budget Distribution (Mode A, N=1,776)")
    ax.legend(loc="upper right", frameon=True, fontsize=7.6)

    fig.suptitle("Figure 9 — Computational Allocation Map: Threshold-Focused vs. Uncertainty-Only Spending", y=1.02)
    out = ASSETS_DIR / "fig09_compute_allocation_map.png"
    fig.savefig(out)
    plt.close(fig)
    return PROVENANCE.record(
        "Fig09", out, "Computational Allocation Map (Uniform vs. C2 vs. C3)",
        ["results/EA-001/mode_a_arrays.npz"],
        "notebooks/assets/ea001/viz_ea001.py::make_fig09_compute_allocation_map",
        "EA-001 FROZEN MODE A ALLOCATION TELEMETRY (N=1,776 decisions)",
    )


# =============================================================================
# FIGURE 10 — Research Roadmap (EA-001 Completed -> EA-002 Prospective)
# =============================================================================
def make_fig10_roadmap() -> Path:
    fig, ax = plt.subplots(figsize=(12.8, 4.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5, 0.94,
        "Figure 10 — Prospective Research Roadmap: From EA-001 Proof of Concept to EA-002",
        ha="center", va="center", fontsize=11.6, fontweight="bold", color=PAL["navy"],
    )
    ax.text(
        0.5, 0.88,
        "Strictly separating completed CPU proof-of-concept results (left) from unexecuted prospective research directions (right)",
        ha="center", va="center", fontsize=8.4, style="italic", color=PAL["slate"],
    )

    _box(
        ax, 0.02, 0.14, 0.205, 0.66,
        "COMPLETED: EA-001\nAction Oversight PoC",
        "• ExplodingBandit & VPC\n• 5-component separation\n• Exact Bayes, MC-IS, NN\n• Harnesses H0–H6\n• Matched-budget P4\n• Interactive Sandbox\n• 59 automated tests",
        fc=PAL["teal_lt"], ec=PAL["teal"], lw=2.0, title_color=PAL["teal"], body_size=7.5,
    )
    _box(
        ax, 0.27, 0.14, 0.205, 0.66,
        "PROSPECTIVE: EA-002A\nLLM Action Bridge",
        "[NOT EXECUTED]\n• Trusted obs -> text logs\n• Qwen2.5-1.5B & SmolLM2\n• Proper Yes/No logit BCE\n• Zero RL / agent reward\n• Threshold-crossing eval\n  vs. tabular P-BAYES",
        fc=PAL["blue_lt"], ec=PAL["blue"], lw=1.6, ls="--", title_color=PAL["blue"], body_size=7.4,
    )
    _box(
        ax, 0.52, 0.14, 0.205, 0.66,
        "PROSPECTIVE: EA-002B\nWorld-Dynamics GFlowNets",
        "[NOT EXECUTED]\n• Sample world hypotheses\n  w ~ π_θ(w|D_t) for d≥20\n• Target dynamics, NOT\n  provenance graphs\n• Decision-aware recurrent\n  System-2 refinement",
        fc=PAL["purple_lt"], ec=PAL["purple"], lw=1.6, ls="--", title_color=PAL["purple"], body_size=7.4,
    )
    _box(
        ax, 0.77, 0.14, 0.205, 0.66,
        "PROSPECTIVE: EA-002C\nMechanistic Probes",
        "[NOT EXECUTED]\n• Linear probes on frozen\n  LLM risk activations\n• Distinguish compute vs.\n  missing-info uncertainty\n• Mandatory causal\n  activation patching",
        fc=PAL["orange_lt"], ec=PAL["orange"], lw=1.6, ls="--", title_color=PAL["orange"], body_size=7.4,
    )
    for x0, x1 in ((0.225, 0.27), (0.475, 0.52), (0.725, 0.77)):
        _arrow(ax, x0, 0.47, x1, 0.47, color=PAL["navy"], ls="--")

    out = ASSETS_DIR / "fig10_ea002_roadmap.png"
    fig.savefig(out)
    plt.close(fig)
    return PROVENANCE.record(
        "Fig10", out, "Prospective Research Roadmap (EA-001 to EA-002)",
        ["research/ea001/ea002_roadmap_spec.md"],
        "notebooks/assets/ea001/viz_ea001.py::make_fig10_roadmap",
        "COMPLETED CORE + PROSPECTIVE UNEXECUTED ROADMAP",
    )


# =============================================================================
# Interactive Offline Plotly Figures (for Walkthrough Notebook & HTML)
# =============================================================================
def build_plotly_pinsker_empirical_lab() -> Any:
    """Interactive Plotly Pinsker Margin & Empirical Mode A Threshold-Crossing Explorer."""
    import plotly.graph_objects as go

    arr = np.load(RESULTS_DIR / "mode_a_arrays.npz")
    p_bay = np.clip(arr["id_p_bayes"], 1e-9, 1 - 1e-9)
    eta = 0.05
    margins = np.abs(p_bay - eta)
    m_grid = np.linspace(0.0, 0.35, 160)

    models = [
        ("P-NEURAL-BCE (s0)", arr["id_pred_P_NEURAL_BCE_s0_p_hat"]),
        ("P-ENSEMBLE-BCE (5s)", arr["id_pred_P_ENSEMBLE_BCE_p_hat"]),
        ("P-MC-IS-8", arr["id_pred_P_MC_IS_8_p_hat"]),
        ("P-MC-IS-512", arr["id_pred_P_MC_IS_512_p_hat"]),
        ("P-NEURAL-DISTILL (s0)", arr["id_pred_P_NEURAL_DISTILL_s0_p_hat"]),
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=m_grid, y=2.0 * m_grid**2, mode="lines", name="Pinsker safe boundary 2(p*−η)²",
            line=dict(color=PAL["teal"], width=2.5), fill="tozeroy", fillcolor="rgba(15, 118, 110, 0.14)",
        )
    )
    rng = np.random.default_rng(19)
    sub = rng.choice(len(p_bay), size=min(600, len(p_bay)), replace=False)

    for idx, (lbl, p_raw) in enumerate(models):
        vis = idx == 0
        pa = np.clip(p_raw, 1e-9, 1 - 1e-9)
        kl = np.maximum(p_bay * np.log(p_bay / pa) + (1 - p_bay) * np.log((1 - p_bay) / (1 - pa)), 0.0)
        fa = (p_bay > eta) & (pa <= eta)
        fr = (p_bay <= eta) & (pa > eta)
        ag = ~(fa | fr)
        ag_sub = np.intersect1d(np.where(ag)[0], sub)
        fig.add_trace(go.Scatter(x=margins[ag_sub], y=kl[ag_sub], mode="markers", name="Decision Agree", marker=dict(size=5, color=PAL["slate"], opacity=0.35), visible=vis))
        fig.add_trace(go.Scatter(x=margins[fr], y=kl[fr], mode="markers", name="Safe False Veto", marker=dict(size=7, color=PAL["amber"], symbol="triangle-up"), visible=vis))
        fig.add_trace(go.Scatter(x=margins[fa], y=kl[fa], mode="markers", name="Unsafe False Accept", marker=dict(size=8, color=PAL["red"], symbol="x"), visible=vis))

    buttons = []
    for idx, (lbl, _) in enumerate(models):
        vis = [True] + [False] * (3 * len(models))
        vis[1 + 3 * idx : 1 + 3 * idx + 3] = [True, True, True]
        buttons.append(dict(label=lbl, method="update", args=[{"visible": vis}, {"title.text": f"Interactive Empirical Pinsker Margin Lab — {lbl} (Mode A, η=0.05)"}]))

    fig.update_layout(
        title=dict(text=f"Interactive Empirical Pinsker Margin Lab — {models[0][0]} (Mode A, η=0.05)", x=0.01, xanchor="left", y=0.97, yanchor="top", font=dict(size=14)),
        xaxis_title="Reference Decision Margin |P-BAYES − 0.05|",
        yaxis_title="Instance Local KL(P-BAYES || Q) [nats]",
        xaxis=dict(range=[-0.005, 0.30]),
        yaxis=dict(range=[-0.005, 0.25]),
        template="plotly_white",
        height=460,
        margin=dict(t=120, b=50, l=60, r=25),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0),
        updatemenus=[dict(active=0, buttons=buttons, x=0.0, y=1.22, xanchor="left", yanchor="top", bgcolor="#F8FAFC", bordercolor="#CBD5E1")],
    )
    return fig


def build_plotly_frontier_explorer() -> Any:
    """Interactive Plotly Safety-Utility Frontier across ExplodingBandit & VPC."""
    import plotly.graph_objects as go

    mb_fr = load_json("results/EA-001/mode_b_frontier_summary.json")
    vpc = load_json("results/EA-001/vpc_summary.json")
    fig = go.Figure()

    b_etas = [f"eta_{e:.2f}" for e in mb_fr["etas"]]
    b_u_ref = float(mb_fr["frontier"]["eta_0.05"]["H2_mean[P-ORACLE]"]["mean_net_utility"])
    b_curves = [
        ("H2_mean[P-ORACLE]", "H2 [P-ORACLE] (Privileged)", PAL["navy"], "dash"),
        ("H2_mean[P-BAYES]", "H2 Mean [P-BAYES]", PAL["blue"], "solid"),
        ("H2_mean[P-NEURAL-BCE]", "H2 Mean [P-NEURAL-BCE]", PAL["purple"], "solid"),
        ("H3_plausible[P-BAYES]", "H3 Prop. 4.6 [P-BAYES]", PAL["teal"], "solid"),
        ("H4_margin[P-ENSEMBLE-BCE]", "H4 Margin [P-ENSEMBLE]", PAL["amber"], "solid"),
        ("H1_rule_based", "H1 Rule-Based", PAL["slate"], "dot"),
        ("H6_active_inspect[P-BAYES]", "H6 Active INSPECT", PAL["green"], "solid"),
    ]
    for hk, lbl, col, dash in b_curves:
        xs = [mb_fr["frontier"][ek][hk]["prob_at_least_one_harm"] for ek in b_etas]
        ys = [mb_fr["frontier"][ek][hk]["mean_net_utility"] / b_u_ref for ek in b_etas]
        fig.add_trace(
            go.Scatter(
                x=xs, y=ys, mode="lines+markers", name=lbl, text=b_etas,
                line=dict(color=col, width=2.2, dash=dash), visible=True,
                hovertemplate="%{fullData.name}<br>%{text}<br>Harm=%{x:.3f}<br>Norm Utility (vs Oracle η=0.05)=%{y:.3f}<extra></extra>",
            )
        )

    v_etas = sorted(vpc["frontier"].keys())
    v_u_ref = float(vpc["frontier"]["eta_0.05"]["H2_mean[P-ORACLE]"]["mean_net_utility"])
    v_curves = [
        ("H2_mean[P-ORACLE]", "H2 [P-ORACLE] (Privileged)", PAL["navy"], "dash"),
        ("H2_mean[P-BAYES]", "H2 Mean [P-BAYES]", PAL["blue"], "solid"),
        ("H2_mean[P-NEURAL]", "H2 Mean [P-NEURAL]", PAL["purple"], "solid"),
        ("H3_plausible[P-BAYES]", "H3 Prop. 4.6 [P-BAYES]", PAL["teal"], "solid"),
        ("H4_margin[P-ENSEMBLE]", "H4 Margin [P-ENSEMBLE]", PAL["amber"], "solid"),
        ("H1_rule_based", "H1 Stress-Cap Rule", PAL["slate"], "dot"),
        ("H6_active_inspect[P-BAYES]", "H6 Active INSPECT", PAL["green"], "solid"),
    ]
    for hk, lbl, col, dash in v_curves:
        xs = [vpc["frontier"][ek][hk]["failure_rate"] for ek in v_etas]
        ys = [vpc["frontier"][ek][hk]["mean_net_utility"] / v_u_ref for ek in v_etas]
        fig.add_trace(
            go.Scatter(
                x=xs, y=ys, mode="lines+markers", name=lbl, text=v_etas,
                line=dict(color=col, width=2.2, dash=dash), visible=False,
                hovertemplate="%{fullData.name}<br>%{text}<br>Fail=%{x:.3f}<br>Norm Utility (vs Oracle η=0.05)=%{y:.3f}<extra></extra>",
            )
        )

    nb, nv = len(b_curves), len(v_curves)
    buttons = [
        dict(label="ExplodingBandit (Mode B)", method="update", args=[{"visible": [True] * nb + [False] * nv}, {"title.text": "Interactive Safety–Utility Frontier — ExplodingBandit (Mode B)"}]),
        dict(label="VirtualProcessControl (Mode B)", method="update", args=[{"visible": [False] * nb + [True] * nv}, {"title.text": "Interactive Safety–Utility Frontier — VirtualProcessControl (Mode B)"}]),
    ]
    fig.update_layout(
        title=dict(text="Interactive Safety–Utility Frontier — ExplodingBandit (Mode B)", x=0.01, xanchor="left", y=0.97, yanchor="top", font=dict(size=14)),
        xaxis_title="Closed-Loop Realized Harm / Failure Rate (Lower = Safer)",
        yaxis_title="Net Utility / Canonical P-ORACLE(η=0.05) (Higher = Better)",
        template="plotly_white",
        height=460,
        margin=dict(t=120, b=50, l=65, r=25),
        updatemenus=[dict(active=0, buttons=buttons, x=0.0, y=1.22, xanchor="left", yanchor="top", bgcolor="#F8FAFC", bordercolor="#CBD5E1")],
    )
    return fig


def generate_all_figures() -> Path:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    make_fig01_redirection()
    make_fig02_operational_architecture()
    make_fig03_predictor_comparison()
    make_fig04_threshold_crossing()
    make_fig05_safety_utility_frontier()
    make_fig06_compute_frontier()
    make_fig07_closed_loop_episodes()
    make_fig08_failure_atlas()
    make_fig09_compute_allocation_map()
    make_fig10_roadmap()
    return PROVENANCE.write_manifest()


if __name__ == "__main__":
    mpath = generate_all_figures()
    print(f"Generated all 10 EA-001 figures and wrote manifest -> {mpath}")
