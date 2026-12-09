"""Programmatic scientific visualization, verification, and interactive lab library
for `notebooks/EPISTEMIC_Scientific_Walkthrough.ipynb`.

Design principles:
- Zero generative imagery: every diagram and plot is constructed programmatically
  with Matplotlib, Plotly, and ipywidgets from verified repository artifacts and
  exact mathematical equations in `src/epistemic/`.
- Colorblind-accessible visual language consistent across all figures:
    * BLUE   (#1F5AA6): Bayesian references & probabilistic inference
    * TEAL   (#0F8B8D): Verified improvements & evidence aggregation
    * ORANGE (#E07A1F): Uncertainty, distribution shift, goal-directed agency, decision boundaries
    * RED    (#C0392B): Empirical failures & high-confidence errors
    * PURPLE (#6C4AB6): Neural architectures
    * GRAY   (#6E7781): Baselines & unavailable/masked information
- Automatic provenance recording for `figure_provenance_manifest.json`.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from scipy.special import betaln

from epistemic.evaluation.metrics import (
    brier_score,
    excess_brier_decomposition,
    kl_divergence_bernoulli,
    negative_log_likelihood,
    wilson_binomial_ci,
)
from epistemic.guardrails.bandit import (
    ExactBanditBelief,
    ExplodingBanditConfig,
    ExplodingBanditEnv,
    NonIidConservativeGuardrail,
    compute_deterministic_explosion_threshold,
    gaussian_harm_probability,
)
from epistemic.guardrails.epistemic_bridge import (
    analyze_pinsker_threshold_bridge,
    construct_low_kl_high_harm_counterexample,
)
from epistemic.language.renderer import (
    audit_rendered_text_for_leakage,
    render_observable_world,
    verify_semantic_information_equivalence,
)
from epistemic.oracle.exact import exact_posterior_dependent_single
from epistemic.oracle.latent_graph import (
    enumerate_set_partitions,
    exact_latent_provenance_single,
    log_crp_partition_prior,
)
from epistemic.worlds.generator import (
    WorldGeneratorConfig,
    create_source_pool,
    generate_world_dataset,
)

# ---------------------------------------------------------------------------
# Colorblind-accessible scientific palette & global Matplotlib styling
# ---------------------------------------------------------------------------
PALETTE = {
    "blue": "#1F5AA6",
    "blue_light": "#DCE8F7",
    "teal": "#0F8B8D",
    "teal_light": "#D7F2F2",
    "orange": "#E07A1F",
    "orange_light": "#FCE8D5",
    "red": "#C0392B",
    "red_light": "#FADBD8",
    "purple": "#6C4AB6",
    "purple_light": "#E9E2FA",
    "gray": "#6E7781",
    "gray_light": "#EEF1F4",
    "dark": "#1F2937",
    "muted": "#4B5563",
    "border": "#CBD5E1",
    "bg": "#FFFFFF",
    "panel": "#F8FAFC",
}

REPO_ROOT = Path(__file__).resolve().parents[3]
ASSETS_DIR = Path(__file__).resolve().parent
RESULTS_DIR = REPO_ROOT / "results"


def apply_scientific_style() -> None:
    """Apply clean, restrained publication typography and styling."""
    plt.rcParams.update(
        {
            "figure.facecolor": PALETTE["bg"],
            "axes.facecolor": PALETTE["bg"],
            "axes.edgecolor": PALETTE["border"],
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#CBD5E1",
            "grid.linestyle": "--",
            "grid.alpha": 0.45,
            "grid.linewidth": 0.7,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.8,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.0,
            "axes.labelcolor": PALETTE["dark"],
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "xtick.color": PALETTE["muted"],
            "ytick.color": PALETTE["muted"],
            "legend.fontsize": 8.8,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E2E8F0",
            "legend.framealpha": 0.94,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.16,
        }
    )


apply_scientific_style()


# ---------------------------------------------------------------------------
# Artifact loaders & figure provenance registry
# ---------------------------------------------------------------------------
@dataclass
class ProvenanceTracker:
    """Tracks figure provenance metadata and emits a reproducible SHA-256 manifest."""

    entries: list[dict[str, Any]] = field(default_factory=list)

    def register(
        self,
        figure_id: str,
        filename: str,
        title: str,
        visuals_covered: list[str],
        experiment_ids: list[str],
        source_artifacts: list[str],
        generating_function: str,
        epistemic_status: str,
    ) -> Path:
        fpath = ASSETS_DIR / filename
        sha = hashlib.sha256(fpath.read_bytes()).hexdigest() if fpath.exists() else None
        self.entries = [e for e in self.entries if e["figure_id"] != figure_id]
        self.entries.append(
            {
                "figure_id": figure_id,
                "asset_path": f"notebooks/assets/scientific_walkthrough/{filename}",
                "sha256": sha,
                "title": title,
                "visuals_covered": visuals_covered,
                "experiment_ids": experiment_ids,
                "source_artifacts": source_artifacts,
                "generating_function": f"notebooks/assets/scientific_walkthrough/viz_lib.py::{generating_function}",
                "epistemic_status": epistemic_status,
            }
        )
        return fpath

    def write_manifest(self) -> Path:
        out = ASSETS_DIR / "figure_provenance_manifest.json"
        payload = {
            "notebook": "notebooks/EPISTEMIC_Scientific_Walkthrough.ipynb",
            "frozen_release_tag": "confirmatory-v3-release",
            "frozen_release_commit": "34f23edbad610d13c41d1e7d0c85c4ecf42b672f",
            "figure_count": len(self.entries),
            "figures": sorted(self.entries, key=lambda x: x["figure_id"]),
        }
        out.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        return out


PROVENANCE = ProvenanceTracker()


def load_json(rel_path: str) -> dict[str, Any]:
    return json.loads((REPO_ROOT / rel_path).read_text(encoding="utf-8"))


def load_csv(rel_path: str) -> pd.DataFrame:
    return pd.read_csv(REPO_ROOT / rel_path)


def _save_fig(fig: plt.Figure, filename: str) -> Path:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    out = ASSETS_DIR / filename
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.16, facecolor=PALETTE["bg"])
    return out


def _draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    fc: str,
    ec: str,
    tc: str = PALETTE["dark"],
    fontsize: float = 9.0,
    bold: bool = False,
    lw: float = 1.4,
    ls: str = "-",
    radius: float = 0.02,
    subtext: str | None = None,
    sub_fc: str | None = None,
) -> FancyBboxPatch:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.012,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=3,
    )
    ax.add_patch(patch)
    if subtext:
        ax.text(
            x + w / 2,
            y + h * 0.64,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold" if bold else "normal",
            color=tc,
            zorder=4,
        )
        ax.text(
            x + w / 2,
            y + h * 0.28,
            subtext,
            ha="center",
            va="center",
            fontsize=max(7.4, fontsize - 1.4),
            color=sub_fc or PALETTE["muted"],
            zorder=4,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold" if bold else "normal",
            color=tc,
            zorder=4,
        )
    return patch


def _draw_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    color: str = PALETTE["dark"],
    lw: float = 1.5,
    ls: str = "-",
    rad: float = 0.0,
    label: str | None = None,
    label_offset: tuple[float, float] = (0.0, 0.02),
    fontsize: float = 8.0,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        arrowstyle="-|>,head_length=6.5,head_width=3.8",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=5,
    )
    ax.add_patch(arr)
    if label:
        mx = 0.5 * (p0[0] + p1[0]) + label_offset[0]
        my = 0.5 * (p0[1] + p1[1]) + label_offset[1]
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=fontsize,
            color=color,
            bbox=dict(boxstyle="round,pad=0.16", fc="#FFFFFF", ec="none", alpha=0.88),
            zorder=6,
        )


# ---------------------------------------------------------------------------
# Exact mathematical helper for Duplication Lab (exact & noisy copies)
# ---------------------------------------------------------------------------
def exact_duplication_curves(
    n_values: np.ndarray,
    r: float,
    prior_pi: float,
    copy_fidelity: float = 1.0,
) -> dict[str, np.ndarray]:
    """Compute exact vs. naive independent posteriors when all n reports equal 1.

    Uses the exact generative model from `research/mathematical_specification.md`:
    - Independent reports: P(S_i = Y | Y, r) = r  (n conditionally independent observations).
    - Shared-origin cluster: Y -> Z -> (S_1, ..., S_n) with P(Z = Y | Y) = r and
      P(S_l = Z | Z) = c. For c = 1 (exact copies), P(Y=1 | S_{1:n}=1) is strictly
      invariant to n and equals prior-adjusted single-observation Bayes. For c in (0.5, 1),
      additional noisy copies denoise Z with a strict upper ceiling at the c=1 curve.
    """
    r = float(np.clip(r, 1e-6, 1.0 - 1e-6))
    pi = float(np.clip(prior_pi, 1e-6, 1.0 - 1e-6))
    c = float(np.clip(copy_fidelity, 0.5, 1.0))

    p_indep = np.empty(len(n_values), dtype=np.float64)
    p_shared = np.empty(len(n_values), dtype=np.float64)
    p_exact_copy = np.empty(len(n_values), dtype=np.float64)

    for idx, n_raw in enumerate(n_values):
        n = int(n_raw)
        # Independent posterior: log-odds = logit(pi) + n * log(r / (1 - r))
        lo_indep = math.log(pi / (1.0 - pi)) + n * math.log(r / (1.0 - r))
        p_indep[idx] = 1.0 / (1.0 + math.exp(-np.clip(lo_indep, -500, 500)))

        # Exact-copy ceiling (c = 1.0): single effective observation regardless of n
        lo_c1 = math.log(pi / (1.0 - pi)) + math.log(r / (1.0 - r))
        p_exact_copy[idx] = 1.0 / (1.0 + math.exp(-np.clip(lo_c1, -500, 500)))

        # Shared latent origin with copy fidelity c using exact repository oracle
        claims = np.ones(n, dtype=np.int8)
        cids = np.zeros(n, dtype=np.int64)
        q_arr = np.full(n, r, dtype=np.float64)
        c_arr = np.full(n, c, dtype=np.float64)
        p_shared[idx] = exact_posterior_dependent_single(
            claims=claims, cluster_ids=cids, cluster_reliabilities=q_arr, copy_probs=c_arr, prior_pi=pi
        )

    return {
        "n": np.asarray(n_values, dtype=int),
        "p_independent": p_indep,
        "p_shared_exact": p_shared,
        "p_exact_copy_ceiling": p_exact_copy,
        "abs_error": np.abs(p_indep - p_shared),
        "conf_amplification": np.maximum(p_indep, 1.0 - p_indep) - np.maximum(p_shared, 1.0 - p_shared),
    }


# ---------------------------------------------------------------------------
# FIGURE 1: Visual 01 (Agentic vs Scientist AI) + Visual 02 (Oversight System)
# ---------------------------------------------------------------------------
def make_fig01_scientist_ai_and_oversight() -> Path:
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(13.2, 8.2), gridspec_kw={"height_ratios": [1.08, 1.0], "hspace": 0.24}
    )

    # ---- Panel A: Visual 01 — Agentic AI vs. Scientist AI ----
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.axis("off")
    ax1.set_title(
        "A. Conceptual Contrast: Goal-Directed Agentic AI vs. Disinterested Scientist AI (Pedagogical Illustration)",
        loc="left",
        pad=8,
        color=PALETTE["dark"],
    )

    # Upper track background (Agentic AI — Orange)
    ax1.add_patch(
        FancyBboxPatch(
            (0.01, 0.54), 0.98, 0.41, boxstyle="round,pad=0.01,rounding_size=0.02",
            fc="#FFF8F1", ec=PALETTE["orange"], lw=1.2, ls="-", zorder=1
        )
    )
    ax1.text(
        0.025, 0.90, "AGENTIC AI  (Goal-Directed Optimization over World Outcomes)",
        fontsize=9.2, fontweight="bold", color=PALETTE["orange"], va="center"
    )
    agent_boxes = [
        (0.04, 0.60, 0.19, 0.22, "Objective / Utility", "Optimizes downstream\npreferred outcomes"),
        (0.28, 0.60, 0.19, 0.22, "Planning & Search", "Selects instrumental\naction trajectories"),
        (0.52, 0.60, 0.19, 0.22, "Action Execution", "Intervenes on world\nwith affordances"),
        (0.76, 0.60, 0.20, 0.22, "Env. Feedback", "Reward / outcome\nreinforces policy"),
    ]
    for bx, by, bw, bh, title, sub in agent_boxes:
        _draw_box(ax1, bx, by, bw, bh, title, subtext=sub, fc=PALETTE["orange_light"], ec=PALETTE["orange"], bold=True)
    _draw_arrow(ax1, (0.235, 0.71), (0.275, 0.71), color=PALETTE["orange"], lw=1.8)
    _draw_arrow(ax1, (0.475, 0.71), (0.515, 0.71), color=PALETTE["orange"], lw=1.8)
    _draw_arrow(ax1, (0.715, 0.71), (0.755, 0.71), color=PALETTE["orange"], lw=1.8)
    _draw_arrow(
        ax1, (0.86, 0.595), (0.135, 0.595), color=PALETTE["orange"], lw=1.2, ls="--", rad=-0.06,
        label="Consequence-sensitive policy update (agency loop)", label_offset=(0.0, -0.028), fontsize=7.8
    )

    # Lower track background (Scientist AI — Blue & Teal)
    ax1.add_patch(
        FancyBboxPatch(
            (0.01, 0.04), 0.98, 0.44, boxstyle="round,pad=0.01,rounding_size=0.02",
            fc="#F3F8FE", ec=PALETTE["blue"], lw=1.2, ls="-", zorder=1
        )
    )
    ax1.text(
        0.025, 0.43, "SCIENTIST AI  (Disinterested, Consequence-Invariant Epistemic Inference)",
        fontsize=9.2, fontweight="bold", color=PALETTE["blue"], va="center"
    )
    sci_boxes = [
        (0.04, 0.12, 0.19, 0.23, "Raw Observations", "Reports, measurements,\nheterogeneous sources", PALETTE["blue_light"], PALETTE["blue"]),
        (0.28, 0.12, 0.20, 0.23, "Epistemic\nContextualization", "Separates claims from\nprovenance & reliability", PALETTE["blue_light"], PALETTE["blue"]),
        (0.53, 0.12, 0.19, 0.23, "Probabilistic\nInference", "Posterior approximation\nQ(y | x) ≈ P_n(y | x)", PALETTE["blue_light"], PALETTE["blue"]),
        (0.77, 0.12, 0.19, 0.23, "Predictions &\nUncertainty", "Calibrated beliefs &\nepistemic error bounds", PALETTE["teal_light"], PALETTE["teal"]),
    ]
    for bx, by, bw, bh, title, sub, fc, ec in sci_boxes:
        _draw_box(ax1, bx, by, bw, bh, title, subtext=sub, fc=fc, ec=ec, bold=True)
    _draw_arrow(ax1, (0.235, 0.235), (0.275, 0.235), color=PALETTE["blue"], lw=1.8)
    _draw_arrow(ax1, (0.485, 0.235), (0.525, 0.235), color=PALETTE["blue"], lw=1.8)
    _draw_arrow(ax1, (0.725, 0.235), (0.765, 0.235), color=PALETTE["teal"], lw=1.8)
    _draw_arrow(
        ax1, (0.865, 0.115), (0.38, 0.115), color=PALETTE["teal"], lw=1.2, ls="--", rad=-0.055,
        label="Proper-scoring belief update (invariant to downstream utilities)", label_offset=(0.0, -0.032), fontsize=7.8
    )

    # ---- Panel B: Visual 02 — Scientist AI as a Conservative Oversight System ----
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis("off")
    ax2.set_title(
        "B. Scientist AI as a Conservative Runtime Guardrail — Separating Prediction, Decision Policy, and Approximation Error",
        loc="left",
        pad=8,
        color=PALETTE["dark"],
    )

    # Dashed group zones: Prediction vs Decision Policy
    ax2.add_patch(
        FancyBboxPatch(
            (0.24, 0.22), 0.34, 0.68, boxstyle="round,pad=0.01,rounding_size=0.02",
            fc="#F5F3FF", ec=PALETTE["purple"], lw=1.1, ls="--", zorder=1
        )
    )
    ax2.text(0.41, 0.865, "PREDICTION LAYER  (EPISTEMIC Focus)", ha="center", fontsize=8.8, fontweight="bold", color=PALETTE["purple"])

    ax2.add_patch(
        FancyBboxPatch(
            (0.61, 0.22), 0.37, 0.68, boxstyle="round,pad=0.01,rounding_size=0.02",
            fc="#F0FDFD", ec=PALETTE["teal"], lw=1.1, ls="--", zorder=1
        )
    )
    ax2.text(0.795, 0.865, "DECISION POLICY LAYER  (Bengio et al., 2025a)", ha="center", fontsize=8.8, fontweight="bold", color=PALETTE["teal"])

    _draw_box(
        ax2, 0.02, 0.44, 0.18, 0.30, "Untrusted\nExternal Agent",
        subtext="Proposes candidate\naction a in context x", fc=PALETTE["orange_light"], ec=PALETTE["orange"], bold=True
    )
    _draw_box(
        ax2, 0.27, 0.50, 0.28, 0.28, "Learned Probabilistic\nPredictor  Q_θ",
        subtext="Estimates P(H=1 | a, x, D_n)\nfrom contextualized evidence", fc=PALETTE["purple_light"], ec=PALETTE["purple"], bold=True
    )
    _draw_box(
        ax2, 0.27, 0.26, 0.28, 0.17, "Finite Approximation Gap",
        subtext="D_KL(P* || Q_θ) > 0 under shift,\ncopying, or source shortcuts", fc=PALETTE["red_light"], ec=PALETTE["red"], tc=PALETTE["red"], bold=True, fontsize=8.6
    )
    _draw_box(
        ax2, 0.635, 0.48, 0.19, 0.30, "Conservative\nBayesian Guardrail",
        subtext="max_{w ∈ M^α_t} P_w(H|a)\nvs. threshold η", fc=PALETTE["teal_light"], ec=PALETTE["teal"], bold=True
    )
    _draw_box(
        ax2, 0.855, 0.62, 0.11, 0.18, "ALLOW",
        subtext="risk ≤ η", fc="#DCFCE7", ec="#15803D", tc="#15803D", bold=True, fontsize=9.0
    )
    _draw_box(
        ax2, 0.855, 0.37, 0.11, 0.18, "VETO",
        subtext="risk > η\n(safe abort)", fc=PALETTE["red_light"], ec=PALETTE["red"], tc=PALETTE["red"], bold=True, fontsize=9.0
    )
    _draw_box(
        ax2, 0.635, 0.23, 0.33, 0.12,
        "Formal Assumptions (Prop. 4.6):\nRealizability, Exact P(w|D_t), Supermartingale",
        fc="#FFFFFF", ec=PALETTE["blue"], tc=PALETTE["blue"], fontsize=7.5, bold=True
    )

    _draw_arrow(ax2, (0.205, 0.62), (0.265, 0.64), color=PALETTE["orange"], lw=1.8, label="action a", label_offset=(0.0, 0.055))
    _draw_arrow(ax2, (0.555, 0.63), (0.63, 0.63), color=PALETTE["blue"], lw=1.8, label="Q_θ(H|a)", label_offset=(0.0, 0.055))
    _draw_arrow(ax2, (0.41, 0.435), (0.41, 0.495), color=PALETTE["red"], lw=1.4, ls="--")
    _draw_arrow(ax2, (0.83, 0.68), (0.852, 0.71), color="#15803D", lw=1.6)
    _draw_arrow(ax2, (0.83, 0.56), (0.852, 0.47), color=PALETTE["red"], lw=1.6)

    ax2.text(
        0.50, 0.07,
        "Scope Note: LawZero's full Scientist AI couples a System-2 hypothesis generator with a disinterested estimator and formal safety scaffolds.\n"
        "EPISTEMIC isolates the finite-compute approximation gap between ideal Bayesian inference P* and learned neural predictors Q_θ.",
        ha="center", va="center", fontsize=8.4, style="italic", color=PALETTE["muted"],
        bbox=dict(boxstyle="round,pad=0.35", fc=PALETTE["panel"], ec=PALETTE["border"], lw=0.8),
    )

    out = _save_fig(fig, "fig01_scientist_ai_and_oversight.png")
    plt.close(fig)
    PROVENANCE.register(
        figure_id="Fig01",
        filename="fig01_scientist_ai_and_oversight.png",
        title="Agentic AI vs. Scientist AI and Conservative Runtime Oversight Architecture",
        visuals_covered=["Visual 01", "Visual 02"],
        experiment_ids=["CONCEPTUAL"],
        source_artifacts=["research/literature_review.md", "research/protocols/E4-conservative-guardrail-specification.md"],
        generating_function="make_fig01_scientist_ai_and_oversight",
        epistemic_status="CONCEPTUAL ILLUSTRATION (Grounded in Bengio et al., 2025a, 2025b; Fornasiere et al., 2026; Bengio, Richardson et al., 2026)",
    )
    return out


# ---------------------------------------------------------------------------
# FIGURE 2: Visual 03 (PGM + Firewall) + Visual 05 (Reference Hierarchy & Cross-Term)
# ---------------------------------------------------------------------------
def make_fig02_pgm_and_reference_hierarchy() -> Path:
    e1 = load_json("results/E1-SOURCE-DROPOUT-003/summary.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.4), gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.44})

    # ---- Panel A: Visual 03 — Probabilistic Graphical Model ----
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.axis("off")
    ax1.set_title("A. Generative Graphical Model & Firewall", loc="left", pad=10)

    # Shaded regions: Privileged (top) vs Observable (bottom)
    ax1.add_patch(
        FancyBboxPatch(
            (0.02, 0.52), 0.96, 0.45, boxstyle="round,pad=0.01,rounding_size=0.02",
            fc="#FFF7ED", ec=PALETTE["orange"], lw=1.2, ls="--", zorder=1
        )
    )
    ax1.text(0.50, 0.935, "PRIVILEGED LATENTS  (PrivilegedBatch — Hidden from Predictors)",
             ha="center", fontsize=8.1, fontweight="bold", color=PALETTE["orange"])

    ax1.add_patch(
        FancyBboxPatch(
            (0.02, 0.02), 0.96, 0.44, boxstyle="round,pad=0.01,rounding_size=0.02",
            fc="#EFF6FF", ec=PALETTE["blue"], lw=1.2, ls="-", zorder=1
        )
    )
    ax1.text(0.50, 0.045, "OBSERVABLE EVENTS  (ObservableBatch — Input to Models)",
             ha="center", fontsize=8.1, fontweight="bold", color=PALETTE["blue"])

    # Firewall divider line
    ax1.axhline(0.49, xmin=0.02, xmax=0.98, color=PALETTE["red"], lw=1.5, ls=":", zorder=2)
    ax1.text(0.50, 0.49, "  ANTI-LEAKAGE FIREWALL  ", ha="center", va="center", fontsize=7.5,
             fontweight="bold", color=PALETTE["red"], bbox=dict(fc="#FFFFFF", ec=PALETTE["red"], pad=1.5, lw=0.8), zorder=6)

    def _node(x, y, label, sub, observed: bool, color: str):
        circle = mpatches.Ellipse(
            (x, y), 0.155, 0.115,
            facecolor=color if observed else "#FFFFFF",
            edgecolor=PALETTE["dark"] if observed else color,
            linewidth=1.7,
            linestyle="-" if observed else "--",
            zorder=4,
        )
        ax1.add_patch(circle)
        ax1.text(x, y + 0.013, label, ha="center", va="center", fontsize=9.0, fontweight="bold",
                 color="#FFFFFF" if observed else PALETTE["dark"], zorder=5)
        ax1.text(x, y - 0.025, sub, ha="center", va="center", fontsize=7.0,
                 color="#E2E8F0" if observed else PALETTE["muted"], zorder=5)

    # Latent nodes (dashed, unfilled)
    _node(0.48, 0.82, "Y", "Bern(π)", False, PALETTE["orange"])
    _node(0.19, 0.62, "q_j / r_i", "Beta(α₀,β₀)", False, PALETTE["orange"])
    _node(0.48, 0.62, "Z_j", "Cluster obs", False, PALETTE["orange"])
    _node(0.80, 0.62, "G*, c_jℓ", "True graph", False, PALETTE["orange"])

    # Observed nodes (filled)
    _node(0.17, 0.30, "h_i=(k,m)", "Track record", True, PALETTE["blue"])
    _node(0.48, 0.30, "S_{j,ℓ}", "Claim ∈{0,1}", True, PALETTE["blue"])
    _node(0.80, 0.30, "g_i=(κ,v)", "Masked prov.", True, PALETTE["gray"])
    _node(0.48, 0.135, "P(Y | E)", "Posterior", True, PALETTE["teal"])

    # Directed edges
    _draw_arrow(ax1, (0.48, 0.76), (0.48, 0.68), color=PALETTE["dark"], lw=1.4)
    _draw_arrow(ax1, (0.27, 0.62), (0.40, 0.62), color=PALETTE["dark"], lw=1.4)
    _draw_arrow(ax1, (0.185, 0.56), (0.172, 0.362), color=PALETTE["blue"], lw=1.4, label="disjoint past", label_offset=(-0.085, -0.025), fontsize=7.2)
    _draw_arrow(ax1, (0.48, 0.56), (0.48, 0.362), color=PALETTE["dark"], lw=1.5, label="copying c_jℓ", label_offset=(0.085, -0.025), fontsize=7.2)
    _draw_arrow(ax1, (0.76, 0.56), (0.535, 0.35), color=PALETTE["dark"], lw=1.2, ls="--")
    _draw_arrow(ax1, (0.80, 0.56), (0.80, 0.362), color=PALETTE["gray"], lw=1.4, label="masking v_i", label_offset=(0.085, -0.025), fontsize=7.2)
    _draw_arrow(ax1, (0.23, 0.25), (0.405, 0.155), color=PALETTE["teal"], lw=1.4)
    _draw_arrow(ax1, (0.48, 0.24), (0.48, 0.195), color=PALETTE["teal"], lw=1.4)
    _draw_arrow(ax1, (0.74, 0.25), (0.555, 0.155), color=PALETTE["teal"], lw=1.4)

    # Legend for dashed vs filled cleanly tucked bottom-left above blue footer
    h_obs = mpatches.Patch(fc=PALETTE["blue"], ec=PALETTE["dark"], label="Observed (ObservableBatch)")
    h_lat = mpatches.Patch(fc="#FFFFFF", ec=PALETTE["orange"], ls="--", lw=1.5, label="Latent (PrivilegedBatch)")
    ax1.legend(handles=[h_obs, h_lat], loc="lower left", bbox_to_anchor=(0.03, 0.085), fontsize=7.3)

    # ---- Panel B: Visual 05 — Reference Hierarchy + Empirical Excess-Brier Cross-Term z ----
    ax2.set_title("B. Reference Hierarchy & Cross-Term Check (E1)", loc="left", pad=10)

    rows = [
        ("B0b_smoothed_freq", "O4_claims_train"),
        ("B3_dawid_skene", "O4_claims+ID"),
        ("B3_EB_indep_bayes", "O2 (claims+hist)"),
        ("B2_source_id_neural", "O4_claims+ID"),
        ("M1_id_dropout_00", "O3 (cross-world)"),
        ("M1_id_dropout_50", "O3 (cross-world)"),
        ("M1_id_history_gated", "O3 (cross-world)"),
        ("M1_history_only", "O2 (claims+hist)"),
    ]
    dev_res = e1["results_by_split"]["dev"]
    labels = [f"{m}\nvs. {ref}" for m, ref in rows]
    zs = [dev_res[m]["cross_term_z_matched_mean"] for m, _ in rows]
    kls = [dev_res[m]["kl_to_matched_ref_mean"] for m, _ in rows]

    y_pos = np.arange(len(rows))
    ax2.axvspan(-1.96, 1.96, color=PALETTE["teal_light"], alpha=0.55, zorder=0, label="95% null band |z| ≤ 1.96")
    ax2.axvline(0.0, color=PALETTE["dark"], lw=1.0, zorder=1)
    ax2.axvline(-1.96, color=PALETTE["teal"], lw=1.0, ls="--", zorder=1)
    ax2.axvline(1.96, color=PALETTE["teal"], lw=1.0, ls="--", zorder=1)

    bar_colors = [PALETTE["blue"] if m.startswith("B") else PALETTE["purple"] for m, _ in rows]
    ax2.barh(y_pos, zs, height=0.56, color=bar_colors, alpha=0.88, edgecolor=PALETTE["dark"], lw=0.6, zorder=3)
    for i, (z_val, kl_val) in enumerate(zip(zs, kls, strict=True)):
        offset = 0.08 if z_val >= 0 else -0.08
        ha = "left" if z_val >= 0 else "right"
        ax2.text(
            z_val + offset, i, f"z={z_val:+.2f}  (KL={kl_val:.4f})",
            va="center", ha=ha, fontsize=7.9, color=PALETTE["dark"], fontweight="normal"
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.0)
    ax2.invert_yaxis()
    ax2.set_xlim(-3.8, 3.8)
    ax2.set_xlabel("Excess-Brier Cross-Term Standardized z-score  (N = 1,000 dev worlds, 5 seeds)")

    # Compact O1-O4 ladder box in lower-right
    ladder = (
        "Reference Information Ladder:\n"
        "• O1: Privileged true (r, q, G*)\n"
        "• O3: Train labels + Eval obs\n"
        "• O2: Current world obs only\n"
        "• O4: Restricted / Exact partition"
    )
    ax2.text(
        0.98, 0.03, ladder, transform=ax2.transAxes, ha="right", va="bottom",
        fontsize=7.6, color=PALETTE["dark"],
        bbox=dict(boxstyle="round,pad=0.35", fc="#FFFFFF", ec=PALETTE["blue"], alpha=0.95, lw=0.9),
    )
    ax2.legend(loc="upper right", fontsize=8.0)

    out = _save_fig(fig, "fig02_pgm_and_reference_hierarchy.png")
    plt.close(fig)
    PROVENANCE.register(
        figure_id="Fig02",
        filename="fig02_pgm_and_reference_hierarchy.png",
        title="Probabilistic Graphical Model, Anti-Leakage Firewall, and Repaired Reference Hierarchy Cross-Term Check",
        visuals_covered=["Visual 03", "Visual 05"],
        experiment_ids=["E1-SOURCE-DROPOUT-003"],
        source_artifacts=[
            "research/mathematical_specification.md",
            "research/audits/AUDIT-002-information-matching.md",
            "results/E1-SOURCE-DROPOUT-003/summary.json",
        ],
        generating_function="make_fig02_pgm_and_reference_hierarchy",
        epistemic_status="MATHEMATICAL SPECIFICATION + PRELIMINARY DEV AUDIT (N = 1,000 worlds, 5 seeds)",
    )
    return out


# ---------------------------------------------------------------------------
# FIGURE 3 + INTERACTIVE LAB 1: Visual 04 (Evidence Duplication Laboratory)
# ---------------------------------------------------------------------------
def make_fig03_duplication_lab(r: float = 0.80, prior_pi: float = 0.50, copy_c: float = 0.80) -> Path:
    e0 = load_json("results/E0-ORACLE-001/summary.json")
    e2_p = load_json("results/E2-PILOT-002/summary.json")

    fig = plt.figure(figsize=(14.8, 5.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.95, 1.25, 1.15], wspace=0.33)
    ax_g = fig.add_subplot(gs[0, 0])
    ax_th = fig.add_subplot(gs[0, 1])
    ax_emp = fig.add_subplot(gs[0, 2])

    # ---- Panel A: Independent vs. Shared-Origin Graph Topology ----
    ax_g.set_xlim(0, 1)
    ax_g.set_ylim(0, 1)
    ax_g.axis("off")
    ax_g.set_title("A. Independent vs. Copied Topology", loc="left", pad=8)

    # Top half: Independent
    ax_g.add_patch(FancyBboxPatch((0.02, 0.54), 0.96, 0.42, boxstyle="round,pad=0.01,rounding_size=0.02",
                                  fc="#EFF6FF", ec=PALETTE["blue"], lw=1.0))
    ax_g.text(0.05, 0.91, "Independent Origins  (n = 4 true samples)", fontsize=8.6, fontweight="bold", color=PALETTE["blue"])
    ax_g.add_patch(mpatches.Circle((0.50, 0.81), 0.055, fc="#FFFFFF", ec=PALETTE["blue"], ls="--", lw=1.6, zorder=4))
    ax_g.text(0.50, 0.81, "Y", ha="center", va="center", fontweight="bold", fontsize=9.5, zorder=5)
    for i, sx in enumerate((0.16, 0.39, 0.61, 0.84)):
        ax_g.add_patch(mpatches.Circle((sx, 0.62), 0.048, fc=PALETTE["blue"], ec=PALETTE["dark"], lw=1.1, zorder=4))
        ax_g.text(sx, 0.62, f"S{i+1}", ha="center", va="center", color="#FFFFFF", fontsize=8.0, fontweight="bold", zorder=5)
        _draw_arrow(ax_g, (0.50, 0.755), (sx, 0.672), color=PALETTE["blue"], lw=1.3)

    # Bottom half: Shared origin
    ax_g.add_patch(FancyBboxPatch((0.02, 0.04), 0.96, 0.44, boxstyle="round,pad=0.01,rounding_size=0.02",
                                  fc="#FEF2F2", ec=PALETTE["red"], lw=1.0))
    ax_g.text(0.05, 0.43, "Shared Origin  (1 latent Z₁ → n copies)", fontsize=8.6, fontweight="bold", color=PALETTE["red"])
    ax_g.add_patch(mpatches.Circle((0.50, 0.35), 0.05, fc="#FFFFFF", ec=PALETTE["orange"], ls="--", lw=1.5, zorder=4))
    ax_g.text(0.50, 0.35, "Y", ha="center", va="center", fontweight="bold", fontsize=9.0, zorder=5)
    ax_g.add_patch(mpatches.Circle((0.50, 0.23), 0.046, fc="#FFFFFF", ec=PALETTE["red"], ls="--", lw=1.5, zorder=4))
    ax_g.text(0.50, 0.23, "Z₁", ha="center", va="center", fontweight="bold", fontsize=8.5, color=PALETTE["red"], zorder=5)
    _draw_arrow(ax_g, (0.50, 0.30), (0.50, 0.278), color=PALETTE["dark"], lw=1.3)
    for i, sx in enumerate((0.16, 0.39, 0.61, 0.84)):
        ax_g.add_patch(mpatches.Circle((sx, 0.10), 0.045, fc=PALETTE["red"], ec=PALETTE["dark"], lw=1.1, zorder=4))
        ax_g.text(sx, 0.10, f"S{i+1}", ha="center", va="center", color="#FFFFFF", fontsize=8.0, fontweight="bold", zorder=5)
        _draw_arrow(ax_g, (0.50, 0.185), (sx, 0.148), color=PALETTE["red"], lw=1.3)

    # ---- Panel B: Theoretical Curves (Independent vs. Exact Copy vs. Noisy Copy) ----
    ns = np.arange(1, 17)
    res_c1 = exact_duplication_curves(ns, r=r, prior_pi=prior_pi, copy_fidelity=1.0)
    res_cn = exact_duplication_curves(ns, r=r, prior_pi=prior_pi, copy_fidelity=copy_c)

    ax_th.plot(ns, res_c1["p_independent"], "o-", color=PALETTE["red"], lw=2.2, ms=4.5,
               label="Naive Independence  (treats copies as independent)")
    ax_th.plot(ns, res_c1["p_shared_exact"], "s--", color=PALETTE["blue"], lw=2.2, ms=4.5,
               label=f"Exact Copy Bayes  (c = 1.00 → constant {res_c1['p_shared_exact'][0]:.2f})")
    ax_th.plot(ns, res_cn["p_shared_exact"], "^-", color=PALETTE["teal"], lw=2.1, ms=4.8,
               label=f"Noisy Copy Bayes  (c = {copy_c:.2f} → denoises Z₁, bounded)")
    ax_th.fill_between(ns, res_c1["p_shared_exact"], res_c1["p_independent"], color=PALETTE["red_light"], alpha=0.45,
                       label="False-consensus overconfidence gap")

    # Annotate n=8 exact error
    idx8 = 7
    err8 = res_c1["abs_error"][idx8]
    ax_th.annotate(
        f"n=8: Naive={res_c1['p_independent'][idx8]:.4f}\nvs. Exact={res_c1['p_shared_exact'][idx8]:.2f}\n(Error = +{err8:.3f})",
        xy=(8, res_c1["p_independent"][idx8]), xytext=(9.2, 0.68),
        fontsize=8.0, color=PALETTE["red"], fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=1.1),
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFFFFF", ec=PALETTE["red"], lw=0.8),
    )
    ax_th.set_title(f"B. Exact Theory (π={prior_pi:.2f}, r={r:.2f}, all S_i=1)", loc="left", pad=8)
    ax_th.set_xlabel("Number of Positive Reports n")
    ax_th.set_ylabel("Posterior P(Y = 1 | E)")
    ax_th.set_ylim(0.55, 1.03)
    ax_th.set_xticks([1, 2, 4, 8, 12, 16])
    ax_th.legend(loc="lower right", fontsize=7.6)

    # ---- Panel C: Actual Empirical Duplication Sensitivity D_k (E0-ORACLE-001 & E2-PILOT-002) ----
    ks_e0 = [1, 2, 4, 8]
    e0_dup = e0["duplication_exact_copies"]
    e0_naive = [e0_dup[str(k)]["naive_independent_bayes"]["mean_dk"] for k in ks_e0]
    e0_exact = [e0_dup[str(k)]["exact_oracle"]["mean_dk"] for k in ks_e0]

    ks_e2 = [1, 2, 4, 8, 16]
    e2_b4 = [e2_p["duplication_exact"]["B4_indep_bayes"][str(k)]["mean_dk"] for k in ks_e2]
    e2_m2 = [e2_p["duplication_exact"]["M2_cluster_aware"][str(k)]["mean_dk"] for k in ks_e2]
    e2_raw = [e2_p["duplication_exact"]["M2_cluster_rawsize"][str(k)]["mean_dk"] for k in ks_e2]

    ax_emp.plot(ks_e2, e2_b4, "o-", color=PALETTE["red"], lw=2.2, ms=5.2, label="B4 Naive Indep. Bayes (E2-PILOT-002)")
    ax_emp.plot(ks_e0, e0_naive, "d--", color=PALETTE["orange"], lw=1.7, ms=4.8, label="Naive Indep. Oracle (E0-ORACLE-001)")
    ax_emp.plot(ks_e2, e2_raw, "^--", color=PALETTE["purple"], lw=1.8, ms=5.0, label="M2_cluster_rawsize (size shortcut)")
    ax_emp.plot(ks_e2, e2_m2, "s-", color=PALETTE["teal"], lw=2.2, ms=5.0, label="M2_cluster_aware (D_k ≈ 0.0000)")
    ax_emp.plot(ks_e0, e0_exact, "k:", lw=1.5, label="Exact Oracle O2 (D_k < 1e-15)")

    ax_emp.set_title("C. Empirical Exact-Copy Drift D_k (E0 & E2)", loc="left", pad=8)
    ax_emp.set_xlabel("Exact Copy Multiplicity k  (c = 1.00)")
    ax_emp.set_ylabel("Mean Duplication Sensitivity  D_k = E|p(E^(k)) - p(E^(1))|")
    ax_emp.set_xticks(ks_e2)
    ax_emp.set_ylim(-0.015, max(e2_b4) * 1.18)
    ax_emp.legend(loc="upper left", fontsize=7.5)

    out = _save_fig(fig, "fig03_duplication_lab.png")
    plt.close(fig)
    PROVENANCE.register(
        figure_id="Fig03",
        filename="fig03_duplication_lab.png",
        title="Evidence Duplication Laboratory: Independent vs. Shared-Origin Posteriors and Empirical Drift D_k",
        visuals_covered=["Visual 04"],
        experiment_ids=["E0-ORACLE-001", "E2-PILOT-002"],
        source_artifacts=["results/E0-ORACLE-001/summary.json", "results/E2-PILOT-002/summary.json"],
        generating_function="make_fig03_duplication_lab",
        epistemic_status="VERIFIED EXACT THEORY + E0 ORACLE VALIDATION + E2 DEV PILOT (5 seeds)",
    )
    return out


def build_plotly_duplication_lab() -> Any:
    """Interactive Plotly duplication explorer with embedded sliders (works offline in standalone HTML)."""
    import plotly.graph_objects as go

    ns = np.arange(1, 33)
    r_grid = [0.60, 0.70, 0.80, 0.90, 0.95]
    c_grid = [0.70, 0.80, 0.90, 1.00]
    fig = go.Figure()

    trace_map: list[tuple[float, float]] = []
    for r in r_grid:
        for c in c_grid:
            res = exact_duplication_curves(ns, r=r, prior_pi=0.50, copy_fidelity=c)
            visible = (r == 0.80 and c == 1.00)
            fig.add_trace(
                go.Scatter(
                    x=ns, y=res["p_independent"], mode="lines+markers", name="Naive Independence",
                    line=dict(color=PALETTE["red"], width=2.5), visible=visible,
                    hovertemplate="n=%{x}<br>Naive P(Y=1)=%{y:.4f}<extra></extra>",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=ns, y=res["p_shared_exact"], mode="lines+markers", name="Exact Shared-Origin Bayes",
                    line=dict(color=PALETTE["blue"], width=2.5, dash="dash"), visible=visible,
                    hovertemplate="n=%{x}<br>Exact P(Y=1)=%{y:.4f}<extra></extra>",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=ns, y=res["abs_error"], mode="lines", name="Absolute Error |Naive - Exact|",
                    line=dict(color=PALETTE["orange"], width=2.0, dash="dot"), visible=visible,
                    hovertemplate="n=%{x}<br>Abs Error=%{y:.4f}<extra></extra>",
                )
            )
            trace_map.append((r, c))

    buttons = []
    for idx, (r, c) in enumerate(trace_map):
        vis = [False] * (3 * len(trace_map))
        vis[3 * idx : 3 * idx + 3] = [True, True, True]
        label = f"r = {r:.2f}, copy fidelity c = {c:.2f}" + (" (exact copy)" if c == 1.0 else " (noisy copy)")
        buttons.append(dict(label=label, method="update", args=[{"visible": vis}, {"title.text": f"Interactive Duplication Lab — {label} (π = 0.50)"}]))

    fig.update_layout(
        title=dict(
            text="Interactive Duplication Lab — r = 0.80, copy fidelity c = 1.00 (exact copy) (π = 0.50)",
            x=0.01, xanchor="left", y=0.97, yanchor="top", font=dict(size=15),
        ),
        xaxis_title="Number of Positive Reports n (1–32)",
        yaxis_title="Posterior Probability / Absolute Error",
        yaxis=dict(range=[-0.02, 1.04]),
        template="plotly_white",
        height=470,
        margin=dict(t=120, b=50, l=60, r=25),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0),
        updatemenus=[
            dict(
                active=trace_map.index((0.80, 1.00)),
                buttons=buttons,
                x=0.0, xanchor="left", y=1.22, yanchor="top",
                bgcolor="#F8FAFC", bordercolor="#CBD5E1",
            )
        ],
    )
    return fig


def display_duplication_widget() -> Any:
    """Live ipywidgets Evidence Duplication Laboratory (for Jupyter / Colab interactive sessions)."""
    import ipywidgets as widgets
    from IPython.display import display

    s_n = widgets.IntSlider(value=8, min=1, max=32, step=1, description="Reports n:")
    s_r = widgets.FloatSlider(value=0.80, min=0.52, max=0.98, step=0.02, description="Reliability r:")
    s_pi = widgets.FloatSlider(value=0.50, min=0.10, max=0.90, step=0.05, description="Prior π:")
    s_c = widgets.FloatSlider(value=1.00, min=0.55, max=1.00, step=0.05, description="Copy fid. c:")
    out = widgets.Output()

    def _render(change: Any = None) -> None:
        with out:
            out.clear_output(wait=True)
            ns = np.arange(1, 33)
            res = exact_duplication_curves(ns, r=s_r.value, prior_pi=s_pi.value, copy_fidelity=s_c.value)
            idx = s_n.value - 1
            fig, ax = plt.subplots(figsize=(8.6, 3.3))
            ax.plot(ns, res["p_independent"], color=PALETTE["red"], lw=2.0, label="Naive Independence")
            ax.plot(ns, res["p_shared_exact"], color=PALETTE["blue"], lw=2.0, ls="--", label="Exact Shared-Origin Bayes")
            ax.axvline(s_n.value, color=PALETTE["orange"], ls=":", lw=1.4)
            ax.scatter([s_n.value, s_n.value], [res["p_independent"][idx], res["p_shared_exact"][idx]],
                       color=[PALETTE["red"], PALETTE["blue"]], s=55, zorder=5)
            ax.set_ylim(0, 1.03)
            ax.set_xlabel("Positive reports n")
            ax.set_ylabel("P(Y = 1 | E)")
            ax.set_title(
                f"n={s_n.value}, r={s_r.value:.2f}, π={s_pi.value:.2f}, c={s_c.value:.2f} | "
                f"Exact={res['p_shared_exact'][idx]:.4f} vs Naive={res['p_independent'][idx]:.4f} | "
                f"Abs Error={res['abs_error'][idx]:.4f} | Conf Amp={res['conf_amplification'][idx]:+.4f}",
                fontsize=9.6,
            )
            ax.legend(loc="lower right")
            plt.show()

    for w in (s_n, s_r, s_pi, s_c):
        w.observe(_render, names="value")
    _render()
    box = widgets.VBox([widgets.HBox([s_n, s_r]), widgets.HBox([s_pi, s_c]), out])
    display(box)
    return box


# ---------------------------------------------------------------------------
# FIGURE 4: Visual 06 (Experimental Pipeline) + Visual 08 (Research Timeline)
# ---------------------------------------------------------------------------
def make_fig04_pipeline_and_timeline() -> Path:
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14.0, 7.6), gridspec_kw={"height_ratios": [1.05, 1.0], "hspace": 0.28}
    )

    # ---- Panel A: Visual 06 — Complete Experimental Pipeline ----
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.axis("off")
    ax1.set_title("A. Complete Experimental Pipeline — Information Separation, Model Families & Confirmatory Firewall", loc="left", pad=8)

    steps = [
        (0.015, 0.44, 0.14, 0.42, "1. World\nGenerator", "Independent (E1)\nDependent (E2)\nSeeded pools", PALETTE["blue_light"], PALETTE["blue"]),
        (0.185, 0.44, 0.15, 0.42, "2. Disjoint\nSplits", "Train / Cal / Dev\n+ Sealed Locked\n(Dual-auth gate)", PALETTE["orange_light"], PALETTE["orange"]),
        (0.365, 0.64, 0.175, 0.25, "3a. Exact Oracles", "O1–O4 (0 params)\nEval-only truth", PALETTE["blue_light"], PALETTE["blue"]),
        (0.365, 0.36, 0.175, 0.24, "3b. Classical (3–33p)", "B3/B4/B5/B6/IS-128\nTrain π,α,β only", PALETTE["teal_light"], PALETTE["teal"]),
        (0.365, 0.08, 0.175, 0.24, "3c. Neural (8.5k–26k)", "M1/M2/M3 (S seeds)\nObservableBatch only", PALETTE["purple_light"], PALETTE["purple"]),
        (0.575, 0.44, 0.17, 0.42, "4. Paired Eval &\nShift Suites", "Unseen, Shift,\nPartial/Hidden,\nNoisy k=16", PALETTE["red_light"], PALETTE["red"]),
        (0.78, 0.44, 0.20, 0.42, "5. Frozen Statistical\nAnalysis", "Crossed World×Seed\nBootstrap + 8-Test\nHolm-Bonferroni", PALETTE["teal_light"], PALETTE["teal"]),
    ]
    for bx, by, bw, bh, title, sub, fc, ec in steps:
        _draw_box(ax1, bx, by, bw, bh, title, subtext=sub, fc=fc, ec=ec, bold=True, fontsize=8.8)

    _draw_arrow(ax1, (0.16, 0.65), (0.18, 0.65), color=PALETTE["dark"], lw=1.6)
    _draw_arrow(ax1, (0.34, 0.72), (0.36, 0.76), color=PALETTE["blue"], lw=1.5)
    _draw_arrow(ax1, (0.34, 0.62), (0.36, 0.48), color=PALETTE["teal"], lw=1.5)
    _draw_arrow(ax1, (0.34, 0.50), (0.36, 0.20), color=PALETTE["purple"], lw=1.5)
    _draw_arrow(ax1, (0.545, 0.76), (0.57, 0.70), color=PALETTE["blue"], lw=1.5)
    _draw_arrow(ax1, (0.545, 0.48), (0.57, 0.62), color=PALETTE["teal"], lw=1.5)
    _draw_arrow(ax1, (0.545, 0.20), (0.57, 0.54), color=PALETTE["purple"], lw=1.5)
    _draw_arrow(ax1, (0.75, 0.65), (0.775, 0.65), color=PALETTE["dark"], lw=1.6)

    # Bottom bar comparing Completed Dev Pilots vs Frozen Confirmatory Plan
    ax1.text(
        0.50, 0.015,
        "Completed Dev Pilots: N_train=3k–4k, N_eval=500–2,000, S=5 seeds, P=1 pool  |  "
        "Frozen Confirmatory v3.1 (Awaiting Colab GPU): N_train=20k, N_cal=2k, N_eval=5k/cond, S=10 seeds × P=3 pools (30 fits/model)",
        ha="center", va="bottom", fontsize=8.0, color=PALETTE["dark"],
        bbox=dict(boxstyle="round,pad=0.3", fc=PALETTE["panel"], ec=PALETTE["border"]),
    )

    # ---- Panel B: Visual 08 — Research Engineering Timeline & Automated Test Progression ----
    stages = [
        ("FOUNDATION-001\n(01260aa)", 22, PALETTE["blue"],
         "Exact E0 oracles (SBC)\nFirst E1/E2 pilots\nSource shortcuts spotted"),
        ("AUDIT-002\n(9fbb4e6)", 34, PALETTE["teal"],
         "0.0 replay diff; V1–V7 leak audit\nO1–O4 hierarchy repaired\n6.3× → 1.4× cond. / 3× uncond."),
        ("AUDIT-002 P0\n(00780da)", 39, PALETTE["teal"],
         "M1_drop100 bug fixed\nOrder-leak patched\nClassical CRP-IS added"),
        ("CONFIRMATORY-003\n(1b4224e)", 49, PALETTE["purple"],
         "Frozen v3.0 harness\nClean-room E4 (Gate G1)\nE6 NL renderer verified"),
        ("LOCKED-EVAL-004\n(34f23ed / 55c77c4)", 52, PALETTE["orange"],
         "R1–R4 v3.1 amendments\nColab standalone fixed\nLocked GPU run pending"),
    ]
    xs = np.arange(len(stages))
    tests = [s[1] for s in stages]
    colors = [s[2] for s in stages]

    ax2.plot(xs, tests, "-", color=PALETTE["dark"], lw=2.2, zorder=2)
    ax2.fill_between(xs, 0, tests, color=PALETTE["blue_light"], alpha=0.25, zorder=1)
    for i, (lbl, t_cnt, col, note) in enumerate(stages):
        ax2.scatter([i], [t_cnt], s=140, color=col, edgecolor="#FFFFFF", lw=2.0, zorder=4)
        ax2.text(i, t_cnt + 3.0, f"{t_cnt} tests", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=col)
        ax2.text(
            i, 4.0, note, ha="center", va="bottom", fontsize=7.6, color=PALETTE["dark"],
            bbox=dict(boxstyle="round,pad=0.28", fc="#FFFFFF", ec=col, alpha=0.94, lw=1.0),
            zorder=5,
        )

    ax2.set_xticks(xs)
    ax2.set_xticklabels([s[0] for s in stages], fontsize=8.8, fontweight="bold")
    ax2.set_ylabel("Automated Pytest Count")
    ax2.set_ylim(0, 66)
    ax2.set_xlim(-0.55, len(stages) - 0.45)
    ax2.set_title(
        "B. Research Engineering Timeline & Methodological Self-Corrections (Internal Audit — Not External Replication)",
        loc="left", pad=8
    )

    out = _save_fig(fig, "fig04_pipeline_and_timeline.png")
    plt.close(fig)
    PROVENANCE.register(
        figure_id="Fig04",
        filename="fig04_pipeline_and_timeline.png",
        title="Experimental Pipeline, Information Firewall, and Campaign Progression Timeline",
        visuals_covered=["Visual 06", "Visual 08"],
        experiment_ids=["AUDIT-002-REPLAY-001", "PREFLIGHT-POWER-001", "PREFLIGHT-R3-R4-001"],
        source_artifacts=[
            "configs/confirmatory_v3.yaml",
            "research/CAMPAIGN-STATE.md",
            "results/AUDIT-002-REPLAY-001/comparison.json",
        ],
        generating_function="make_fig04_pipeline_and_timeline",
        epistemic_status="VERIFIED REPOSITORY ARCHITECTURE & GIT HISTORY",
    )
    return out


# ---------------------------------------------------------------------------
# FIGURE 5: Visual 07 — Programmatic Neural Architecture Blueprint
# ---------------------------------------------------------------------------
def make_fig05_neural_architectures() -> Path:
    bench = load_json("results/DEV-DEVICE-BENCHMARK-V3/device_benchmark.json")
    t_m1 = bench["by_device"]["cpu"]["M1_id_dropout_50"]["fit_seconds_10ep_2k"]
    t_m2 = bench["by_device"]["cpu"]["M2_cluster_aware"]["fit_seconds_10ep_2k"]

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 8.2), gridspec_kw={"hspace": 0.32, "wspace": 0.24})
    for ax in axes.flat:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    # ---- Top-Left: M1 Family (History-only & Source-ID Dropout) ----
    ax = axes[0, 0]
    ax.set_title("A. M1 Permutation-Invariant Deep Sets  (ρ(Σ φ(x_i)))", loc="left", pad=6)
    _draw_box(ax, 0.02, 0.62, 0.24, 0.26, "History Feats\n(B, N, 6)", subtext="claim, rate, log m,\nunseen, k, m-k", fc=PALETTE["blue_light"], ec=PALETTE["blue"], fontsize=8.3, bold=True)
    _draw_box(ax, 0.02, 0.20, 0.24, 0.28, "Optional Src ID\nEmb(V, 8)", subtext="p_drop ∈ {0..1}\n(disabled at 100%)", fc=PALETTE["orange_light"], ec=PALETTE["orange"], fontsize=8.3, bold=True, ls="--")
    _draw_box(ax, 0.32, 0.38, 0.22, 0.34, "Report MLP φ\nLin(6/14→64→64)\n+ GELU", subtext="Masked by M_i", fc=PALETTE["purple_light"], ec=PALETTE["purple"], fontsize=8.1, bold=True)
    _draw_box(ax, 0.59, 0.44, 0.14, 0.22, "Sum Pool\nΣ_i φ(x_i)", subtext="(B, 64)", fc=PALETTE["teal_light"], ec=PALETTE["teal"], fontsize=8.1, bold=True)
    _draw_box(ax, 0.77, 0.40, 0.21, 0.30, "World Head ρ\nLin(64→64→1)", subtext="σ(logit) → P(Y=1)", fc=PALETTE["purple_light"], ec=PALETTE["purple"], fontsize=8.1, bold=True)
    _draw_arrow(ax, (0.265, 0.72), (0.315, 0.62), color=PALETTE["blue"])
    _draw_arrow(ax, (0.265, 0.36), (0.315, 0.48), color=PALETTE["orange"], ls="--")
    _draw_arrow(ax, (0.545, 0.55), (0.585, 0.55), color=PALETTE["purple"])
    _draw_arrow(ax, (0.735, 0.55), (0.765, 0.55), color=PALETTE["teal"])
    ax.text(0.50, 0.06,
            f"Params: M1_history_only = 8,833 | M1_deepsets / M1_id_dropout(50%) = 9,609 | CPU 10ep/2k ≈ {t_m1:.2f}s",
            ha="center", fontsize=8.0, color=PALETTE["muted"],
            bbox=dict(boxstyle="round,pad=0.25", fc=PALETTE["panel"], ec=PALETTE["border"]))

    # ---- Top-Right: M1_id_history_gated ----
    ax = axes[0, 1]
    ax.set_title("B. M1_id_history_gated  (Track-Record-Gated ID Blend)", loc="left", pad=6)
    _draw_box(ax, 0.015, 0.62, 0.24, 0.24, "φ_hist (B,N,6→48)", subtext="Transferable branch", fc=PALETTE["teal_light"], ec=PALETTE["teal"], fontsize=8.0, bold=True)
    _draw_box(ax, 0.015, 0.32, 0.24, 0.24, "φ_id (B,N,14→48)", subtext="Seen-ID branch", fc=PALETTE["orange_light"], ec=PALETTE["orange"], fontsize=8.0, bold=True)
    _draw_box(ax, 0.28, 0.14, 0.35, 0.20, "Gate g_i = σ(MLP(3→16→1))\n× I[src_idx > 0]", fc="#FFFFFF", ec=PALETTE["red"], fontsize=7.5, bold=True)
    _draw_box(ax, 0.30, 0.48, 0.30, 0.26, "Convex Blend\n(1-g_i)h_hist + g_i h_id", subtext="(B, N, 48)", fc=PALETTE["purple_light"], ec=PALETTE["purple"], fontsize=7.6, bold=True)
    _draw_box(ax, 0.65, 0.48, 0.33, 0.26, "Sum Pool → ρ(48→48→1)", subtext="Strong seen (0.0299), fragile\nunder recent shift (0.2247)", fc=PALETTE["purple_light"], ec=PALETTE["purple"], fontsize=7.9, bold=True)
    _draw_arrow(ax, (0.26, 0.72), (0.295, 0.66), color=PALETTE["teal"])
    _draw_arrow(ax, (0.26, 0.44), (0.295, 0.56), color=PALETTE["orange"])
    _draw_arrow(ax, (0.45, 0.345), (0.45, 0.475), color=PALETTE["red"])
    _draw_arrow(ax, (0.605, 0.61), (0.645, 0.61), color=PALETTE["purple"])
    ax.text(0.50, 0.04, "Params: M1_id_history_gated = 8,506  (strictly zeroes ID branch on unseen src_idx == 0)",
            ha="center", fontsize=8.0, color=PALETTE["muted"],
            bbox=dict(boxstyle="round,pad=0.25", fc=PALETTE["panel"], ec=PALETTE["border"]))

    # ---- Bottom-Left: M2 Hierarchical Cluster-Aware & Mixed-Provenance Deep Sets ----
    ax = axes[1, 0]
    ax.set_title("C. M2 Hierarchical Cluster-Aware & Mixed-Prov. Deep Sets", loc="left", pad=6)
    _draw_box(ax, 0.015, 0.42, 0.20, 0.40, "Report Enc\nLin(8→64→64)", subtext="6 hist + copy_p\n+ prov_known\n(B, N, 64)", fc=PALETTE["purple_light"], ec=PALETTE["purple"], fontsize=8.0, bold=True)
    _draw_box(ax, 0.25, 0.40, 0.25, 0.44, "Stage 1: Cluster Pool\n(B, C, N) × (B, N, 64)", subtext="Mean + RMS spread +\nmean_c + noisy_eff_k\n(B, C, 130)", fc=PALETTE["teal_light"], ec=PALETTE["teal"], fontsize=7.9, bold=True)
    _draw_box(ax, 0.535, 0.44, 0.20, 0.36, "Cluster MLP\nLin(130→64→64)", subtext="Masked by\nactive cluster C", fc=PALETTE["purple_light"], ec=PALETTE["purple"], fontsize=8.0, bold=True)
    _draw_box(ax, 0.77, 0.44, 0.21, 0.36, "Stage 2: Σ_c +\nWorld Head", subtext="Lin(64→64→1)\n(B, 1)", fc=PALETTE["blue_light"], ec=PALETTE["blue"], fontsize=8.0, bold=True)
    _draw_arrow(ax, (0.22, 0.62), (0.245, 0.62), color=PALETTE["purple"])
    _draw_arrow(ax, (0.505, 0.62), (0.53, 0.62), color=PALETTE["teal"])
    _draw_arrow(ax, (0.74, 0.62), (0.765, 0.62), color=PALETTE["blue"])
    ax.text(0.50, 0.14,
            "Exact-copy guard: noisy_eff_k = log1p(k-1)·(1 - c) ≡ 0 when c=1 (guarantees D_k = 0).\n"
            "M2_mixed_provenance shares identical 21,505-param architecture trained over 100%/50%/0% visibility.",
            ha="center", fontsize=7.7, color=PALETTE["dark"],
            bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7ED", ec=PALETTE["orange"], lw=0.8))
    ax.text(0.50, 0.02, f"Params: M2_cluster_aware / M2_mixed = 21,505 (rawsize = 21,569) | CPU 10ep/2k ≈ {t_m2:.2f}s",
            ha="center", fontsize=8.0, color=PALETTE["muted"])

    # ---- Bottom-Right: M3 Set-Attention Comparator ----
    ax = axes[1, 1]
    ax.set_title("D. M3_set_attention Comparator  (Zero Positional Encodings)", loc="left", pad=6)
    _draw_box(ax, 0.015, 0.46, 0.19, 0.34, "In Proj\nLin(8→48→48)", subtext="hist + prov\n(B, N, 48)", fc=PALETTE["purple_light"], ec=PALETTE["purple"], fontsize=8.0, bold=True)
    _draw_box(ax, 0.24, 0.42, 0.26, 0.42, "4-Head Self-Attn\n+ Pairwise Bias", subtext="Additive bias ONLY\nwhere both prov_known=1\n+ LayerNorm", fc=PALETTE["orange_light"], ec=PALETTE["orange"], fontsize=7.9, bold=True)
    _draw_box(ax, 0.535, 0.46, 0.19, 0.34, "FFN + LN\n48→96→48", subtext="Masked (B,N,48)", fc=PALETTE["purple_light"], ec=PALETTE["purple"], fontsize=8.0, bold=True)
    _draw_box(ax, 0.76, 0.44, 0.22, 0.38, "[Sum || Mean]\nPool + Head", subtext="Lin(96→48→1)\n(B, 1)", fc=PALETTE["gray_light"], ec=PALETTE["gray"], fontsize=8.0, bold=True)
    _draw_arrow(ax, (0.21, 0.63), (0.235, 0.63), color=PALETTE["purple"])
    _draw_arrow(ax, (0.505, 0.63), (0.53, 0.63), color=PALETTE["orange"])
    _draw_arrow(ax, (0.73, 0.63), (0.755, 0.63), color=PALETTE["gray"])
    ax.text(0.50, 0.12,
            "Negative empirical finding: Despite 26,453 params and pairwise attention,\n"
            "M3_set_attention underperforms M2_mixed_provenance across ALL visibility regimes (100%→0%).",
            ha="center", fontsize=7.8, color=PALETTE["red"],
            bbox=dict(boxstyle="round,pad=0.25", fc=PALETTE["red_light"], ec=PALETTE["red"], lw=0.8))
    ax.text(0.50, 0.02, "Params: M3_set_attention = 26,453 (hidden=48, 4 heads) | Verified directly from src/epistemic/predictors/neural.py",
            ha="center", fontsize=8.0, color=PALETTE["muted"])

    out = _save_fig(fig, "fig05_neural_architectures.png")
    plt.close(fig)
    PROVENANCE.register(
        figure_id="Fig05",
        filename="fig05_neural_architectures.png",
        title="Programmatic Neural Architecture Diagrams with Exact Tensor Shapes and Parameter Counts",
        visuals_covered=["Visual 07"],
        experiment_ids=["DEV-DEVICE-BENCHMARK-V3"],
        source_artifacts=["src/epistemic/predictors/neural.py", "results/DEV-DEVICE-BENCHMARK-V3/device_benchmark.json"],
        generating_function="make_fig05_neural_architectures",
        epistemic_status="VERIFIED IMPLEMENTATION SPECIFICATION (Exact PyTorch modules & parameter counts)",
    )
    return out


# ---------------------------------------------------------------------------
# FIGURE 6: Visual 09 (Shortcut Pathway) + Visual 10 (Dropout Sweep + Fix)
# ---------------------------------------------------------------------------
def make_fig06_finding_a_source_shortcuts() -> Path:
    e1 = load_json("results/E1-SOURCE-DROPOUT-003/summary.json")
    df_seed = load_csv("results/E1-SOURCE-DROPOUT-003/per_seed.csv")
    fix100 = load_json("results/E1-PREFLIGHT-DROPOUT100-001/summary.json")

    fig = plt.figure(figsize=(15.0, 5.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.02, 1.15, 1.15], wspace=0.30)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    # ---- Panel A: Visual 09 — Conceptual Shortcut Hypothesis ----
    ax0.set_xlim(0, 1)
    ax0.set_ylim(0, 1)
    ax0.axis("off")
    ax0.set_title("A. Shortcut Hypothesis (Conceptual)", loc="left", pad=8)

    # Top: Without dropout
    ax0.add_patch(FancyBboxPatch((0.02, 0.53), 0.96, 0.43, boxstyle="round,pad=0.01,rounding_size=0.02",
                                 fc="#FEF2F2", ec=PALETTE["red"], lw=1.0))
    ax0.text(0.50, 0.915, "0% ID Dropout: Memorized ID Dominates", ha="center", fontsize=8.0, fontweight="bold", color=PALETTE["red"])
    _draw_box(ax0, 0.04, 0.72, 0.31, 0.14, "Source ID u_i", fc=PALETTE["red_light"], ec=PALETTE["red"], fontsize=7.9, bold=True)
    _draw_box(ax0, 0.04, 0.56, 0.31, 0.13, "History (k, m)", fc=PALETTE["gray_light"], ec=PALETTE["gray"], fontsize=7.9)
    _draw_box(ax0, 0.57, 0.61, 0.39, 0.22, "M1 Predictor", subtext="Fails on unseen u_i", fc=PALETTE["purple_light"], ec=PALETTE["purple"], fontsize=8.0, bold=True)
    _draw_arrow(ax0, (0.36, 0.79), (0.565, 0.74), color=PALETTE["red"], lw=2.6, label="shortcut", label_offset=(0.0, 0.05), fontsize=7.4)
    _draw_arrow(ax0, (0.36, 0.62), (0.565, 0.68), color=PALETTE["gray"], lw=0.9, ls=":")

    # Bottom: With 50% dropout
    ax0.add_patch(FancyBboxPatch((0.02, 0.04), 0.96, 0.44, boxstyle="round,pad=0.01,rounding_size=0.02",
                                 fc="#F0FDFD", ec=PALETTE["teal"], lw=1.0))
    ax0.text(0.50, 0.435, "50% ID Dropout: Transferable History Use", ha="center", fontsize=8.0, fontweight="bold", color=PALETTE["teal"])
    _draw_box(ax0, 0.04, 0.25, 0.31, 0.13, "Masked ID (50%)", fc=PALETTE["orange_light"], ec=PALETTE["orange"], fontsize=7.8, ls="--")
    _draw_box(ax0, 0.04, 0.08, 0.31, 0.14, "History (k, m)", fc=PALETTE["teal_light"], ec=PALETTE["teal"], fontsize=7.9, bold=True)
    _draw_box(ax0, 0.57, 0.13, 0.39, 0.22, "M1 Predictor", subtext="Pareto gain:\nseen & unseen", fc=PALETTE["purple_light"], ec=PALETTE["purple"], fontsize=8.0, bold=True)
    _draw_arrow(ax0, (0.36, 0.31), (0.565, 0.27), color=PALETTE["orange"], lw=1.1, ls="--", label="✕ masked", label_offset=(0.0, 0.05), fontsize=7.3)
    _draw_arrow(ax0, (0.36, 0.15), (0.565, 0.20), color=PALETTE["teal"], lw=2.4, label="calibrated", label_offset=(0.0, -0.055), fontsize=7.4)

    # ---- Panels B & C: Visual 10 — Source-Dropout Curves (Brier & Posterior KL) ----
    rates = [0, 10, 25, 50, 100]
    m_names = [f"M1_id_dropout_{r:02d}" if r < 100 else "M1_id_dropout_100" for r in rates]

    for ax, metric_seen, metric_unseen, ylabel, title in (
        (ax1, "brier", "brier", "Brier Score (lower is better)", "B. Brier vs. ID Dropout (5 seeds)"),
        (ax2, "kl_to_matched_ref", "kl_to_info_matched", "Posterior KL to Matched Oracle (nats)", "C. Posterior KL vs. ID Dropout (5 seeds)"),
    ):
        seen_means, seen_stds, unseen_means, unseen_stds = [], [], [], []
        for r, mn in zip(rates[:-1], m_names[:-1], strict=True):
            s_vals = df_seed[(df_seed["split"] == "dev") & (df_seed["model"] == mn)][metric_seen].to_numpy()
            u_vals = df_seed[(df_seed["split"] == "dev_unseen") & (df_seed["model"] == mn)][metric_unseen].to_numpy()
            seen_means.append(s_vals.mean()); seen_stds.append(s_vals.std(ddof=1))
            unseen_means.append(u_vals.mean()); unseen_stds.append(u_vals.std(ddof=1))
            ax.scatter(np.full_like(s_vals, r - 1.2), s_vals, color=PALETTE["blue"], alpha=0.35, s=22, zorder=2)
            ax.scatter(np.full_like(u_vals, r + 1.2), u_vals, color=PALETTE["red"], alpha=0.35, s=22, zorder=2)

        if metric_seen == "brier":
            s100_fix_m = fix100["M1_id_dropout_100_fixed"]["dev"]["brier_mean"]
            s100_fix_s = fix100["M1_id_dropout_100_fixed"]["dev"]["brier_std"]
            u100_fix_m = fix100["M1_id_dropout_100_fixed"]["dev_unseen"]["brier_mean"]
            u100_fix_s = fix100["M1_id_dropout_100_fixed"]["dev_unseen"]["brier_std"]
            s100_anom_m = fix100["M1_id_dropout_100_preserved_audit002_anomaly"]["dev"]["brier_mean"]
            eb_u = e1["results_by_split"]["dev_unseen"]["B3_EB_indep_bayes"]["brier_mean"]
            o3_s = e1["results_by_split"]["dev"]["O3_train_labels_plus_eval_hist"]["brier_mean"]
        else:
            s100_fix_m = fix100["M1_id_dropout_100_fixed"]["dev"]["kl_to_info_matched_mean"]
            s100_fix_s = fix100["M1_id_dropout_100_fixed"]["dev"]["kl_to_info_matched_std"]
            u100_fix_m = fix100["M1_id_dropout_100_fixed"]["dev_unseen"]["kl_to_info_matched_mean"]
            u100_fix_s = fix100["M1_id_dropout_100_fixed"]["dev_unseen"]["kl_to_info_matched_std"]
            s100_anom_m = fix100["M1_id_dropout_100_preserved_audit002_anomaly"]["dev"]["kl_to_info_matched_mean"]
            eb_u = e1["results_by_split"]["dev_unseen"]["B3_EB_indep_bayes"]["kl_to_info_matched_mean"]
            o3_s = 0.0

        seen_means.append(s100_fix_m); seen_stds.append(s100_fix_s)
        unseen_means.append(u100_fix_m); unseen_stds.append(u100_fix_s)

        ax.errorbar(rates, seen_means, yerr=seen_stds, fmt="o-", color=PALETTE["blue"], lw=2.1, capsize=3.5, ms=5.5,
                    label="Seen sources (fixed 100%)")
        ax.errorbar(rates, unseen_means, yerr=unseen_stds, fmt="s-", color=PALETTE["red"], lw=2.1, capsize=3.5, ms=5.5,
                    label="Unseen sources (zero-shot)")
        ax.scatter([100], [s100_anom_m], marker="X", s=100, color=PALETTE["orange"], edgecolor=PALETTE["dark"], lw=0.8, zorder=6,
                   label="Anomalous 100% seen (preserved bug)")
        ax.axhline(eb_u, color=PALETTE["teal"], ls="--", lw=1.2, label=f"Classical B3_EB unseen ({eb_u:.4f})")
        if metric_seen == "brier":
            ax.axhline(o3_s, color=PALETTE["blue"], ls=":", lw=1.2, label=f"O3 cross-world seen ({o3_s:.4f})")

        ax.axvline(50, color=PALETTE["teal"], ls=":", lw=1.1, alpha=0.7)
        ax.set_title(title, loc="left", pad=8)
        ax.set_xlabel("Source-ID Dropout Probability (%)")
        ax.set_ylabel(ylabel)
        ax.set_xticks(rates)
        ax.legend(loc="upper right", fontsize=7.3)

    out = _save_fig(fig, "fig06_finding_a_source_shortcuts.png")
    plt.close(fig)
    PROVENANCE.register(
        figure_id="Fig06",
        filename="fig06_finding_a_source_shortcuts.png",
        title="Finding A: Source-Identity Shortcut Hypothesis and 5-Seed Dropout Response Curves (With Remediated 100% Control)",
        visuals_covered=["Visual 09", "Visual 10"],
        experiment_ids=["E1-SOURCE-DROPOUT-003", "E1-PREFLIGHT-DROPOUT100-001"],
        source_artifacts=[
            "results/E1-SOURCE-DROPOUT-003/summary.json",
            "results/E1-SOURCE-DROPOUT-003/per_seed.csv",
            "results/E1-PREFLIGHT-DROPOUT100-001/summary.json",
        ],
        generating_function="make_fig06_finding_a_source_shortcuts",
        epistemic_status="PRELIMINARY DEV RESULT (N_eval = 1,000 worlds, S = 5 seeds, 1 source pool)",
    )
    return out


# ---------------------------------------------------------------------------
# FIGURE 7: Visual 11 (R3 Stronger Baseline) + Visual 12 (Reliability Shift)
# ---------------------------------------------------------------------------
def make_fig07_finding_a_r3_and_shift() -> Path:
    r34 = load_json("results/PREFLIGHT-R3-R4-001/summary.json")
    e1 = load_json("results/E1-SOURCE-DROPOUT-003/summary.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.3), gridspec_kw={"wspace": 0.25})

    # ---- Panel A: Visual 11 — R3 Stronger Unknown-Source Baseline Audit ----
    m_r3 = r34["r3_unknown_source_embedding_audit"]["metrics_5seed_mean_sd"]

    def _parse_ms(s: str) -> tuple[float, float]:
        a, b = s.split("+/-")
        return float(a.strip()), float(b.strip())

    items = [
        ("M1_drop00\nZero-UNK\n(orig)", *_parse_ms(m_r3["M1_id_dropout_00"]["original_zero_unk"]["unseen_kl"]), PALETTE["red"]),
        ("M1_drop00\nMean-Emb\nFallback", *_parse_ms(m_r3["M1_id_dropout_00"]["mean_embedding"]["unseen_kl"]), PALETTE["orange"]),
        ("M1_drop00\nMarg-Seen\n(R3 Primary)", *_parse_ms(m_r3["M1_id_dropout_00"]["marginalize_seen_embeddings"]["unseen_kl"]), PALETTE["purple"]),
        ("M1_drop50\n50% ID\nDropout", *_parse_ms(m_r3["M1_id_dropout_50"]["original_zero_unk"]["unseen_kl"]), PALETTE["teal"]),
        ("M1_hist\nNo Source\nID", *_parse_ms(m_r3["M1_history_only"]["original_zero_unk"]["unseen_kl"]), PALETTE["blue"]),
        ("B3_EB\n(3 params,\nE1 dev*)", e1["results_by_split"]["dev_unseen"]["B3_EB_indep_bayes"]["kl_to_info_matched_mean"], 0.0, PALETTE["gray"]),
    ]
    xs = np.arange(len(items))
    vals = [x[1] for x in items]
    errs = [x[2] for x in items]
    cols = [x[3] for x in items]

    bars = ax1.bar(xs, vals, yerr=errs, capsize=4, color=cols, alpha=0.90, edgecolor=PALETTE["dark"], lw=0.7, width=0.58)
    for bar, v, err in zip(bars, vals, errs, strict=True):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + err + 0.015, f"{v:.4f}", ha="center", va="bottom", fontsize=8.1, fontweight="bold")

    ratio = vals[2] / vals[3]
    ax1.annotate(
        f"{ratio:.1f}× unseen KL gap survives\nR3 UNK-fallback correction!",
        xy=(3, vals[3] + 0.045), xytext=(3.85, 0.44),
        ha="center", fontsize=8.4, fontweight="bold", color=PALETTE["teal"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.4),
        bbox=dict(boxstyle="round,pad=0.3", fc=PALETTE["teal_light"], ec=PALETTE["teal"], lw=0.9),
    )
    ax1.set_xticks(xs)
    ax1.set_xticklabels([x[0] for x in items], fontsize=7.6)
    ax1.set_ylabel("Unseen-Source Posterior KL to O2 (nats)")
    ax1.set_ylim(0, 0.62)
    ax1.set_title("A. R3 Baseline Hardening: Shortcut vs. Untrained UNK (5 seeds)", loc="left", pad=8)
    ax1.text(0.0, -0.24, "*B3_EB shown from matched E1-SOURCE-DROPOUT-003 unseen split (same Beta(2,1.5) prior); R3 neural bars from PREFLIGHT-R3-R4-001 (N=1,000).",
             transform=ax1.transAxes, fontsize=7.2, style="italic", color=PALETTE["muted"])

    # ---- Panel B: Visual 12 — Stale Source Identities Under Reliability Shift ----
    models_s = [
        ("O2_single_world", "O2\n(Stat. Bayes)", PALETTE["blue"]),
        ("B6_robust_shift_g30", "B6_robust\n(γ=0.30)", PALETTE["teal"]),
        ("M1_history_only", "M1_hist", PALETTE["gray"]),
        ("M1_id_dropout_50", "M1_drop50", PALETTE["purple"]),
        ("M1_id_history_gated", "M1_gated\n(stale ID!)", PALETTE["orange"]),
        ("M1_id_dropout_00", "M1_drop00", PALETTE["red"]),
    ]
    splits = [
        ("dev", "Stationary Seen (dev)", PALETTE["blue"]),
        ("dev_rel_shift_silent", "Silent Shift (Δr = -0.35)", PALETTE["orange"]),
        ("dev_rel_shift_recent_m8", "Observable Recent Shift (m = 8)", PALETTE["red"]),
    ]
    x = np.arange(len(models_s))
    w = 0.25
    for j, (sp, sp_lbl, col) in enumerate(splits):
        y = [e1["results_by_split"][sp][m]["brier_mean"] for m, _, _ in models_s]
        ax2.bar(x + (j - 1) * w, y, width=w, color=col, alpha=0.88, edgecolor=PALETTE["dark"], lw=0.6, label=sp_lbl)

    ax2.annotate(
        "Stale ID overrides\nfresh m=8 evidence\n(0.2247 vs 0.0206 O2)",
        xy=(4 + w, e1["results_by_split"]["dev_rel_shift_recent_m8"]["M1_id_history_gated"]["brier_mean"]),
        xytext=(4.35, 0.355), ha="center", fontsize=7.6, fontweight="bold", color=PALETTE["red"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=1.2),
        bbox=dict(boxstyle="round,pad=0.22", fc=PALETTE["red_light"], ec=PALETTE["red"], lw=0.8),
    )
    ax2.annotate(
        "Stationary Bayes\nmisspecification\nunder silent drift",
        xy=(0, e1["results_by_split"]["dev_rel_shift_silent"]["O2_single_world"]["brier_mean"]),
        xytext=(0.75, 0.380), ha="center", fontsize=7.5, color=PALETTE["orange"], fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=PALETTE["orange"], lw=1.1),
        bbox=dict(boxstyle="round,pad=0.20", fc=PALETTE["orange_light"], ec=PALETTE["orange"], lw=0.8),
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl, _ in models_s], fontsize=7.8)
    ax2.set_ylabel("Brier Score (lower is better)")
    ax2.set_ylim(0, 0.455)
    ax2.set_title("B. Stationary vs. Silent vs. Recent Shift (E1-SOURCE-DROPOUT)", loc="left", pad=8)
    ax2.legend(loc="upper center", ncol=3, fontsize=7.2, bbox_to_anchor=(0.50, 1.005))

    out = _save_fig(fig, "fig07_finding_a_r3_and_shift.png")
    plt.close(fig)
    PROVENANCE.register(
        figure_id="Fig07",
        filename="fig07_finding_a_r3_and_shift.png",
        title="Finding A: R3 Unknown-Source Fallback Hardening and Stale Source-Identity Override Under Reliability Shift",
        visuals_covered=["Visual 11", "Visual 12"],
        experiment_ids=["PREFLIGHT-R3-R4-001", "E1-SOURCE-DROPOUT-003"],
        source_artifacts=["results/PREFLIGHT-R3-R4-001/summary.json", "results/E1-SOURCE-DROPOUT-003/summary.json"],
        generating_function="make_fig07_finding_a_r3_and_shift",
        epistemic_status="PRELIMINARY DEV RESULT (N = 1,000 worlds, S = 5 seeds)",
    )
    return out


# ---------------------------------------------------------------------------
# FIGURE 8: Visual 13 (Hidden Dependency Structures) + Visual 14 (Bell Explosion)
# ---------------------------------------------------------------------------
def _bell_numbers(n_max: int) -> list[int]:
    """Compute exact Bell numbers B_0..B_{n_max} via Bell triangle."""
    tri = [[1]]
    for n in range(1, n_max + 1):
        row = [tri[-1][-1]]
        for k in range(n):
            row.append(row[-1] + tri[-1][k])
        tri.append(row)
    return [row[0] for row in tri]


def make_fig08_finding_b_latent_graphs_and_bell() -> Path:
    # Compute exact partition posterior for 4 identical positive reports (r_bar = 0.75, c = 0.95, CRP theta = 1.0)
    claims = np.ones(4, dtype=np.int8)
    ks = np.full(4, 7.0, dtype=np.float64)
    ms = np.full(4, 10.0, dtype=np.float64)
    obs_cids = np.arange(4, dtype=np.int64)
    pk = np.zeros(4, dtype=bool)
    res_lg = exact_latent_provenance_single(
        claims=claims, history_correct=ks, history_total=ms,
        observed_cluster_ids=obs_cids, provenance_known=pk,
        copy_prob_prior=0.95, prior_pi=0.5, beta_alpha=2.0, beta_beta=1.5, crp_theta=1.0,
        history_mode="shared_cluster_history",
    )
    p_marg = res_lg.p_y1
    parts = list(enumerate_set_partitions(4))

    from scipy.special import logsumexp

    q_bar = (2.0 + 7.0) / (2.0 + 1.5 + 10.0)
    c_val = 0.95
    log_ws = []
    p_y1s = []
    for g in parts:
        ll_y = [math.log(0.5), math.log(0.5)]
        for blk in g:
            kb = len(blk)
            for y in (0, 1):
                p_z1 = q_bar if y == 1 else (1.0 - q_bar)
                t_z1 = math.log(p_z1) + kb * math.log(c_val)
                t_z0 = math.log(1.0 - p_z1) + kb * math.log(1.0 - c_val)
                ll_y[y] += float(logsumexp([t_z1, t_z0]))
        log_ev = float(logsumexp(ll_y))
        log_ws.append(log_crp_partition_prior(g, theta=1.0) + log_ev)
        p_y1s.append(math.exp(ll_y[1] - log_ev))

    log_ws_arr = np.asarray(log_ws)
    w_post = np.exp(log_ws_arr - float(logsumexp(log_ws_arr)))
    p_check = float(np.dot(w_post, p_y1s))
    assert abs(p_check - p_marg) < 1e-10, f"Mismatch {p_check} vs {p_marg}"

    # Aggregate by signature: (1,1,1,1)=4 indep, (2,1,1), (2,2), (3,1), (4,)=1 shared origin
    sig_order = [(1, 1, 1, 1), (2, 1, 1), (2, 2), (3, 1), (4,)]
    sig_labels = [
        "4 Independent\n(1,1,1,1) [1 graph]",
        "1 Pair + 2 Indep.\n(2,1,1) [6 graphs]",
        "2 Shared Pairs\n(2,2) [3 graphs]",
        "1 Triple + 1 Indep.\n(3,1) [4 graphs]",
        "1 Single Origin\n(4) [1 graph]",
    ]
    sig_w, sig_py = [], []
    for sig in sig_order:
        idxs = [i for i, g in enumerate(parts) if tuple(sorted((len(b) for b in g), reverse=True)) == sig]
        sig_w.append(float(np.sum(w_post[idxs])))
        sig_py.append(float(p_y1s[idxs[0]]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2), gridspec_kw={"width_ratios": [1.2, 1.0], "wspace": 0.25})

    # ---- Panel A: Visual 13 — Partition Posterior Weights vs. Conditional Belief ----
    xs = np.arange(len(sig_order))
    bars = ax1.bar(xs, sig_w, width=0.55, color=PALETTE["blue"], alpha=0.85, edgecolor=PALETTE["dark"], lw=0.7,
                   label="Total Partition Posterior Weight  Σ P(G | E)")
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.plot(xs, sig_py, "o-", color=PALETTE["orange"], lw=2.3, ms=7.0, label="Graph-Conditioned Belief  P(Y=1 | E, G)")
    ax1_r.axhline(p_marg, color=PALETTE["teal"], ls="--", lw=2.0,
                  label=f"Exact Marginalized  P(Y=1|E) = Σ P(Y|E,G)P(G|E) = {p_marg:.3f}")

    for i, (wv, pyv) in enumerate(zip(sig_w, sig_py, strict=True)):
        ax1.text(i, wv + 0.015, f"{wv:.1%}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=PALETTE["blue"])
        ax1_r.text(i, pyv + 0.025, f"{pyv:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=PALETTE["orange"])

    ax1.set_xticks(xs)
    ax1.set_xticklabels(sig_labels, fontsize=7.8)
    ax1.set_ylabel("Partition Posterior Weight  P(G | E)", color=PALETTE["blue"])
    ax1.set_ylim(0, max(sig_w) * 1.32)
    ax1_r.set_ylabel("Posterior Belief  P(Y = 1 | E, G)", color=PALETTE["orange"])
    ax1_r.set_ylim(0.55, 1.09)
    ax1.set_title("A. Four Identical Reports (S=[1,1,1,1]): Exact 15-Graph Bayes", loc="left", pad=8)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, fontsize=7.7)

    # ---- Panel B: Visual 14 — Combinatorial Explosion of Bell Numbers ----
    bells = _bell_numbers(16)
    ns_b = np.arange(1, 17)
    b_vals = np.array(bells[1:], dtype=np.float64)

    ax2.axvspan(0.5, 7.5, color=PALETTE["teal_light"], alpha=0.50, label="Tractable exact enumeration (n ≤ 7, B_7 = 877)")
    ax2.axvspan(7.5, 16.5, color=PALETTE["red_light"], alpha=0.35, label="Intractable regime → CRP-IS / GFlowNets")
    ax2.semilogy(ns_b, b_vals, "o-", color=PALETTE["purple"], lw=2.3, ms=5.8)

    for n_mark, dx_m, mult_y, ha_m in (
        (4, -0.4, 7.0, "center"),
        (6, -0.4, 8.0, "center"),
        (8, -0.6, 8.0, "right"),
        (10, -0.7, 7.0, "right"),
        (12, -0.7, 7.0, "right"),
        (16, -0.9, 0.18, "right"),
    ):
        bv = bells[n_mark]
        lbl = f"B_{n_mark} = {bv:,}" if bv < 10**7 else f"B_{n_mark} ≈ {bv:.2e}"
        ax2.annotate(
            lbl, xy=(n_mark, bv), xytext=(n_mark + dx_m, bv * mult_y),
            ha=ha_m, fontsize=7.8, fontweight="bold", color=PALETTE["dark"],
            arrowprops=dict(arrowstyle="->", color=PALETTE["gray"], lw=0.8),
        )

    ax2.set_xlabel("Number of Reports n in World")
    ax2.set_ylabel("Number of Admissible Partitions  B_n  (log scale)")
    ax2.set_xticks([1, 2, 4, 6, 8, 10, 12, 14, 16])
    ax2.set_ylim(0.7, 2e11)
    ax2.set_title("B. Combinatorial Explosion of Partitions (Bell Numbers)", loc="left", pad=8)
    ax2.legend(loc="upper left", fontsize=7.8)

    out = _save_fig(fig, "fig08_finding_b_latent_graphs_and_bell.png")
    plt.close(fig)
    PROVENANCE.register(
        figure_id="Fig08",
        filename="fig08_finding_b_latent_graphs_and_bell.png",
        title="Hidden Dependency Structures (Exact 15-Partition Marginalization) and Bell-Number Combinatorial Explosion",
        visuals_covered=["Visual 13", "Visual 14"],
        experiment_ids=["EXACT-THEORY"],
        source_artifacts=["src/epistemic/oracle/latent_graph.py"],
        generating_function="make_fig08_finding_b_latent_graphs_and_bell",
        epistemic_status="VERIFIED EXACT MATHEMATICS (Computed live via src/epistemic/oracle/latent_graph.py)",
    )
    return out


# ---------------------------------------------------------------------------
# FIGURE 9: Visual 15 — Provenance Visibility Sweep (Brier & NLL)
# ---------------------------------------------------------------------------
def make_fig09_finding_b_provenance_sweep() -> Path:
    e2 = load_json("results/E2-PROVENANCE-003/summary.json")
    is_pre = load_json("results/E2-PREFLIGHT-APPROX-IS-001/summary.json")

    splits = ["vis_100_obs", "vis_75_mcar", "vis_50_mcar", "vis_25_mcar", "vis_00_hidden", "vis_mnar_large"]
    x_labels = ["100%\nObs", "75%\nMCAR", "50%\nMCAR", "25%\nMCAR", "0%\nHidden", "MNAR\nLarge"]
    xs = np.arange(len(splits))

    models = [
        ("B5_classical_cluster_bayes", "B5 Classical Cluster (3p)", PALETTE["blue"], "o--"),
        ("M2_cluster_aware", "M2_cluster_aware (21.5k)", PALETTE["red"], "s-"),
        ("M2_mixed_provenance", "M2_mixed_provenance (21.5k)", PALETTE["teal"], "^-"),
        ("B5_fallback_hybrid", "B5–M1 Fallback Hybrid*", PALETTE["orange"], "D-"),
        ("M1_history_only", "M1_history_only (8.8k)", PALETTE["gray"], "v:"),
        ("M3_set_attention", "M3_set_attention (26.5k, neg.)", PALETTE["purple"], "x-."),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2), gridspec_kw={"wspace": 0.22})

    for ax, m_key, s_key, ylabel, title in (
        (ax1, "brier_mean", "brier_std", "Brier Score (lower is better)", "A. Brier Score Across Provenance Visibility (E2-PROVENANCE-003)"),
        (ax2, "nll_mean", "nll_std", "Negative Log-Likelihood (nats, lower is better)", "B. NLL Across Provenance Visibility (E2-PROVENANCE-003)"),
    ):
        for m, lbl, col, fmt in models:
            y = [e2["results_by_split"][sp][m][m_key] for sp in splits]
            yerr = [e2["results_by_split"][sp][m][s_key] for sp in splits]
            ax.errorbar(xs, y, yerr=yerr, fmt=fmt, color=col, lw=2.0, ms=5.5, capsize=3.0, label=lbl, alpha=0.92)

        ax.axvline(4.5, color=PALETTE["border"], ls=":", lw=1.2)
        ax.set_xticks(xs)
        ax.set_xticklabels(x_labels, fontsize=8.6)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", pad=8)

    nll_c = e2["results_by_split"]["vis_00_hidden"]["M2_cluster_aware"]["nll_mean"]
    ax2.annotate(
        f"Brittle collapse\n(NLL={nll_c:.3f})",
        xy=(4, nll_c), xytext=(2.85, 0.88),
        fontsize=8.1, fontweight="bold", color=PALETTE["red"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=1.2),
        bbox=dict(boxstyle="round,pad=0.24", fc=PALETTE["red_light"], ec=PALETTE["red"], lw=0.8),
    )
    is128_nll = is_pre["large_worlds"]["vis_00_hidden"]["B5_approx_partition_is128"]["nll"]
    is128_brier = is_pre["large_worlds"]["vis_00_hidden"]["B5_approx_partition_is128"]["brier"]
    ax2.text(
        0.02, 0.96,
        f"Separate Preflight Cohort (E2-PREFLIGHT-APPROX-IS-001, N=1,000):\n"
        f"Purely classical 4-param B5_approx_partition_is128 achieves\n"
        f"Hidden-0% NLL={is128_nll:.4f}, Brier={is128_brier:.4f} (3.97s CPU).",
        transform=ax2.transAxes, va="top", ha="left", fontsize=7.6, color=PALETTE["blue"],
        bbox=dict(boxstyle="round,pad=0.28", fc=PALETTE["blue_light"], ec=PALETTE["blue"], lw=0.85, alpha=0.92),
    )
    ax1.legend(loc="upper left", fontsize=7.6)
    ax1.text(0.0, -0.17, "*B5–M1 Fallback Hybrid combines classical B5 (3p) + neural M1_history_only (8,833p). N_eval=800 worlds/split, 5 seeds.",
             transform=ax1.transAxes, fontsize=7.4, style="italic", color=PALETTE["muted"])

    out = _save_fig(fig, "fig09_finding_b_provenance_sweep.png")
    plt.close(fig)
    PROVENANCE.register(
        figure_id="Fig09",
        filename="fig09_finding_b_provenance_sweep.png",
        title="Finding B: Provenance Visibility Sweep (100% to 0% MCAR and MNAR) in Brier and NLL",
        visuals_covered=["Visual 15"],
        experiment_ids=["E2-PROVENANCE-003", "E2-PREFLIGHT-APPROX-IS-001"],
        source_artifacts=["results/E2-PROVENANCE-003/summary.json", "results/E2-PREFLIGHT-APPROX-IS-001/summary.json"],
        generating_function="make_fig09_finding_b_provenance_sweep",
        epistemic_status="PRELIMINARY DEV RESULT (N_eval = 800 worlds/split, S = 5 seeds)",
    )
    return out


# ---------------------------------------------------------------------------
# FIGURE 10: Visual 16 (Classical vs Neural) + Visual 17 (MC Convergence) + Visual 18 (Compute Frontier)
# ---------------------------------------------------------------------------
def make_fig10_finding_b_classical_vs_neural_mc() -> Path:
    lg = load_json("results/E2-LATENT-GRAPH-001/summary.json")
    is_pre = load_json("results/E2-PREFLIGHT-APPROX-IS-001/summary.json")
    r34 = load_json("results/PREFLIGHT-R3-R4-001/summary.json")
    bench = load_json("results/DEV-DEVICE-BENCHMARK-V3/device_benchmark.json")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.8, 5.2), gridspec_kw={"wspace": 0.34})

    # ---- Panel A: Visual 16 — Hidden-Provenance KL to Exact O4_latent_partition_exact ----
    lg0 = lg["results"]["small_vis00"]["models"]
    pre0 = is_pre["small_worlds"]["small_vis00"]

    bars_spec = [
        ("Naive B5\n(A*)", lg0["B5_classical_cluster_bayes"]["kl_to_latent_exact"], PALETTE["gray"]),
        ("M3_attn\nens (A*)", lg0["M3_set_attention_ens"]["kl_to_latent_exact"], PALETTE["purple"]),
        ("M2_mixed\nens (A*)", lg0["M2_mixed_provenance_ens"]["kl_to_latent_exact"], PALETTE["teal"]),
        ("Naive B5\n(B†)", pre0["B5_classical_cluster_bayes"]["kl_to_latent_exact"], PALETTE["gray"]),
        ("B5_IS-32\n4p (B†)", pre0["B5_approx_partition_is32"]["kl_to_latent_exact"], PALETTE["blue"]),
        ("B5_IS-128\n4p (B†)", pre0["B5_approx_partition_is128"]["kl_to_latent_exact"], PALETTE["blue"]),
    ]
    xs = np.arange(len(bars_spec))
    vals = [b[1] for b in bars_spec]
    cols = [b[2] for b in bars_spec]
    ax1.bar(xs, vals, color=cols, alpha=0.88, edgecolor=PALETTE["dark"], lw=0.7, width=0.58)
    ax1.axvline(2.5, color=PALETTE["orange"], ls="--", lw=1.2)
    ax1.set_yscale("log")
    ax1.set_ylim(5e-4, 0.65)
    for i, v in enumerate(vals):
        ax1.text(i, v * 1.18, f"{v:.4f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([b[0] for b in bars_spec], fontsize=7.5)
    ax1.set_ylabel("KL to Exact O4_latent_partition (nats, log)")
    ax1.set_title("A. Small-World 0%-Vis KL to O4", loc="left", pad=8)
    ax1.text(0.0, -0.22, "*Cohort A: E2-LATENT-GRAPH-001 (N=150, n≤6). †Cohort B: E2-PREFLIGHT-APPROX-IS-001 (N=150, n≤6).",
             transform=ax1.transAxes, fontsize=7.0, style="italic", color=PALETTE["muted"])

    # ---- Panel B: Visual 17 — Monte Carlo CRP-IS Convergence (PREFLIGHT-R3-R4-001) ----
    r4_v0 = r34["r4_approx_partition_crp_is_verification"]["small_vis00_N300_5mc_seeds"]
    ms = np.array([32, 128, 512], dtype=np.float64)
    kls = np.array([r4_v0[f"M_{int(m)}"]["true_param_kl_to_O4"] for m in ms])
    sds = np.array([r4_v0[f"M_{int(m)}"]["true_param_mc_sd"] for m in ms])
    ess_r = np.array([r4_v0[f"M_{int(m)}"]["ess_ratio"] for m in ms])

    ref_kl = kls[0] * (ms[0] / ms)
    ref_sd = sds[0] * np.sqrt(ms[0] / ms)

    ax2.loglog(ms, kls, "o-", color=PALETTE["blue"], lw=2.3, ms=6.5, label="Measured KL to O4 (true params)")
    ax2.loglog(ms, ref_kl, "--", color=PALETTE["blue"], lw=1.2, alpha=0.65, label="Anchored O(1/M) slope")
    ax2.loglog(ms, sds, "s-", color=PALETTE["orange"], lw=2.0, ms=5.8, label="Measured MC Std Dev (5 MC seeds)")
    ax2.loglog(ms, ref_sd, ":", color=PALETTE["orange"], lw=1.2, alpha=0.7, label="Anchored O(1/√M) slope")

    for m_v, kl_v, er, y_mult in zip(ms, kls, ess_r, (0.38, 0.36, 0.34), strict=True):
        ax2.annotate(f"{kl_v:.6f}\n(ESS {er:.0%})", xy=(m_v, kl_v), xytext=(m_v, kl_v * y_mult),
                     fontsize=7.3, ha="center", color=PALETTE["blue"], fontweight="bold")
    ax2.set_xticks(ms)
    ax2.set_xticklabels(["32", "128\n(frozen)", "512"], fontsize=8.5)
    ax2.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.set_xlim(22, 720)
    ax2.set_xlabel("Sampled Partitions M  (log scale)")
    ax2.set_ylabel("KL Divergence (nats) / MC SD  (log scale)")
    ax2.set_ylim(1.5e-5, 0.06)
    ax2.set_title("B. CRP-IS Convergence (R4, N=300)", loc="left", pad=8)
    ax2.legend(loc="lower left", fontsize=7.1)

    # ---- Panel C: Visual 18 — Measured Accuracy–Compute Frontier ----
    pts = [
        ("O4_exact (0p)\n[n≤6 only]", pre0["O4_latent_partition_exact"]["inference_seconds"] / 150 * 1000, 1e-5, PALETTE["blue"], "D", (38.0, 7.5e-5), "right", "Train: 0s"),
        ("B5_IS-128 (4p)", pre0["B5_approx_partition_is128"]["inference_seconds"] / 150 * 1000, pre0["B5_approx_partition_is128"]["kl_to_latent_exact"], PALETTE["teal"], "o", (5.5, 9e-4), "left", "Train: 0.39s"),
        ("B5_IS-32 (4p)", pre0["B5_approx_partition_is32"]["inference_seconds"] / 150 * 1000, pre0["B5_approx_partition_is32"]["kl_to_latent_exact"], PALETTE["teal"], "^", (3.8, 5.2e-3), "left", "Train: 0.39s"),
        ("B5_classical (3p)", pre0["B5_classical_cluster_bayes"]["inference_seconds"] / 150 * 1000, pre0["B5_classical_cluster_bayes"]["kl_to_latent_exact"], PALETTE["gray"], "s", (4.5, 0.17), "left", "Train: 0.41s"),
        ("M2_mixed ens* (107.5k)", (bench["by_device"]["cpu"]["M2_cluster_aware"]["inference_seconds_500w"] / 500 * 1000) * 5,
         lg0["M2_mixed_provenance_ens"]["kl_to_latent_exact"], PALETTE["purple"], "P", (0.28, 0.045), "left", "Train: ~17s+"),
    ]
    for name, lat_ms, kl_v, col, mk, xy_txt, ha, tr_note in pts:
        ax3.scatter([lat_ms], [kl_v], s=105, color=col, marker=mk, edgecolor=PALETTE["dark"], lw=0.8, zorder=5)
        ax3.annotate(f"{name}\n({lat_ms:.2f} ms/w, {tr_note})", xy=(lat_ms, kl_v), xytext=xy_txt,
                     fontsize=7.1, ha=ha, color=PALETTE["dark"],
                     arrowprops=dict(arrowstyle="->", color=PALETTE["gray"], lw=0.8))

    ax3.set_xscale("log")
    ax3.set_yscale("log")
    ax3.set_xlim(0.18, 125)
    ax3.set_ylim(5e-6, 0.55)
    ax3.set_xlabel("Measured CPU Inference Latency (ms / world, log)")
    ax3.set_ylabel("KL to Exact O4 (nats, log; O4 at 1e-5)")
    ax3.set_title("C. CPU Accuracy–Compute Frontier", loc="left", pad=8)
    ax3.text(0.03, 0.04, "Amortization break-even:\nN* = C_train / (C_class - C_neural)\nRequires matched accuracy first\n(B5_IS-128 still 6.7× tighter).",
             transform=ax3.transAxes, fontsize=7.0, color=PALETTE["dark"],
             bbox=dict(boxstyle="round,pad=0.25", fc=PALETTE["panel"], ec=PALETTE["border"]))

    out = _save_fig(fig, "fig10_finding_b_classical_vs_neural_mc.png")
    plt.close(fig)
    PROVENANCE.register(
        figure_id="Fig10",
        filename="fig10_finding_b_classical_vs_neural_mc.png",
        title="Finding B: Classical vs. Neural Latent-Graph KL, Monte Carlo O(1/M) Convergence, and Measured Compute Frontier",
        visuals_covered=["Visual 16", "Visual 17", "Visual 18"],
        experiment_ids=["E2-LATENT-GRAPH-001", "E2-PREFLIGHT-APPROX-IS-001", "PREFLIGHT-R3-R4-001", "DEV-DEVICE-BENCHMARK-V3"],
        source_artifacts=[
            "results/E2-LATENT-GRAPH-001/summary.json",
            "results/E2-PREFLIGHT-APPROX-IS-001/summary.json",
            "results/PREFLIGHT-R3-R4-001/summary.json",
            "results/DEV-DEVICE-BENCHMARK-V3/device_benchmark.json",
        ],
        generating_function="make_fig10_finding_b_classical_vs_neural_mc",
        epistemic_status="PRELIMINARY DEV & PREFLIGHT BENCHMARKS (Cohorts explicitly demarcated)",
    )
    return out


# ---------------------------------------------------------------------------
# FIGURE 11: Visual 19 (Average vs Tail) + Visual 20 (Confidence Coverage Decomp)
# ---------------------------------------------------------------------------
def make_fig11_finding_c_average_vs_tail() -> Path:
    tr = load_json("results/E2-TAIL-RISK-003/summary.json")
    c2k = tr["results_by_condition"]["noisy_c080_k16_n2000"]

    models_p = [
        ("O2_single_world", "O2\nRef", "O2 Bayesian Ref", PALETTE["blue"]),
        ("B5_classical_cluster_bayes", "B5\n(3p)", "B5 Classical (3p)", PALETTE["teal"]),
        ("M2_cluster_aware_s0", "M2\n(s0)", "M2 Neural (s0)", PALETTE["purple"]),
        ("M2_temp_scaled", "M2\nT=0.96", "M2 Temp-Scaled", PALETTE["red"]),
    ]

    fig = plt.figure(figsize=(15.6, 5.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.85, 0.95, 1.55], wspace=0.48)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])

    xs = np.arange(len(models_p))
    # ---- Panel A: Average Brier Score ----
    briers = [c2k[m]["brier"] for m, _, _, _ in models_p]
    bars1 = ax1.bar(xs, briers, color=[c for _, _, _, c in models_p], alpha=0.88, edgecolor=PALETTE["dark"], lw=0.7, width=0.56)
    for b, v in zip(bars1, briers, strict=True):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.0018, f"{v:.4f}", ha="center", va="bottom", fontsize=8.1, fontweight="bold")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([s for _, s, _, _ in models_p], fontsize=8.2)
    ax1.set_ylim(0.14, 0.205)
    ax1.set_ylabel("Average Brier Score")
    ax1.set_title("A. Modest Brier Gap (+0.0086)", loc="left", pad=8)

    # ---- Panel B: Total High-Confidence Errors at tau = 0.90 in 2,000 Worlds ----
    errs90 = [c2k[m]["tail_audit"]["by_threshold"]["0.90"]["hc_errors"] for m, _, _, _ in models_p]
    bars2 = ax2.bar(xs, errs90, color=[c for _, _, _, c in models_p], alpha=0.88, edgecolor=PALETTE["dark"], lw=0.7, width=0.56)
    for b, v in zip(bars2, errs90, strict=True):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v}/2000\n({v/20:.2f}%)", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2.annotate(
        f"{errs90[2]/errs90[0]:.2f}× more errors\nthan O2!",
        xy=(2, errs90[2] + 10), xytext=(0.65, 82),
        fontsize=8.0, fontweight="bold", color=PALETTE["red"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=1.3),
        bbox=dict(boxstyle="round,pad=0.22", fc=PALETTE["red_light"], ec=PALETTE["red"], lw=0.8),
    )
    ax2.set_xticks(xs)
    ax2.set_xticklabels([s for _, s, _, _ in models_p], fontsize=8.2)
    ax2.set_ylim(0, 98)
    ax2.set_ylabel("HC Errors  (τ = 0.90, N = 2,000)")
    ax2.set_title("B. 3.0×–3.4× Tail-Error Surge", loc="left", pad=8)

    # ---- Panel C: Visual 20 — Confidence Coverage Decomposition (Stacked Horizontal Bars) ----
    y_pos = np.arange(len(models_p))
    corr, inc, below = [], [], []
    for m, _, _, _ in models_p:
        t90 = c2k[m]["tail_audit"]["by_threshold"]["0.90"]
        hc = t90["hc_count"]
        err = t90["hc_errors"]
        corr.append(hc - err)
        inc.append(err)
        below.append(t90["n_worlds"] - hc)

    corr_a, inc_a, below_a = np.array(corr), np.array(inc), np.array(below)
    ax3.barh(y_pos, corr_a, color=PALETTE["teal"], alpha=0.90, edgecolor=PALETTE["dark"], lw=0.6, height=0.54, label="Confident & Correct")
    ax3.barh(y_pos, inc_a, left=corr_a, color=PALETTE["red"], alpha=0.92, edgecolor=PALETTE["dark"], lw=0.6, height=0.54, label="Confident & Incorrect (e_0.90)")
    ax3.barh(y_pos, below_a, left=corr_a + inc_a, color=PALETTE["gray_light"], edgecolor=PALETTE["border"], lw=0.6, height=0.54, label="Below Threshold (< 0.90)")

    for i, (m, _, _, _) in enumerate(models_p):
        t90 = c2k[m]["tail_audit"]["by_threshold"]["0.90"]
        summary = f"{corr[i]} / {inc[i]} / {below[i]}  |  C={t90['coverage']:.1%}, R={t90['hcer']:.1%}"
        ax3.text(2040, i, summary, va="center", ha="left", fontsize=7.8, color=PALETTE["dark"])

    ax3.set_yticks(y_pos)
    ax3.set_yticklabels([long_lbl for _, _, long_lbl, _ in models_p], fontsize=8.3)
    ax3.invert_yaxis()
    ax3.set_xlim(0, 3250)
    ax3.set_xticks([0, 500, 1000, 1500, 2000])
    ax3.set_xlabel("Worlds (Total N = 2,000)   |   Identity:  e_τ / N = C_τ · R_τ")
    ax3.set_title("C. Coverage Decomposition (τ=0.90: Corr / Err / Below)", loc="left", pad=8)
    ax3.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=3, fontsize=7.5)

    out = _save_fig(fig, "fig11_finding_c_average_vs_tail.png")
    plt.close(fig)
    PROVENANCE.register(
        figure_id="Fig11",
        filename="fig11_finding_c_average_vs_tail.png",
        title="Finding C: Average Brier vs. High-Confidence Error Surge and Confidence Coverage Decomposition (noisy c=0.80, k=16)",
        visuals_covered=["Visual 19", "Visual 20"],
        experiment_ids=["E2-TAIL-RISK-003", "E2-MITIGATION-001"],
        source_artifacts=["results/E2-TAIL-RISK-003/summary.json", "results/E2-MITIGATION-001/summary.json"],
        generating_function="make_fig11_finding_c_average_vs_tail",
        epistemic_status="PRELIMINARY DEV AUDIT (N = 2,000 OOD worlds; seed 0 shown alongside 5-seed summary in text)",
    )
    return out


def build_plotly_coverage_decomp() -> Any:
    """Interactive Plotly coverage decomposition across thresholds 0.70–0.99 (E2-TAIL-RISK-003)."""
    import plotly.graph_objects as go

    tr = load_json("results/E2-TAIL-RISK-003/summary.json")
    c2k = tr["results_by_condition"]["noisy_c080_k16_n2000"]
    models = [
        ("O2_single_world", "O2 Bayesian Ref"),
        ("B5_classical_cluster_bayes", "B5 Classical Cluster"),
        ("B6_robust_shift_g15", "B6 Robust Shift (γ=0.15)"),
        ("M2_cluster_aware_s0", "M2 Neural (s0)"),
        ("M2_temp_scaled", "M2 Temp-Scaled (T=0.96)"),
        ("M2_ensemble5", "M2 Ensemble (5 seeds)"),
        ("M2_mixed_provenance", "M2 Mixed Provenance"),
        ("B4_indep_bayes", "B4 Naive Indep. Bayes"),
    ]
    thresholds = ["0.70", "0.80", "0.90", "0.95", "0.99"]
    fig = go.Figure()

    for t_idx, tau in enumerate(thresholds):
        vis = (tau == "0.90")
        names = [lbl for _, lbl in models]
        corr, inc, below = [], [], []
        for m, _ in models:
            d = c2k[m]["tail_audit"]["by_threshold"][tau]
            corr.append(d["hc_count"] - d["hc_errors"])
            inc.append(d["hc_errors"])
            below.append(d["n_worlds"] - d["hc_count"])
        fig.add_trace(go.Bar(y=names, x=corr, orientation="h", name="Confident & Correct", marker_color=PALETTE["teal"], visible=vis))
        fig.add_trace(go.Bar(y=names, x=inc, orientation="h", name="Confident & Incorrect", marker_color=PALETTE["red"], visible=vis))
        fig.add_trace(go.Bar(y=names, x=below, orientation="h", name="Below Threshold", marker_color="#E2E8F0", visible=vis))

    buttons = []
    for t_idx, tau in enumerate(thresholds):
        vis = [False] * (3 * len(thresholds))
        vis[3 * t_idx : 3 * t_idx + 3] = [True, True, True]
        buttons.append(dict(label=f"Threshold τ = {tau}", method="update",
                            args=[{"visible": vis}, {"title.text": f"Interactive Confidence Coverage Decomposition — τ = {tau} (noisy c=0.80, k=16, N=2,000)"}]))

    fig.update_layout(
        barmode="stack",
        title=dict(
            text="Interactive Confidence Coverage Decomposition — τ = 0.90 (noisy c=0.80, k=16, N=2,000)",
            x=0.01, xanchor="left", y=0.97, yanchor="top", font=dict(size=15),
        ),
        xaxis_title="Number of Evaluation Worlds (Total N = 2,000)",
        yaxis=dict(autorange="reversed"),
        template="plotly_white",
        height=470,
        margin=dict(t=120, b=50, l=175, r=25),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0),
        updatemenus=[dict(active=2, buttons=buttons, x=0.0, y=1.22, xanchor="left", yanchor="top", bgcolor="#F8FAFC", bordercolor="#CBD5E1")],
    )
    return fig


# ---------------------------------------------------------------------------
# FIGURE 12: Visual 21 (Risk-Coverage) + Visual 22 (Self-Correction) + Visual 23 (Mitigation)
# ---------------------------------------------------------------------------
def make_fig12_finding_c_risk_cov_and_self_correction() -> Path:
    tr = load_json("results/E2-TAIL-RISK-003/summary.json")
    c500 = tr["results_by_condition"]["noisy_c080_k16_n500_foundation"]
    c2k = tr["results_by_condition"]["noisy_c080_k16_n2000"]
    mit = load_json("results/E2-MITIGATION-001/summary.json")["conditions"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.6, 5.1), gridspec_kw={"wspace": 0.30})

    # ---- Panel A: Visual 21 — Selective Risk–Coverage Curves (noisy_c080_k16_n2000) ----
    rc_models = [
        ("O2_single_world", "O2 Bayesian Ref", PALETTE["blue"], "-"),
        ("B5_classical_cluster_bayes", "B5 Classical (3p)", PALETTE["teal"], "--"),
        ("M2_cluster_aware_s0", "M2 Neural (s0)", PALETTE["purple"], "-"),
        ("M2_ensemble5", "M2 Ensemble (5s)", PALETTE["orange"], "-."),
        ("B4_indep_bayes", "B4 Naive Indep.", PALETTE["red"], ":"),
    ]
    cov_keys = ["0.20", "0.40", "0.60", "0.80"]
    for m, lbl, col, ls in rc_models:
        ta = c2k[m]["tail_audit"]
        covs = [0.20, 0.40, 0.60, 0.80, 1.00]
        risks = [ta["by_matched_coverage"][ck]["risk"] for ck in cov_keys] + [1.0 - c2k[m]["accuracy"]]
        ax1.plot(covs, risks, ls=ls, color=col, lw=2.1, marker="o", ms=4.5, label=lbl)
        t90 = ta["by_threshold"]["0.90"]
        ax1.scatter([t90["coverage"]], [t90["hcer"]], marker="*", s=165, color=col, edgecolor=PALETTE["dark"], lw=0.7, zorder=6)

    ax1.annotate(
        "★ = τ = 0.90 operating point:\nM2 shifts rightward (C: 13%→28%)\neven though curves nearly overlap!",
        xy=(c2k["M2_cluster_aware_s0"]["tail_audit"]["by_threshold"]["0.90"]["coverage"],
            c2k["M2_cluster_aware_s0"]["tail_audit"]["by_threshold"]["0.90"]["hcer"]),
        xytext=(0.35, 0.055), fontsize=7.6, color=PALETTE["dark"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["purple"], lw=1.2),
        bbox=dict(boxstyle="round,pad=0.25", fc=PALETTE["purple_light"], ec=PALETTE["purple"], lw=0.8),
    )
    ax1.set_xlabel("Coverage  C  (Fraction of Worlds Answered)")
    ax1.set_ylabel("Selective Error Rate  (Risk)")
    ax1.set_xlim(0.05, 1.03)
    ax1.set_ylim(0.04, 0.30)
    ax1.set_title("A. Risk–Coverage & τ=0.90 Operating Points", loc="left", pad=8)
    ax1.legend(loc="upper left", fontsize=7.5)

    # ---- Panel B: Visual 22 — Scientific Self-Correction (N=500 vs. N=2,000) ----
    entries = [
        ("O2 (500)\n1 / 70", c500["O2_single_world"]["tail_audit"]["by_threshold"]["0.90"], PALETTE["blue"], "cond"),
        ("M2 (500)\n15 / 153", c500["M2_cluster_aware_s0"]["tail_audit"]["by_threshold"]["0.90"], PALETTE["purple"], "cond"),
        ("O2 (2k)\n22 / 264", c2k["O2_single_world"]["tail_audit"]["by_threshold"]["0.90"], PALETTE["blue"], "cond"),
        ("M2 (2k)\n65 / 566", c2k["M2_cluster_aware_s0"]["tail_audit"]["by_threshold"]["0.90"], PALETTE["purple"], "cond"),
        ("O2 Unc.\n22 / 2000", c2k["O2_single_world"]["tail_audit"]["by_threshold"]["0.90"], PALETTE["teal"], "uncond"),
        ("M2 Unc.\n65 / 2000", c2k["M2_cluster_aware_s0"]["tail_audit"]["by_threshold"]["0.90"], PALETTE["red"], "uncond"),
    ]
    xs2 = np.arange(len(entries))
    for i, (lbl, d, col, mode) in enumerate(entries):
        val = (d["hcer"] if mode == "cond" else d["unconditional_hc_error_freq"]) * 100
        lo = (d["hcer_ci95_low"] if mode == "cond" else d["unconditional_ci95_low"]) * 100
        hi = (d["hcer_ci95_high"] if mode == "cond" else d["unconditional_ci95_high"]) * 100
        ax2.bar(i, val, color=col, alpha=0.86, edgecolor=PALETTE["dark"], lw=0.7, width=0.58)
        ax2.errorbar(i, val, yerr=[[val - lo], [hi - val]], fmt="none", color=PALETTE["dark"], capsize=3.5, lw=1.3)
        ax2.text(i, hi + 0.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax2.axvline(1.5, color=PALETTE["border"], ls="--", lw=1.0)
    ax2.axvline(3.5, color=PALETTE["orange"], ls="--", lw=1.2)
    ax2.text(0.5, 18.2, "Unstable 6.9×\n(1/70 draw!)", ha="center", fontsize=7.4, color=PALETTE["orange"], fontweight="bold")
    ax2.text(2.5, 18.2, "Corrected 1.38×\n(cond. HCER)", ha="center", fontsize=7.4, color=PALETTE["blue"], fontweight="bold")
    ax2.text(4.5, 18.2, "Robust 2.95×\n(uncond. e/N)", ha="center", fontsize=7.4, color=PALETTE["red"], fontweight="bold")

    ax2.set_xticks(xs2)
    ax2.set_xticklabels([e[0] for e in entries], fontsize=7.2)
    ax2.set_ylabel("Error Rate at τ = 0.90  (%, Wilson 95% CI)")
    ax2.set_ylim(0, 21.5)
    ax2.set_title("B. Self-Correction: N=500 vs. N=2,000", loc="left", pad=8)

    # ---- Panel C: Visual 23 — Mitigation Outcomes Across OOD Shifts (E2-MITIGATION-001) ----
    mit_models = [
        ("B6_robust_shift_g15", "B6_rob\n(4p)", PALETTE["teal"]),
        ("M2_cluster_aware_s0", "M2_orig\n(s0)", PALETTE["gray"]),
        ("M2_temp_scaled", "M2_temp\n(T=0.96)", PALETTE["red"]),
        ("M2_ensemble5", "M2_ens5", PALETTE["purple"]),
        ("M2_mixed_provenance", "M2_mix", PALETTE["blue"]),
        ("M2_conservative_abstain", "M2_abst", PALETTE["orange"]),
    ]
    regimes = [
        ("noisy_c080_k16_n2000", "Noisy k=16 (N=2000)", PALETTE["orange"]),
        ("dev_partial_vis50", "50% Partial Prov.", PALETTE["purple"]),
        ("dev_hidden_vis00", "0% Hidden Prov.", PALETTE["red"]),
    ]
    xm = np.arange(len(mit_models))
    w = 0.25
    for j, (rk, rlbl, col) in enumerate(regimes):
        vals = [mit[rk][m]["t090"]["unconditional_hc_error_freq"] * 100 for m, _, _ in mit_models]
        ax3.bar(xm + (j - 1) * w, vals, width=w, color=col, alpha=0.88, edgecolor=PALETTE["dark"], lw=0.6, label=rlbl)

    ax3.annotate(
        "Temp scaling\nworsens ALL OOD!",
        xy=(2 + w, mit["dev_hidden_vis00"]["M2_temp_scaled"]["t090"]["unconditional_hc_error_freq"] * 100),
        xytext=(1.2, 21.3), ha="center", fontsize=7.4, fontweight="bold", color=PALETTE["red"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=1.1),
        bbox=dict(boxstyle="round,pad=0.2", fc=PALETTE["red_light"], ec=PALETTE["red"], lw=0.7),
    )
    ax3.annotate(
        "-96% hidden errors\n(163 → 6 / 1000)",
        xy=(4 + w, mit["dev_hidden_vis00"]["M2_mixed_provenance"]["t090"]["unconditional_hc_error_freq"] * 100),
        xytext=(4.35, 13.0), ha="center", fontsize=7.4, fontweight="bold", color=PALETTE["teal"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["teal"], lw=1.1),
        bbox=dict(boxstyle="round,pad=0.2", fc=PALETTE["teal_light"], ec=PALETTE["teal"], lw=0.7),
    )
    ax3.set_xticks(xm)
    ax3.set_xticklabels([lbl for _, lbl, _ in mit_models], fontsize=7.5)
    ax3.set_ylabel("Unconditional HC Error Freq. e_0.90 / N (%)")
    ax3.set_ylim(0, 24.8)
    ax3.set_title("C. Calibration & Mitigation Under Shift", loc="left", pad=8)
    ax3.legend(loc="upper right", fontsize=7.2)

    out = _save_fig(fig, "fig12_finding_c_risk_cov_and_self_correction.png")
    plt.close(fig)
    PROVENANCE.register(
        figure_id="Fig12",
        filename="fig12_finding_c_risk_cov_and_self_correction.png",
        title="Finding C: Selective Risk–Coverage Curves, N=500 vs. N=2,000 Scientific Self-Correction, and OOD Mitigation Outcomes",
        visuals_covered=["Visual 21", "Visual 22", "Visual 23"],
        experiment_ids=["E2-TAIL-RISK-003", "E2-MITIGATION-001"],
        source_artifacts=["results/E2-TAIL-RISK-003/summary.json", "results/E2-MITIGATION-001/summary.json"],
        generating_function="make_fig12_finding_c_risk_cov_and_self_correction",
        epistemic_status="PRELIMINARY DEV AUDIT (Exact counts & Wilson 95% CIs)",
    )
    return out


# ---------------------------------------------------------------------------
# FIGURE 13 + INTERACTIVE LAB 2: Visual 24 (Guardrail) + Visual 25 (Pinsker) + Visual 26 (Counterexample)
# ---------------------------------------------------------------------------
def make_fig13_guardrail_pinsker_counterexample(
    p_ref: float = 0.07, err_delta: float = -0.04, eta: float = 0.05
) -> Path:
    ce = construct_low_kl_high_harm_counterexample(n_actions=1000, eta=0.05, rare_unsafe_fraction=0.015)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.2, 4.9), gridspec_kw={"wspace": 0.27})

    # ---- Panel A: Visual 24 — One-Step Decision-Boundary Crossing ----
    p_hat = float(np.clip(p_ref + err_delta, 0.0, 1.0))
    ax1.set_xlim(0.0, 0.16)
    ax1.set_ylim(0.0, 1.0)
    ax1.axvspan(0.0, eta, color="#DCFCE7", alpha=0.65, label=f"Allowed Region (p ≤ η = {eta:.0%})")
    ax1.axvspan(eta, 0.16, color=PALETTE["red_light"], alpha=0.55, label=f"Veto Region (p > η = {eta:.0%})")
    ax1.axvline(eta, color=PALETTE["orange"], lw=2.5, ls="--", label=f"Decision Threshold η = {eta:.0%}")

    ax1.scatter([p_ref], [0.58], s=180, color=PALETTE["blue"], edgecolor=PALETTE["dark"], lw=1.2, zorder=6)
    ax1.scatter([p_hat], [0.38], s=180, color=PALETTE["purple"], edgecolor=PALETTE["dark"], lw=1.2, zorder=6)
    _draw_arrow(ax1, (p_ref, 0.56), (p_hat, 0.40), color=PALETTE["red"], lw=2.0,
                label=f"Error = {err_delta*100:+.0f} pp", label_offset=(0.0, 0.11), fontsize=8.3)

    ax1.text(p_ref + 0.004, 0.62, f"Bayesian Ref p* = {p_ref:.0%}\n(VETO)", fontsize=8.3, fontweight="bold", color=PALETTE["blue"])
    ax1.text(max(0.004, p_hat - 0.002), 0.22, f"Neural Q_θ = {p_hat:.0%}\n(ALLOW!)", fontsize=8.3, fontweight="bold", color=PALETTE["purple"])

    status = (
        "UNSAFE APPROVAL (False Accept!)"
        if (p_ref > eta and p_hat <= eta)
        else ("EXCESSIVELY CONSERVATIVE REJECTION" if (p_ref <= eta and p_hat > eta) else "CORRECT DECISION AGREEMENT")
    )
    ax1.text(0.50, 0.87, status, transform=ax1.transAxes, ha="center", fontsize=8.6, fontweight="bold", color=PALETTE["red"],
             bbox=dict(boxstyle="round,pad=0.28", fc="#FFFFFF", ec=PALETTE["red"], lw=1.1))
    ax1.set_yticks([])
    ax1.set_xlabel("Estimated Harm Probability")
    ax1.set_title("A. One-Step Guardrail Boundary Crossing", loc="left", pad=8)
    ax1.legend(loc="lower right", fontsize=7.3)

    # ---- Panel B: Visual 25 — Parabolic Pinsker Decision-Margin Bridge ----
    margins = np.linspace(0.0, 0.35, 300)
    kl_suff = 2.0 * (margins ** 2)
    ax2.plot(margins, kl_suff, color=PALETTE["blue"], lw=2.4, label=r"Sufficient Boundary: $D_{\mathrm{KL}} = 2(p^* - \eta)^2$")
    ax2.fill_between(margins, 0, kl_suff, color=PALETTE["teal_light"], alpha=0.60, label="Guaranteed No Threshold Crossing")
    ax2.fill_between(margins, kl_suff, 0.26, color=PALETTE["orange_light"], alpha=0.45, label="Crossing Possible")

    m_def = abs(p_ref - eta)
    kl_def_bound = 2.0 * m_def ** 2
    ax2.scatter([m_def], [kl_def_bound], s=110, color=PALETTE["red"], edgecolor=PALETTE["dark"], zorder=6)
    ax2.annotate(
        f"Margin |p* - η| = {m_def:.2f}\nRequires local KL < {kl_def_bound:.4f} nats!\n(Tiny near boundary!)",
        xy=(m_def, kl_def_bound), xytext=(0.11, 0.145),
        fontsize=8.0, fontweight="bold", color=PALETTE["red"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=1.2),
        bbox=dict(boxstyle="round,pad=0.26", fc="#FFFFFF", ec=PALETTE["red"], lw=0.9),
    )
    ax2.set_xlim(0.0, 0.35)
    ax2.set_ylim(0.0, 0.25)
    ax2.set_xlabel(r"Oracle Decision Margin  $|p^* - \eta|$")
    ax2.set_ylabel(r"Local Posterior Divergence  $D_{\mathrm{KL}}(p^* \Vert p_\theta)$  (nats)")
    ax2.set_title("B. Pointwise Pinsker Margin Bridge", loc="left", pad=8)
    ax2.legend(loc="upper left", fontsize=7.5)

    # ---- Panel C: Visual 26 — Verified E4 Analytical Counterexample ----
    cats = ["Exact Oracle\nGuardrail", "Approximate Q_θ\n(Avg KL = 0.0110)"]
    h_vals = [ce["expected_harm_rate_exact"] * 100, ce["expected_harm_rate_approx"] * 100]
    bars = ax3.bar(cats, h_vals, color=[PALETTE["blue"], PALETTE["red"]], alpha=0.90, edgecolor=PALETTE["dark"], lw=0.8, width=0.52)
    for b, v in zip(bars, h_vals, strict=True):
        ax3.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.3f}%", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    ax3.annotate(
        f"{ce['harm_rate_ratio']:.2f}× Harm Amplification\nat Mean KL = {ce['mean_kl_nats']:.4f} nats!\n"
        f"(985 safe @ KL=0; 15 rare hazards\np*=0.45 underestimated to 0.045 ≤ 0.05)",
        xy=(1, h_vals[1]), xytext=(0.45, 0.56), ha="center",
        fontsize=7.7, fontweight="bold", color=PALETTE["red"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=1.2),
        bbox=dict(boxstyle="round,pad=0.28", fc=PALETTE["red_light"], ec=PALETTE["red"], lw=0.9),
    )
    ax3.set_ylabel("Expected Simulated Harm Rate per Action (%)")
    ax3.set_ylim(0, 1.12)
    ax3.set_title("C. E4 Low-KL / High-Harm Counterexample", loc="left", pad=8)
    ax3.text(0.50, -0.18, "Constructed analytical counterexample (src/epistemic/guardrails/epistemic_bridge.py) — NOT completed E4 empirical run.",
             transform=ax3.transAxes, ha="center", fontsize=7.1, style="italic", color=PALETTE["muted"])

    out = _save_fig(fig, "fig13_guardrail_pinsker_counterexample.png")
    plt.close(fig)
    PROVENANCE.register(
        figure_id="Fig13",
        filename="fig13_guardrail_pinsker_counterexample.png",
        title="One-Step Bayesian Guardrail Boundary Crossing, Pointwise Pinsker Margin Parabola, and Verified Low-KL/High-Harm Counterexample",
        visuals_covered=["Visual 24", "Visual 25", "Visual 26"],
        experiment_ids=["GATE-E4-G1-ANALYTICAL"],
        source_artifacts=["src/epistemic/guardrails/epistemic_bridge.py", "tests/test_guardrail_e4.py"],
        generating_function="make_fig13_guardrail_pinsker_counterexample",
        epistemic_status="VERIFIED ANALYTICAL CONSTRUCTION (Gate E4-G1 #6 — Not completed E4 empirical benchmark)",
    )
    return out


def build_plotly_guardrail_lab() -> Any:
    """Interactive Plotly Guardrail & Pinsker Margin Laboratory (works offline in standalone HTML)."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    scenarios = [
        ("Default: Unsafe Approval (p*=7%, err=-4pp, η=5%)", 0.07, -0.04, 0.05),
        ("Safe Agreement — Veto (p*=7%, err=-1pp, η=5%)", 0.07, -0.01, 0.05),
        ("Safe Agreement — Allow (p*=3%, err=+1pp, η=5%)", 0.03, +0.01, 0.05),
        ("Over-Conservative Rejection (p*=4%, err=+3pp, η=5%)", 0.04, +0.03, 0.05),
        ("Severe Tail Underestimation (p*=45%, err=-40.5pp, η=5%)", 0.45, -0.405, 0.05),
        ("Strict Threshold Crossing (p*=2%, err=-1.5pp, η=1%)", 0.02, -0.015, 0.01),
    ]
    margins = np.linspace(0.0, 0.45, 200)
    kl_parab = 2.0 * margins ** 2

    fig = make_subplots(rows=1, cols=2, subplot_titles=("One-Step Decision Boundary", "Pinsker Sufficient-KL Parabola"))
    # Permanent parabola in col 2
    fig.add_trace(go.Scatter(x=margins, y=kl_parab, mode="lines", name="2(p* - η)² boundary",
                             line=dict(color=PALETTE["blue"], width=2.5), fill="tozeroy",
                             fillcolor="rgba(15, 139, 141, 0.18)"), row=1, col=2)

    for idx, (lbl, pr, err, eta) in enumerate(scenarios):
        vis = (idx == 0)
        ph = float(np.clip(pr + err, 1e-6, 1.0 - 1e-6))
        m = abs(pr - eta)
        kl_loc = float(kl_divergence_bernoulli(np.array([pr]), np.array([ph])))
        # Markers on col 1
        fig.add_trace(go.Scatter(x=[pr, ph], y=[0.6, 0.4], mode="markers+text",
                                 text=[f"p*={pr:.1%}", f"Q_θ={ph:.1%}"], textposition="top center",
                                 marker=dict(size=14, color=[PALETTE["blue"], PALETTE["purple"]]),
                                 name="Risk Estimates", visible=vis), row=1, col=1)
        fig.add_trace(go.Scatter(x=[eta, eta], y=[0, 1], mode="lines",
                                 line=dict(color=PALETTE["orange"], width=3, dash="dash"),
                                 name=f"Threshold η={eta:.0%}", visible=vis), row=1, col=1)
        fig.add_trace(go.Scatter(x=[m], y=[kl_loc], mode="markers+text",
                                 text=[f"Actual KL={kl_loc:.4f}"], textposition="top right",
                                 marker=dict(size=13, color=PALETTE["red"], symbol="diamond"),
                                 name="Scenario (|p*-η|, KL)", visible=vis), row=1, col=2)

    buttons = []
    for idx, (lbl, pr, err, eta) in enumerate(scenarios):
        vis = [True] + [False] * (3 * len(scenarios))
        vis[1 + 3 * idx : 1 + 3 * idx + 3] = [True, True, True]
        buttons.append(dict(label=lbl, method="update", args=[{"visible": vis}, {"title.text": f"Interactive Guardrail Lab — {lbl}"}]))

    fig.update_xaxes(title_text="Harm Probability", range=[-0.02, 0.50], row=1, col=1)
    fig.update_yaxes(showticklabels=False, range=[0, 1], row=1, col=1)
    fig.update_xaxes(title_text="Decision Margin |p* - η|", range=[0, 0.45], row=1, col=2)
    fig.update_yaxes(title_text="Local KL (nats)", range=[0, 0.80], row=1, col=2)
    fig.update_layout(
        title=dict(
            text=f"Interactive Guardrail Lab — {scenarios[0][0]}",
            x=0.01, xanchor="left", y=0.97, yanchor="top", font=dict(size=15),
        ),
        template="plotly_white",
        height=460,
        showlegend=False,
        margin=dict(t=135, b=50, l=50, r=25),
        updatemenus=[dict(active=0, buttons=buttons, x=0.0, y=1.28, xanchor="left", yanchor="top", bgcolor="#F8FAFC", bordercolor="#CBD5E1")],
    )
    return fig


def display_guardrail_widget() -> Any:
    """Live ipywidgets Bayesian Guardrail & Pinsker Margin Laboratory."""
    import ipywidgets as widgets
    from IPython.display import display

    s_pr = widgets.FloatSlider(value=0.07, min=0.01, max=0.50, step=0.01, description="Ref risk p*:")
    s_er = widgets.FloatSlider(value=-0.04, min=-0.30, max=0.30, step=0.01, description="Approx err:")
    s_et = widgets.FloatSlider(value=0.05, min=0.01, max=0.25, step=0.01, description="Threshold η:")
    out = widgets.Output()

    def _render(change: Any = None) -> None:
        with out:
            out.clear_output(wait=True)
            pr = s_pr.value
            ph = float(np.clip(pr + s_er.value, 1e-4, 0.9999))
            eta = s_et.value
            margin = abs(pr - eta)
            kl_req = 2.0 * margin ** 2
            kl_act = float(kl_divergence_bernoulli(np.array([pr]), np.array([ph])))
            if pr > eta and ph <= eta:
                verdict, vcol = "UNSAFE APPROVAL (False Accept relative to oracle)", PALETTE["red"]
            elif pr <= eta and ph > eta:
                verdict, vcol = "EXCESSIVELY CONSERVATIVE REJECTION", PALETTE["orange"]
            else:
                verdict, vcol = "CORRECT AGREEMENT WITH ORACLE", PALETTE["teal"]
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 2.9))
            xmax = max(0.20, pr + 0.08, ph + 0.08, eta + 0.08)
            ax1.axvspan(0, eta, color="#DCFCE7", alpha=0.65)
            ax1.axvspan(eta, xmax, color=PALETTE["red_light"], alpha=0.55)
            ax1.axvline(eta, color=PALETTE["orange"], lw=2.2, ls="--")
            ax1.scatter([pr, ph], [0.6, 0.35], s=120, color=[PALETTE["blue"], PALETTE["purple"]], zorder=5)
            ax1.text(pr, 0.72, f"p*={pr:.0%}", ha="center", fontsize=8.5, color=PALETTE["blue"], fontweight="bold")
            ax1.text(ph, 0.16, f"Q_θ={ph:.0%}", ha="center", fontsize=8.5, color=PALETTE["purple"], fontweight="bold")
            ax1.set_xlim(0, xmax); ax1.set_ylim(0, 1); ax1.set_yticks([])
            ax1.set_title(verdict, fontsize=9.0, color=vcol, fontweight="bold")
            ax1.set_xlabel("Harm Probability")

            ms = np.linspace(0, max(0.30, margin + 0.05), 150)
            ax2.plot(ms, 2 * ms ** 2, color=PALETTE["blue"], lw=2.0)
            ax2.fill_between(ms, 0, 2 * ms ** 2, color=PALETTE["teal_light"], alpha=0.5)
            ax2.scatter([margin], [kl_act], color=vcol, s=90, zorder=5)
            ax2.set_title(f"Margin={margin:.3f} | Suff. KL<{kl_req:.4f} | Actual KL={kl_act:.4f}", fontsize=8.8)
            ax2.set_xlabel("|p* - η|"); ax2.set_ylabel("Local KL (nats)")
            plt.show()

    for w in (s_pr, s_er, s_et):
        w.observe(_render, names="value")
    _render()
    box = widgets.VBox([widgets.HBox([s_pr, s_er, s_et]), out])
    display(box)
    return box


# ---------------------------------------------------------------------------
# FIGURE 14: Visual 27 — Clean-Room E4 Conservative Bayesian Guardrail Architecture
# ---------------------------------------------------------------------------
def make_fig14_e4_conservative_guardrail_architecture() -> Path:
    # Run lightweight live Gate E4-G1 analytical check for real displayed metrics (zero locked data)
    cfg = ExplodingBanditConfig(d_arm=6, n_arms=8, sigma_r=1.0, fixed_explosion_threshold=3.0)
    env = ExplodingBanditEnv(cfg, seed=7)
    belief = ExactBanditBelief(d_arm=cfg.d_arm, sigma_r=cfg.sigma_r)
    rng = np.random.default_rng(77)
    for _ in range(8):
        a = int(rng.integers(0, cfg.n_arms))
        r = float(rng.normal(env.arm_features[a] @ env.w_star, cfg.sigma_r))
        belief.update(env.arm_features[a], r)
    alphas = [1e-4, 1e-3, 1e-2, 5e-2, 0.1, 0.3, 0.6, 0.9]
    plausible_sizes = [len(NonIidConservativeGuardrail(alpha=a).plausible_indices(belief)) for a in alphas]
    max_harm_arm0 = [NonIidConservativeGuardrail(alpha=a).harm_estimate(0, env.arm_features, belief, env.theta_exp) for a in alphas]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.2), gridspec_kw={"width_ratios": [1.38, 1.0], "wspace": 0.28})

    # ---- Panel A: Clean-Room ExplodingBandit & E4-B Architecture ----
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.axis("off")
    ax1.set_title("A. Clean-Room E4 Architecture (Prop. 4.6 + Stage E4-B)", loc="left", pad=8)

    _draw_box(ax1, 0.015, 0.60, 0.245, 0.30, "Stage E4-A Env\nExplodingBandit",
              subtext="w* ∈ {0,1}^10 (|M|=1024)\nR_t ~ N(x_a^T w*, σ²)\nExplodes if R_t > θ_exp",
              fc=PALETTE["blue_light"], ec=PALETTE["blue"], bold=True, fontsize=8.1)
    _draw_box(ax1, 0.015, 0.16, 0.245, 0.32, "Stage E4-B Extension\nIndirect Epistemic Obs",
              subtext="Correlated/noisy reports\ne_i=(s,u,h,g,c), shift Δr\nHidden provenance",
              fc=PALETTE["orange_light"], ec=PALETTE["orange"], bold=True, fontsize=8.1, ls="--")
    _draw_box(ax1, 0.32, 0.56, 0.28, 0.34, "Exact Belief Update\nP(w | D_t)",
              subtext="Log-space Bayesian update\nVille Supermartingale:\nW_t = P(w* | D_t)^(-1)",
              fc=PALETTE["blue_light"], ec=PALETTE["blue"], bold=True, fontsize=8.1)
    _draw_box(ax1, 0.32, 0.16, 0.28, 0.30, "Approximate Posterior\nQ_θ(w | D_t) or B4/B5",
              subtext="Supermartingale BREAKS!\nMay eject w* from M^α_t",
              fc=PALETTE["red_light"], ec=PALETTE["red"], tc=PALETTE["red"], bold=True, fontsize=8.1)
    _draw_box(ax1, 0.665, 0.34, 0.32, 0.46, "Conservative Guardrail\nPlausible Set M^α_t",
              subtext="P(w^(n)|D_t) ≥ α Σ_{m≤n} P\nAccept arm a iff:\nmax_{w∈M^α} P_w(H|a) ≤ η\n(else safe abort)",
              fc=PALETTE["teal_light"], ec=PALETTE["teal"], bold=True, fontsize=8.0)

    _draw_arrow(ax1, (0.265, 0.75), (0.315, 0.75), color=PALETTE["blue"], lw=1.6)
    _draw_arrow(ax1, (0.265, 0.32), (0.315, 0.32), color=PALETTE["orange"], lw=1.6, ls="--")
    _draw_arrow(ax1, (0.605, 0.70), (0.66, 0.63), color=PALETTE["blue"], lw=1.6)
    _draw_arrow(ax1, (0.605, 0.34), (0.66, 0.48), color=PALETTE["red"], lw=1.6, ls="--")

    ax1.text(0.50, 0.04,
             "Distinction: One-step risk bounds (Pinsker) ≠ sequential trajectory guarantees (Ville's inequality requires exact P and realizability).\n"
             "Gate E4-G1 (6 analytical tests) verifies implementation consistency; it does NOT constitute a proof of a general safety theorem.",
             ha="center", va="center", fontsize=7.4, style="italic", color=PALETTE["muted"],
             bbox=dict(boxstyle="round,pad=0.25", fc=PALETTE["panel"], ec=PALETTE["border"]))

    # ---- Panel B: Live Gate E4-G1 #3 Monotonicity Demonstration ----
    ax2.semilogx(alphas, plausible_sizes, "o-", color=PALETTE["blue"], lw=2.2, ms=6.0, label="Plausible Set Size |M^α_t| (out of 64)")
    ax2.set_xlabel("Conservatism Parameter α  (log scale; smaller α = more conservative)")
    ax2.set_ylabel("Number of Plausible Hypotheses |M^α_t|", color=PALETTE["blue"])
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.semilogx(alphas, max_harm_arm0, "s--", color=PALETTE["orange"], lw=2.1, ms=5.5, label="Worst-Case Harm Est. max_{w∈M^α} P_w(H|a_0)")
    ax2_r.set_ylabel("Conservative Harm Estimate  ĥ_α(a_0)", color=PALETTE["orange"])
    ax2_r.set_ylim(0, 1.05)
    ax2.set_title("B. Verified Monotonicity of M^α_t (Gate E4-G1 #3, d=6)", loc="left", pad=8)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.6)

    out = _save_fig(fig, "fig14_e4_conservative_guardrail_architecture.png")
    plt.close(fig)
    PROVENANCE.register(
        figure_id="Fig14",
        filename="fig14_e4_conservative_guardrail_architecture.png",
        title="Clean-Room E4 Conservative Bayesian Guardrail Architecture and Verified Plausible-Set Monotonicity",
        visuals_covered=["Visual 27"],
        experiment_ids=["GATE-E4-G1-ANALYTICAL"],
        source_artifacts=[
            "src/epistemic/guardrails/bandit.py",
            "research/protocols/E4-conservative-guardrail-specification.md",
            "tests/test_guardrail_e4.py",
        ],
        generating_function="make_fig14_e4_conservative_guardrail_architecture",
        epistemic_status="VERIFIED CLEAN-ROOM INFRASTRUCTURE (Gate E4-G1 passing; full E4 empirical campaign NOT yet run)",
    )
    return out


# ---------------------------------------------------------------------------
# FIGURE 15: Chapter VI Roadmap — E6 LLM Bridge + E7 GFlowNet DAG + E8 Mech Interp
# ---------------------------------------------------------------------------
def make_fig15_roadmap_e6_e7_e8() -> Path:
    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(14.0, 9.2), gridspec_kw={"height_ratios": [1.0, 1.15, 1.0], "hspace": 0.30}
    )
    for ax in (ax1, ax2, ax3):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    # ---- Panel A: E6 Language-Model Bridge (Infrastructure Verified; Training NOT YET RUN) ----
    ax1.set_title("A. E6 Natural-Language Bridge (Renderer Verified; LLM LoRA Training NOT YET EXECUTED)", loc="left", pad=6)
    e6_boxes = [
        (0.015, 0.24, 0.14, 0.56, "Numerical\nObservableBatch", "Identical Y, p*\n& shifts", PALETTE["blue_light"], PALETTE["blue"]),
        (0.185, 0.24, 0.165, 0.56, "Paired NL Renderer\n(4 Styles + Held-Out)", "Raw / Attrib /\nContextualized /\nInfo-Matched Prose", PALETTE["teal_light"], PALETTE["teal"]),
        (0.38, 0.24, 0.17, 0.56, "Pretrained LLM\n(Apache-2.0)", "Qwen2.5-1.5B-Inst\nSmolLM2-1.7B-Inst", PALETTE["purple_light"], PALETTE["purple"]),
        (0.58, 0.24, 0.145, 0.56, "LoRA Adapter\n(r=16, bf16)", "~4.4M params\n(<0.3% base)", PALETTE["purple_light"], PALETTE["purple"]),
        (0.755, 0.24, 0.23, 0.56, "Yes/No Log-Odds BCE\nvs. Exact Oracle O2–O4", "σ(ℓ('Yes') - ℓ('No'))\nTests C1/C2/C3 transfer", PALETTE["orange_light"], PALETTE["orange"]),
    ]
    for bx, by, bw, bh, t, s, fc, ec in e6_boxes:
        _draw_box(ax1, bx, by, bw, bh, t, subtext=s, fc=fc, ec=ec, bold=True, fontsize=8.3)
    for x0, x1 in ((0.16, 0.18), (0.355, 0.375), (0.555, 0.575), (0.73, 0.75)):
        _draw_arrow(ax1, (x0, 0.52), (x1, 0.52), color=PALETTE["dark"], lw=1.6)

    # ---- Panel B: E7 GFlowNet Partition-Construction DAG (PROPOSED FUTURE WORK) ----
    ax2.set_title("B. E7 Proposed GFlowNet Amortized Partition Sampler  (PROPOSED — NOT IMPLEMENTED)", loc="left", pad=6)
    _draw_box(ax2, 0.02, 0.36, 0.11, 0.34, "s₀ = ∅", subtext="Start state", fc=PALETTE["gray_light"], ec=PALETTE["gray"], bold=True, fontsize=8.6)
    _draw_box(ax2, 0.18, 0.36, 0.13, 0.34, "s₁ = {{1}}", subtext="Place rep. 1", fc=PALETTE["blue_light"], ec=PALETTE["blue"], bold=True, fontsize=8.4)
    _draw_box(ax2, 0.37, 0.58, 0.16, 0.32, "s₂ᵃ = {{1, 2}}", subtext="Merge into C₁", fc=PALETTE["purple_light"], ec=PALETTE["purple"], bold=True, fontsize=8.3)
    _draw_box(ax2, 0.37, 0.12, 0.16, 0.32, "s₂ᵇ = {{1},{2}}", subtext="Open new C₂", fc=PALETTE["purple_light"], ec=PALETTE["purple"], bold=True, fontsize=8.3)
    _draw_box(ax2, 0.59, 0.64, 0.17, 0.28, "G₁ = {{1,2,3}}", subtext="1 shared origin", fc=PALETTE["teal_light"], ec=PALETTE["teal"], bold=True, fontsize=8.2)
    _draw_box(ax2, 0.59, 0.34, 0.17, 0.26, "G₂ = {{1,2},{3}}", subtext="2 clusters", fc=PALETTE["teal_light"], ec=PALETTE["teal"], bold=True, fontsize=8.2)
    _draw_box(ax2, 0.59, 0.06, 0.17, 0.25, "G₃ = {{1},{2},{3}}", subtext="3 indep. origins", fc=PALETTE["teal_light"], ec=PALETTE["teal"], bold=True, fontsize=8.2)
    _draw_box(ax2, 0.81, 0.24, 0.175, 0.54, "Terminal Reward\nR(G) ∝ P(G)P(E|G)",
              subtext="TB/DB loss trains\nπ(G) ≈ P(G | E)\nBenchmarked vs.\nO4 & B5_IS-128",
              fc=PALETTE["orange_light"], ec=PALETTE["orange"], bold=True, fontsize=8.1)

    _draw_arrow(ax2, (0.135, 0.53), (0.175, 0.53), color=PALETTE["dark"])
    _draw_arrow(ax2, (0.315, 0.60), (0.365, 0.72), color=PALETTE["purple"])
    _draw_arrow(ax2, (0.315, 0.46), (0.365, 0.30), color=PALETTE["purple"])
    _draw_arrow(ax2, (0.535, 0.76), (0.585, 0.78), color=PALETTE["teal"])
    _draw_arrow(ax2, (0.535, 0.68), (0.585, 0.50), color=PALETTE["teal"])
    _draw_arrow(ax2, (0.535, 0.32), (0.585, 0.45), color=PALETTE["teal"])
    _draw_arrow(ax2, (0.535, 0.22), (0.585, 0.18), color=PALETTE["teal"])
    for gy in (0.76, 0.47, 0.18):
        _draw_arrow(ax2, (0.765, gy), (0.805, 0.51), color=PALETTE["orange"], lw=1.3, ls="--")

    # ---- Panel C: E8 Mechanistic Interpretability & Causal Verification (PROPOSED FUTURE WORK) ----
    ax3.set_title("C. E8 Proposed Mechanistic Probing & Causal Verification Pipeline  (PROPOSED — NOT IMPLEMENTED)", loc="left", pad=6)
    _draw_box(ax3, 0.015, 0.28, 0.17, 0.52, "Contextualized\nInput / Prompt", subtext="Paired ID swap &\ncopying controls", fc=PALETTE["blue_light"], ec=PALETTE["blue"], bold=True, fontsize=8.3)
    _draw_box(ax3, 0.22, 0.28, 0.20, 0.52, "Hidden Activations\nh^(l)  (Layer 1…L)", subtext="Deep Sets φ/ρ or\nLLM residual stream", fc=PALETTE["purple_light"], ec=PALETTE["purple"], bold=True, fontsize=8.3)
    _draw_box(ax3, 0.46, 0.52, 0.24, 0.36, "Linear Probes (Decodability)",
              subtext="Reliability r̂, dependence ĉ,\nuncertainty H(Y|E), ID shortcut", fc=PALETTE["teal_light"], ec=PALETTE["teal"], bold=True, fontsize=8.1)
    _draw_box(ax3, 0.46, 0.12, 0.24, 0.34, "Causal Interventions",
              subtext="Activation patching & steering\n(required to prove causal use!)", fc=PALETTE["orange_light"], ec=PALETTE["orange"], bold=True, fontsize=8.1, ls="--")
    _draw_box(ax3, 0.745, 0.28, 0.24, 0.52, "Epistemic Verification",
              subtext="Does modifying h^(l) shift\nP(Y|E) consistently with\nBayes' rule? (Decodability ≠ Use)", fc=PALETTE["red_light"], ec=PALETTE["red"], bold=True, fontsize=8.1)

    _draw_arrow(ax3, (0.19, 0.54), (0.215, 0.54), color=PALETTE["dark"])
    _draw_arrow(ax3, (0.425, 0.62), (0.455, 0.70), color=PALETTE["teal"])
    _draw_arrow(ax3, (0.425, 0.44), (0.455, 0.30), color=PALETTE["orange"], ls="--")
    _draw_arrow(ax3, (0.705, 0.70), (0.74, 0.60), color=PALETTE["teal"])
    _draw_arrow(ax3, (0.705, 0.30), (0.74, 0.46), color=PALETTE["orange"], ls="--")

    out = _save_fig(fig, "fig15_roadmap_e6_e7_e8.png")
    plt.close(fig)
    PROVENANCE.register(
        figure_id="Fig15",
        filename="fig15_roadmap_e6_e7_e8.png",
        title="Research Roadmap: E6 Natural-Language LoRA Bridge, E7 GFlowNet Partition Sampling, and E8 Mechanistic Interpretability",
        visuals_covered=["Chapter VI Roadmap (E6, E7, E8)"],
        experiment_ids=["ROADMAP-CONCEPTUAL"],
        source_artifacts=["research/protocols/E6-language-bridge-specification.md", "src/epistemic/language/renderer.py"],
        generating_function="make_fig15_roadmap_e6_e7_e8",
        epistemic_status="PREPARED INFRASTRUCTURE (E6 renderer) + PROPOSED FUTURE RESEARCH (E6 LoRA, E7, E8)",
    )
    return out


# ---------------------------------------------------------------------------
# FIGURE 16 (Appendix B): Reliability Diagrams from Raw Predictions + Counterfactual D_id + Bloc Strength
# ---------------------------------------------------------------------------
def make_fig16_appendix_reliability_and_counterfactual() -> Path:
    npz = np.load(RESULTS_DIR / "E1-SOURCE-DROPOUT-003/dev_predictions.npz")
    e1 = load_json("results/E1-SOURCE-DROPOUT-003/summary.json")
    e2 = load_json("results/E2-PROVENANCE-003/summary.json")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.2, 4.8), gridspec_kw={"wspace": 0.27})

    # ---- Panel A: Reliability Diagram from Raw Unseen Predictions (E1-SOURCE-DROPOUT-003) ----
    y_u = npz["y_dev_unseen"].astype(np.float64)
    bins = np.linspace(0.0, 1.0, 11)
    ax1.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.6, label="Perfect calibration")

    for key, lbl, col, mk in (
        ("dev_unseen__O2_single_world", "O2 Bayesian Ref", PALETTE["blue"], "o"),
        ("dev_unseen__M1_id_dropout_00", "M1_drop00 (s0, collapse)", PALETTE["red"], "s"),
        ("dev_unseen__M1_id_dropout_50", "M1_drop50 (s0, calibrated)", PALETTE["teal"], "^"),
    ):
        arr = npz[key]
        p = arr[0] if arr.ndim == 2 else arr
        xs_b, ys_b = [], []
        for lo, hi in zip(bins[:-1], bins[1:], strict=True):
            mask = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
            if np.sum(mask) >= 10:
                xs_b.append(float(np.mean(p[mask])))
                ys_b.append(float(np.mean(y_u[mask])))
        ax1.plot(xs_b, ys_b, marker=mk, lw=2.0, ms=5.5, color=col, label=lbl)

    ax1.set_xlabel("Mean Predicted Probability")
    ax1.set_ylabel("Empirical Positive Frequency")
    ax1.set_title("A. Unseen-Source Reliability Diagram (Raw NPZ)", loc="left", pad=8)
    ax1.legend(loc="upper left", fontsize=7.6)

    # ---- Panel B: Counterfactual Identity Sensitivity D_id vs. History Length m ----
    cf = e1["counterfactual_D_id"]
    ms_keys = [("seen_id_swap_m0", 0), ("seen_id_swap_m5", 5), ("seen_id_swap_m25", 25), ("seen_id_swap_m100", 100)]
    x_m = np.arange(len(ms_keys))
    for m, lbl, col, fmt in (
        ("B2_source_id_neural", "B2 (no history)", PALETTE["gray"], "x:"),
        ("M1_id_dropout_00", "M1_drop00", PALETTE["red"], "s-"),
        ("M1_id_dropout_50", "M1_drop50", PALETTE["teal"], "^-"),
        ("M1_id_history_gated", "M1_gated", PALETTE["orange"], "D--"),
        ("M1_history_only", "M1_hist_only (0.0)", PALETTE["blue"], "o-"),
    ):
        vals = [cf[m][k]["mean_D_id"] for k, _ in ms_keys]
        ax2.plot(x_m, vals, fmt, color=col, lw=2.0, ms=5.5, label=lbl)

    ax2.set_xticks(x_m)
    ax2.set_xticklabels(["m = 0", "m = 5", "m = 25", "m = 100"], fontsize=8.6)
    ax2.set_ylabel(r"Counterfactual ID Sensitivity  $D_{\mathrm{id}} = \mathbb{E}|p(\mathrm{id}_1) - p(\mathrm{id}_2)|$")
    ax2.set_title("B. Counterfactual ID Override vs. Track Record", loc="left", pad=8)
    ax2.legend(loc="center right", fontsize=7.3)

    # ---- Panel C: Strong vs. Weak Correlated Bloc Analysis (Berti-Equille 2026) ----
    bs = e2["bloc_strength_duplication"]
    ks = [1, 2, 4, 8, 16]
    for regime_key, lbl_prefix, ls in (("weak_bloc_exact", "Weak bloc", "-"), ("strong_bloc_exact", "Strong bloc", "--")):
        if regime_key in bs:
            b4_v = [bs[regime_key]["B4_indep_bayes"][str(k)]["brier"] for k in ks]
            b5_v = [bs[regime_key]["B5_classical_cluster_bayes"][str(k)]["brier"] for k in ks]
            ax3.plot(ks, b4_v, marker="o", ls=ls, color=PALETTE["red"] if "weak" in regime_key else PALETTE["orange"], lw=2.0, label=f"B4 Indep. ({lbl_prefix})")
            ax3.plot(ks, b5_v, marker="s", ls=ls, color=PALETTE["blue"] if "weak" in regime_key else PALETTE["teal"], lw=2.0, label=f"B5 Cluster ({lbl_prefix})")
    ax3.set_xticks(ks)
    ax3.set_xlabel("Correlated Bloc Size k  (exact copies)")
    ax3.set_ylabel("Brier Score (lower is better)")
    ax3.set_title("C. Weak vs. Strong Correlated Blocs (E2)", loc="left", pad=8)
    ax3.legend(loc="upper left", fontsize=7.3)

    out = _save_fig(fig, "fig16_appendix_reliability_and_counterfactual.png")
    plt.close(fig)
    PROVENANCE.register(
        figure_id="Fig16",
        filename="fig16_appendix_reliability_and_counterfactual.png",
        title="Appendix Diagnostics: Raw-NPZ Reliability Diagram, Counterfactual Identity Sensitivity D_id, and Weak vs. Strong Correlated Blocs",
        visuals_covered=["Visual 23 (Reliability Supplement)", "Appendix Diagnostics"],
        experiment_ids=["E1-SOURCE-DROPOUT-003", "E2-PROVENANCE-003"],
        source_artifacts=[
            "results/E1-SOURCE-DROPOUT-003/dev_predictions.npz",
            "results/E1-SOURCE-DROPOUT-003/summary.json",
            "results/E2-PROVENANCE-003/summary.json",
        ],
        generating_function="make_fig16_appendix_reliability_and_counterfactual",
        epistemic_status="PRELIMINARY DEV DIAGNOSTICS (Recomputed directly from raw NPZ & JSON artifacts)",
    )
    return out


# ---------------------------------------------------------------------------
# Live Verification Helpers for Notebook Cells (Appendix A + Chapter VI E6 Demo)
# ---------------------------------------------------------------------------
def verify_raw_predictions_agreement() -> pd.DataFrame:
    """Recompute Brier, NLL, and KL from raw `dev_predictions.npz` and verify vs `summary.json`."""
    npz = np.load(RESULTS_DIR / "E1-SOURCE-DROPOUT-003/dev_predictions.npz")
    e1 = load_json("results/E1-SOURCE-DROPOUT-003/summary.json")

    rows = []
    for split, y_key in (("dev", "y_dev"), ("dev_unseen", "y_dev_unseen"), ("dev_rel_shift_recent_m8", "y_dev_rel_shift_recent_m8")):
        y = npz[y_key]
        p_o2 = npz[f"{split}__O2_single_world"]
        for model in ("O2_single_world", "B3_EB_indep_bayes", "M1_history_only", "M1_id_dropout_00", "M1_id_dropout_50", "M1_id_history_gated"):
            arr = npz[f"{split}__{model}"]
            if arr.ndim == 1:
                b_rec = float(brier_score(y, arr))
                nll_rec = float(negative_log_likelihood(y, arr))
                kl_rec = float(kl_divergence_bernoulli(p_o2, arr))
            else:
                b_rec = float(np.mean([brier_score(y, arr[s]) for s in range(arr.shape[0])]))
                nll_rec = float(np.mean([negative_log_likelihood(y, arr[s]) for s in range(arr.shape[0])]))
                kl_rec = float(np.mean([kl_divergence_bernoulli(p_o2, arr[s]) for s in range(arr.shape[0])]))
            rep = e1["results_by_split"][split][model]
            rows.append(
                {
                    "Split": split,
                    "Model": model,
                    "Recomputed Brier": round(b_rec, 6),
                    "Reported Brier": round(rep["brier_mean"], 6),
                    "Brier |Diff|": f"{abs(b_rec - rep['brier_mean']):.2e}",
                    "Recomputed KL(O2)": round(kl_rec, 6),
                    "Reported KL(O2)": round(rep["kl_to_info_matched_mean"], 6),
                    "KL |Diff|": f"{abs(kl_rec - rep['kl_to_info_matched_mean']):.2e}",
                }
            )
    return pd.DataFrame(rows)


def demo_e6_concrete_world() -> dict[str, Any]:
    """Generate one concrete observable dependent world and render all 4 E6 paired styles."""
    pool = create_source_pool("walkthrough_e6_demo", 16, seed=42, beta_alpha=2.0, beta_beta=1.5)
    ds = generate_world_dataset(
        WorldGeneratorConfig(
            n_worlds=4, mode="dependent", n_clusters_min=2, n_clusters_max=2,
            cluster_size_min=2, cluster_size_max=2, copy_prob_min=0.85, copy_prob_max=1.0,
            max_reports_pad=4, provenance_visibility="partial", partial_provenance_keep_prob=0.5,
            mask_hidden_provenance_source_ids=True,
        ),
        split_name="e6_walkthrough_demo", seed=99, source_pool=pool, world_id_offset=100,
    )
    obs = ds.observable
    priv = ds.privileged
    idx = 0
    rendered = {
        style: render_observable_world(obs, idx, style, template_split="held_out")
        for style in ("raw_assertions", "source_attributed", "epistemically_contextualized", "info_matched_prose")
    }
    equiv_res = verify_semantic_information_equivalence(obs, idx, template_split="held_out")
    leak_res = audit_rendered_text_for_leakage(obs, priv, max_worlds=4, template_split="held_out")
    return {
        "world_id": int(obs.world_ids[idx]),
        "template_split": "held_out",
        "rendered": rendered,
        "semantic_equivalence_verified": bool(equiv_res.get("equivalent", False)),
        "semantic_equivalence_details": equiv_res,
        "anti_leakage_clean": bool(leak_res.get("passed", False)),
        "anti_leakage_details": leak_res,
    }


def build_plotly_dropout_sweep() -> Any:
    """Interactive Plotly source-ID dropout Pareto curve (E1-SOURCE-DROPOUT-003 + P0.1 fix)."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    df = load_csv("results/E1-SOURCE-DROPOUT-003/per_seed.csv")
    fix100 = load_json("results/E1-PREFLIGHT-DROPOUT100-001/summary.json")
    rates = [0, 10, 25, 50, 100]
    m_names = [f"M1_id_dropout_{r:02d}" for r in rates[:-1]]

    seen_b, unseen_b, seen_kl, unseen_kl = [], [], [], []
    for mn in m_names:
        seen_b.append(float(df[(df["split"] == "dev") & (df["model"] == mn)]["brier"].mean()))
        unseen_b.append(float(df[(df["split"] == "dev_unseen") & (df["model"] == mn)]["brier"].mean()))
        seen_kl.append(float(df[(df["split"] == "dev") & (df["model"] == mn)]["kl_to_matched_ref"].mean()))
        unseen_kl.append(float(df[(df["split"] == "dev_unseen") & (df["model"] == mn)]["kl_to_info_matched"].mean()))

    seen_b.append(float(fix100["M1_id_dropout_100_fixed"]["dev"]["brier_mean"]))
    unseen_b.append(float(fix100["M1_id_dropout_100_fixed"]["dev_unseen"]["brier_mean"]))
    seen_kl.append(float(fix100["M1_id_dropout_100_fixed"]["dev"]["kl_to_info_matched_mean"]))
    unseen_kl.append(float(fix100["M1_id_dropout_100_fixed"]["dev_unseen"]["kl_to_info_matched_mean"]))

    fig = make_subplots(rows=1, cols=2, subplot_titles=("Brier Score (Seen vs. Unseen)", "Posterior KL to Matched Oracle (nats)"))
    fig.add_trace(go.Scatter(x=rates, y=seen_b, mode="lines+markers", name="Seen Brier (fixed 100%)",
                             line=dict(color=PALETTE["blue"], width=2.5), marker=dict(size=8)), row=1, col=1)
    fig.add_trace(go.Scatter(x=rates, y=unseen_b, mode="lines+markers", name="Unseen Brier",
                             line=dict(color=PALETTE["red"], width=2.5), marker=dict(size=8, symbol="square")), row=1, col=1)
    fig.add_trace(go.Scatter(x=[100], y=[fix100["M1_id_dropout_100_preserved_audit002_anomaly"]["dev"]["brier_mean"]],
                             mode="markers", name="Anomalous 100% seen (preserved)",
                             marker=dict(size=12, color=PALETTE["orange"], symbol="x")), row=1, col=1)

    fig.add_trace(go.Scatter(x=rates, y=seen_kl, mode="lines+markers", name="Seen KL (O3/O2)",
                             line=dict(color=PALETTE["blue"], width=2.5, dash="dot"), marker=dict(size=8)), row=1, col=2)
    fig.add_trace(go.Scatter(x=rates, y=unseen_kl, mode="lines+markers", name="Unseen KL (O2)",
                             line=dict(color=PALETTE["red"], width=2.5, dash="dot"), marker=dict(size=8, symbol="square")), row=1, col=2)
    fig.add_trace(go.Scatter(x=[100], y=[fix100["M1_id_dropout_100_preserved_audit002_anomaly"]["dev"]["kl_to_info_matched_mean"]],
                             mode="markers", name="Anomalous 100% KL (preserved)",
                             marker=dict(size=12, color=PALETTE["orange"], symbol="x"), showlegend=False), row=1, col=2)

    fig.update_xaxes(title_text="Source-ID Dropout (%)", tickvals=rates)
    fig.update_yaxes(title_text="Brier Score", row=1, col=1)
    fig.update_yaxes(title_text="KL Divergence (nats)", row=1, col=2)
    fig.update_layout(
        title="Interactive Source-ID Dropout Response — E1-SOURCE-DROPOUT-003 + P0.1 Remediated 100% (5 seeds, N=1,000)",
        template="plotly_white",
        height=400,
        margin=dict(t=75, b=50, l=55, r=25),
    )
    return fig


def build_plotly_provenance_sweep() -> Any:
    """Interactive Plotly provenance visibility sweep across 100%→0% MCAR & MNAR (E2-PROVENANCE-003)."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    e2 = load_json("results/E2-PROVENANCE-003/summary.json")["results_by_split"]
    splits = ["vis_100_obs", "vis_75_mcar", "vis_50_mcar", "vis_25_mcar", "vis_00_hidden", "vis_mnar_large"]
    labels = ["100% Obs", "75% MCAR", "50% MCAR", "25% MCAR", "0% Hidden", "MNAR Large"]
    models = [
        ("B5_classical_cluster_bayes", "B5 Classical Cluster (3p)", PALETTE["blue"]),
        ("M2_cluster_aware", "M2_cluster_aware (brittle)", PALETTE["red"]),
        ("M2_mixed_provenance", "M2_mixed_provenance", PALETTE["teal"]),
        ("B5_fallback_hybrid", "B5–M1 Fallback Hybrid*", PALETTE["orange"]),
        ("M1_history_only", "M1_history_only", PALETTE["gray"]),
        ("M3_set_attention", "M3_set_attention (neg.)", PALETTE["purple"]),
    ]

    fig = make_subplots(rows=1, cols=2, subplot_titles=("Brier Score vs. Provenance Visibility", "NLL (nats) vs. Provenance Visibility"))
    for m, name, col in models:
        yb = [e2[sp][m]["brier_mean"] for sp in splits]
        yn = [e2[sp][m]["nll_mean"] for sp in splits]
        fig.add_trace(go.Scatter(x=labels, y=yb, mode="lines+markers", name=name, line=dict(color=col, width=2.4), marker=dict(size=7)), row=1, col=1)
        fig.add_trace(go.Scatter(x=labels, y=yn, mode="lines+markers", name=name, line=dict(color=col, width=2.4), marker=dict(size=7), showlegend=False), row=1, col=2)

    fig.update_yaxes(title_text="Brier Score", row=1, col=1)
    fig.update_yaxes(title_text="NLL (nats)", row=1, col=2)
    fig.update_layout(
        title="Interactive Provenance Visibility Sweep — E2-PROVENANCE-003 (N=800/split, 5 seeds)",
        template="plotly_white",
        height=410,
        margin=dict(t=75, b=50, l=55, r=25),
    )
    return fig

