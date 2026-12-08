"""Regenerate publication-quality figures strictly from stored experiment JSON artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 200,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def plot_e0_validation(
    summary_path: Path = Path("results/E0-ORACLE-001/summary.json"),
    out_path: Path = Path("figures/e0_oracle_validation.png"),
) -> Path | None:
    if not summary_path.exists():
        return None
    data = json.loads(summary_path.read_text())
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Left: SBC calibration diagram for Independent & Dependent Exact Oracles
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", lw=1.1, alpha=0.7, label="Ideal calibration")
    for label, bins, color, marker in (
        (
            "Indep. Info-Matched Oracle",
            data["independent"]["info_matched_oracle_sbc"]["bins"],
            "#0072B2",
            "o",
        ),
        (
            "Dep. Info-Matched Oracle",
            data["dependent"]["info_matched_oracle_sbc"]["bins"],
            "#009E73",
            "s",
        ),
    ):
        xs = [b["mean_pred"] for b in bins]
        ys = [b["empirical_rate"] for b in bins]
        ax.plot(xs, ys, marker=marker, lw=1.8, ms=5, color=color, label=label)
    ax.set_xlabel("Exact Posterior P(Y = 1 | E)")
    ax.set_ylabel("Empirical Frequency P(Y = 1)")
    ax.set_title("E0: Exact Oracle Simulation-Based Calibration (N = 5,000)")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.25)

    # Right: Exact Copy Duplication Invariance (Exact Oracle vs Naive Independent Bayes)
    ax = axes[1]
    ks = sorted(int(k) for k in data["duplication_exact_copies"].keys())
    dk_exact = [data["duplication_exact_copies"][str(k)]["exact_oracle"]["mean_dk"] for k in ks]
    dk_naive = [
        data["duplication_exact_copies"][str(k)]["naive_independent_bayes"]["mean_dk"] for k in ks
    ]
    ax.plot(ks, dk_exact, "o-", color="#009E73", lw=2.0, label="Exact Dependent Oracle (D_k = 0)")
    ax.plot(ks, dk_naive, "s-", color="#D55E00", lw=2.0, label="Naive Independent Bayes (B4)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("Exact Copy Count k (Cluster 0, C = 3 Independent Clusters)")
    ax.set_ylabel("Mean Duplication Sensitivity D_k = |p(E^(k)) - p(E^(1))|")
    ax.set_title("E0: Exact Copy Invariance vs. Double-Counting Drift")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_e1_pilot(
    summary_path: Path = Path("results/E1-PILOT-001/summary.json"),
    out_path: Path = Path("figures/e1_pilot_contextualization.png"),
) -> Path | None:
    if not summary_path.exists():
        return None
    data = json.loads(summary_path.read_text())
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    model_order = [
        ("B0b_smoothed_freq", "B0b Smoothed Freq"),
        ("B1_raw_neural", "B1 Raw Neural"),
        ("B2_source_id_neural", "B2 Source-ID Neural"),
        ("B3_dawid_skene", "B3 Dawid-Skene EM"),
        ("M1_flat_concat", "M1 Flat MLP (Info-Matched)"),
        ("M1_deepsets", "M1 DeepSets (ID+Hist)"),
        ("M1_history_only", "M1 DeepSets (Hist-Only)"),
        ("B3_EB_indep_bayes", "B3 Empirical Bayes"),
    ]

    # Panel 1: Posterior Approximation KL(O1_info || p_theta) on dev vs dev_unseen
    ax = axes[0]
    y_pos = np.arange(len(model_order))
    height = 0.36
    kl_dev = [data["results_by_split"]["dev"][k]["kl_to_info_matched_mean"] for k, _ in model_order]
    kl_dev_sd = [data["results_by_split"]["dev"][k]["kl_to_info_matched_std"] for k, _ in model_order]
    kl_un = [data["results_by_split"]["dev_unseen"][k]["kl_to_info_matched_mean"] for k, _ in model_order]
    kl_un_sd = [data["results_by_split"]["dev_unseen"][k]["kl_to_info_matched_std"] for k, _ in model_order]

    ax.barh(y_pos - height / 2, kl_dev, height, xerr=kl_dev_sd, color="#0072B2", label="dev (Seen Sources)")
    ax.barh(y_pos + height / 2, kl_un, height, xerr=kl_un_sd, color="#E69F00", label="dev_unseen (Unseen Sources)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl in model_order])
    ax.invert_yaxis()
    ax.set_xlabel("Posterior Divergence KL(O1_info || p_model) [nats]")
    ax.set_title("Posterior Error: Seen vs. Unseen Sources")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", alpha=0.25)

    # Panel 2: Reliability Diagram on dev split
    ax = axes[1]
    ax.plot([0, 1], [0, 1], "k--", lw=1.1, alpha=0.7, label="Ideal")
    for key, label, color, marker in (
        ("B1_raw_neural", "B1 Raw Neural", "#999999", "^"),
        ("M1_flat_concat", "M1 Flat MLP", "#CC79A7", "D"),
        ("M1_history_only", "M1 DeepSets (Hist-Only)", "#0072B2", "o"),
        ("B3_EB_indep_bayes", "B3 Empirical Bayes", "#009E73", "s"),
    ):
        bins = data["results_by_split"]["dev"][key]["reliability_bins"]
        ax.plot(
            [b["mean_pred"] for b in bins],
            [b["empirical_rate"] for b in bins],
            marker=marker,
            lw=1.7,
            ms=4.5,
            color=color,
            label=label,
        )
    ax.set_xlabel("Predicted Probability")
    ax.set_ylabel("Empirical Outcome Frequency")
    ax.set_title("Reliability Diagram (dev Split)")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel 3: Brier Score across Seen, Unseen, and Reliability-Shift Splits
    ax = axes[2]
    focus = [
        ("B1_raw_neural", "B1 Raw"),
        ("B2_source_id_neural", "B2 SrcID"),
        ("M1_flat_concat", "M1 Flat"),
        ("M1_deepsets", "M1 DS"),
        ("M1_history_only", "M1 Hist"),
        ("B3_EB_indep_bayes", "B3 EB"),
    ]
    x = np.arange(len(focus))
    w = 0.25
    for idx, (sname, slabel, col) in enumerate(
        [
            ("dev", "dev (ID)", "#0072B2"),
            ("dev_unseen", "dev_unseen", "#E69F00"),
            ("dev_rel_shift", "dev_rel_shift (-0.35)", "#D55E00"),
        ]
    ):
        vals = [data["results_by_split"][sname][k]["brier_mean"] for k, _ in focus]
        sds = [data["results_by_split"][sname][k]["brier_std"] for k, _ in focus]
        ax.bar(x + (idx - 1) * w, vals, w, yerr=sds, color=col, label=slabel, capsize=2)
    ax.axhline(
        data["results_by_split"]["dev"]["O1_info_matched"]["brier_mean"],
        color="#009E73",
        ls="--",
        lw=1.2,
        label="O1_info (ID)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in focus], rotation=20, ha="right")
    ax.set_ylabel("Brier Score (lower is better)")
    ax.set_title("Shift Vulnerability (ID vs. Unseen vs. Rel. Shift)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(f"{data['experiment_id']} (PRELIMINARY — DEV SPLITS ONLY, 5 SEEDS)", y=1.02, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_e2_pilot(
    summary_path: Path = Path("results/E2-PILOT-001/summary.json"),
    out_path: Path = Path("figures/e2_pilot_duplication.png"),
) -> Path | None:
    if not summary_path.exists():
        return None
    data = json.loads(summary_path.read_text())
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
    ks = sorted(int(k) for k in data["duplication_exact"]["O1_info_matched"].keys())

    styles = [
        ("O1_info_matched", "O1 Exact Dependent Oracle", "#000000", "--", "o"),
        ("B4_indep_bayes", "B4 Naive Indep. Bayes", "#D55E00", "-", "s"),
        ("M1_history_only", "M1 DeepSets (No Provenance)", "#E69F00", "-", "^"),
        ("M2_cluster_rawsize", "M2 Hier. (Raw Cluster Size)", "#CC79A7", "-.", "D"),
        ("M2_cluster_aware", "M2 Hier. (Cluster-Aware)", "#0072B2", "-", "o"),
    ]

    # Panel 1: Exact-Copy Duplication Sensitivity D_k
    ax = axes[0]
    for key, label, col, ls, mk in styles:
        ys = [data["duplication_exact"][key][str(k)]["mean_dk"] for k in ks]
        sds = [data["duplication_exact"][key][str(k)].get("mean_dk_std", 0.0) for k in ks]
        ax.errorbar(ks, ys, yerr=sds, color=col, ls=ls, marker=mk, lw=1.8, ms=5, capsize=2, label=label)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.axvline(5.5, color="gray", ls=":", lw=1.1, label="Max train k (=5)")
    ax.set_xlabel("Exact Copy Count k (c = 1.0)")
    ax.set_ylabel("Mean Duplication Sensitivity D_k")
    ax.set_title("Exact-Copy Duplication Sensitivity (OOD k > 5)")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel 2: Exact-Copy Posterior KL Divergence vs k
    ax = axes[1]
    for key, label, col, ls, mk in styles:
        ys = [data["duplication_exact"][key][str(k)]["kl_to_exact"] for k in ks]
        sds = [data["duplication_exact"][key][str(k)].get("kl_to_exact_std", 0.0) for k in ks]
        ax.errorbar(ks, ys, yerr=sds, color=col, ls=ls, marker=mk, lw=1.8, ms=5, capsize=2, label=label)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.axvline(5.5, color="gray", ls=":", lw=1.1)
    ax.set_xlabel("Exact Copy Count k (c = 1.0)")
    ax.set_ylabel("Posterior KL(O1_exact || p_model) [nats]")
    ax.set_title("Exact-Copy Posterior Divergence vs. k")
    ax.grid(alpha=0.25)

    # Panel 3: Noisy-Copy Posterior KL Divergence vs k (c = 0.80)
    ax = axes[2]
    for key, label, col, ls, mk in styles:
        ys = [data["duplication_noisy"][key][str(k)]["kl_to_exact"] for k in ks]
        sds = [data["duplication_noisy"][key][str(k)].get("kl_to_exact_std", 0.0) for k in ks]
        ax.errorbar(ks, ys, yerr=sds, color=col, ls=ls, marker=mk, lw=1.8, ms=5, capsize=2, label=label)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.axvline(5.5, color="gray", ls=":", lw=1.1)
    ax.set_xlabel("Noisy Copy Count k (c = 0.80)")
    ax.set_ylabel("Posterior KL(O1_exact || p_model) [nats]")
    ax.set_title("Noisy-Copy Posterior Divergence vs. k")
    ax.grid(alpha=0.25)

    fig.suptitle(f"{data['experiment_id']} (PRELIMINARY — DEV SPLITS ONLY, 5 SEEDS)", y=1.02, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_architecture_diagram(
    out_path: Path = Path("figures/epistemic_architecture.png"),
) -> Path:
    """Render a clean research-flow and anti-leakage architecture overview for README."""
    from matplotlib.patches import FancyBboxPatch

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(13.5, 4.2))
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    def _box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str) -> None:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.12,rounding_size=0.15",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.6,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 0.32, title, ha="center", va="top", fontweight="bold", fontsize=9.8, color="#111111")
        ax.text(x + w / 2, y + h - 0.72, body, ha="center", va="top", fontsize=8.4, color="#222222", linespacing=1.35)

    _box(
        0.25, 0.55, 2.75, 3.0,
        "1. Synthetic World Generator",
        "Latent binary truth Y ~ Bern(pi)\n"
        "Source reliability r_i ~ Beta(a, b)\n"
        "Dependent clusters:\n"
        "Y -> Z_j -> S_{j,1:k_j} (fidelity c)\n"
        "Shifts: unseen IDs, drift,\n"
        "MCAR/MNAR provenance",
        "#F2F7FB", "#0072B2",
    )
    _box(
        3.45, 0.55, 2.55, 3.0,
        "2. Anti-Leakage Boundary",
        "ObservableBatch (Predictors):\n"
        "claims, IDs, histories (k, m),\n"
        "observed cluster & mask\n\n"
        "PrivilegedBatch (Eval Only):\n"
        "Y, true r_i/q_j, latent Z_j,\n"
        "hidden cluster IDs",
        "#FFF8EE", "#E69F00",
    )
    _box(
        6.45, 0.55, 3.25, 3.0,
        "3. Reference Hierarchy & Models",
        "Exact Bayes Oracles:\n"
        "O1 Priv | O2 Single | O3 Cross-World\n"
        "O4 Info-Restricted & Latent Graph\n\n"
        "Classical: B3_DS, B3_EB/B4, B5, B6\n"
        "Neural: B1, B2, M1 (ID-drop/gated),\n"
        "M2 (hier/mixed), M3 (Set Attn)",
        "#F2FAF6", "#009E73",
    )
    _box(
        10.15, 0.55, 3.10, 3.0,
        "4. Tail-Risk & Safety Audit",
        "Proper scores: Brier, NLL\n"
        "Posterior KL & Excess Brier z\n"
        "Tail risk: HCER_tau (Wilson CI),\n"
        "unconditional error freq,\n"
        "matched-coverage risk, AURC\n"
        "Bridge -> E4 Guardrails & E6 LLMs",
        "#FDF2F7", "#CC79A7",
    )

    arrow_kw = dict(arrowstyle="-|>", color="#444444", lw=1.6, mutation_scale=14)
    ax.annotate("", xy=(3.42, 2.05), xytext=(3.03, 2.05), arrowprops=arrow_kw)
    ax.annotate("", xy=(6.42, 2.05), xytext=(6.03, 2.05), arrowprops=arrow_kw)
    ax.annotate("", xy=(10.12, 2.05), xytext=(9.73, 2.05), arrowprops=arrow_kw)

    ax.text(
        6.75, 3.92,
        "EPISTEMIC — Controlled Exact-Oracle Pipeline for Epistemic Failure Modes & Tail-Risk Analysis",
        ha="center", va="center", fontweight="bold", fontsize=11.2, color="#111111",
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_audit002_source_dropout(
    summary_path: Path = Path("results/E1-SOURCE-DROPOUT-003/summary.json"),
    out_path: Path = Path("figures/audit002_source_dropout.png"),
) -> Path | None:
    """Plot Phase P2 source-ID dropout Pareto trade-off, D_id, and reliability shift results."""
    if not summary_path.exists():
        return None
    data = json.loads(summary_path.read_text())
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Panel 1: Seen vs Unseen Brier Pareto curve across ID dropout grid
    ax = axes[0]
    drop_keys = [
        ("M1_id_dropout_00", "0%"),
        ("M1_id_dropout_10", "10%"),
        ("M1_id_dropout_25", "25%"),
        ("M1_id_dropout_50", "50%"),
        ("M1_id_dropout_100", "100%"),
    ]
    xs = [data["results_by_split"]["dev"][k]["brier_mean"] for k, _ in drop_keys]
    ys = [data["results_by_split"]["dev_unseen"][k]["brier_mean"] for k, _ in drop_keys]
    ax.plot(xs, ys, "o-", color="#0072B2", lw=2.0, ms=6, label="M1 Source-ID Dropout")
    for (_k, lbl), x, y in zip(drop_keys, xs, ys, strict=True):
        offsets = {"0%": (0.003, 0.004), "10%": (0.003, 0.006), "25%": (0.004, 0.003), "50%": (0.003, -0.010), "100%": (-0.008, 0.008)}
        dx, dy = offsets[lbl]
        ax.annotate(lbl, (x + dx, y + dy), fontsize=8.5, color="#0072B2", fontweight="bold")

    refs = [
        ("O3_train_labels_plus_eval_hist", "O3 Cross-World", "#000000", "*"),
        ("M1_id_history_gated", "M1 History-Gated", "#009E73", "s"),
        ("M1_history_only", "M1 History-Only", "#E69F00", "^"),
        ("B3_dawid_skene", "B3 Dawid-Skene", "#CC79A7", "D"),
        ("B3_EB_indep_bayes", "B3 Empirical Bayes", "#56B4E9", "P"),
    ]
    for k, lbl, col, mk in refs:
        x = data["results_by_split"]["dev"][k]["brier_mean"]
        y = data["results_by_split"]["dev_unseen"][k]["brier_mean"]
        ax.scatter([x], [y], color=col, marker=mk, s=75, zorder=5, label=lbl)
    ax.set_ylim(0.065, 0.238)
    ax.set_xlabel("Seen-Source Brier (dev, lower is better)")
    ax.set_ylabel("Unseen-Source Brier (dev_unseen, lower is better)")
    ax.set_title("Seen vs. Unseen Source-ID Trade-Off")
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel 2: Counterfactual D_id vs track-record length m
    ax = axes[1]
    ms = [0, 5, 25, 100]
    for k, lbl, col, mk in (
        ("B2_source_id_neural", "B2 Source-ID Only", "#999999", "^"),
        ("M1_id_dropout_00", "M1 Dropout 0%", "#D55E00", "s"),
        ("M1_id_dropout_50", "M1 Dropout 50%", "#0072B2", "o"),
        ("M1_id_history_gated", "M1 History-Gated", "#009E73", "D"),
        ("M1_randomized_source_identity", "M1 Randomized ID", "#CC79A7", "v"),
    ):
        vals = [data["counterfactual_D_id"][k][f"seen_id_swap_m{m}"]["mean_D_id"] for m in ms]
        ax.plot(range(len(ms)), vals, marker=mk, lw=1.8, color=col, label=lbl)
    ax.set_xticks(range(len(ms)))
    ax.set_xticklabels([f"m={m}" for m in ms])
    ax.set_xlabel("Verified Track-Record Length m")
    ax.set_ylabel("Counterfactual Source-ID Reliance D_id")
    ax.set_title("Source-ID Sensitivity vs. History Length")
    ax.legend(frameon=False, fontsize=7.5, loc="center right")
    ax.grid(alpha=0.25)

    # Panel 3: Stationary vs Silent Shift vs Observable Recent Shift (m=8)
    ax = axes[2]
    focus = [
        ("O3_train_labels_plus_eval_hist", "O3"),
        ("B3_EB_indep_bayes", "B3 EB"),
        ("B6_robust_shift_g30", "B6 g=0.30"),
        ("M1_id_dropout_00", "Drop 0%"),
        ("M1_id_dropout_50", "Drop 50%"),
        ("M1_id_history_gated", "Gated"),
        ("M1_history_only", "Hist-Only"),
    ]
    x = np.arange(len(focus))
    w = 0.25
    for idx, (sname, slabel, col) in enumerate(
        [
            ("dev", "Stationary (dev)", "#0072B2"),
            ("dev_rel_shift_silent", "Silent Shift (-0.35)", "#D55E00"),
            ("dev_rel_shift_recent_m8", "Recent Check (m=8)", "#009E73"),
        ]
    ):
        vals = [data["results_by_split"][sname][k]["brier_mean"] for k, _ in focus]
        ax.bar(x + (idx - 1) * w, vals, w, color=col, label=slabel)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in focus], rotation=22, ha="right")
    ax.set_ylabel("Brier Score (lower is better)")
    ax.set_title("Silent vs. Recent-Outcome Reliability Shift")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("E1-SOURCE-DROPOUT-003 (PRELIMINARY — DEV SPLITS ONLY, 5 SEEDS)", y=1.02, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_audit002_provenance_and_tail(
    prov_path: Path = Path("results/E2-PROVENANCE-003/summary.json"),
    lg_path: Path = Path("results/E2-LATENT-GRAPH-001/summary.json"),
    tail_path: Path = Path("results/E2-TAIL-RISK-003/summary.json"),
    out_path: Path = Path("figures/audit002_provenance_and_tail.png"),
) -> Path | None:
    """Plot Phase P3 provenance visibility, latent-graph KL, and Phase P4 tail-risk audit."""
    if not (prov_path.exists() and lg_path.exists() and tail_path.exists()):
        return None
    prov = json.loads(prov_path.read_text())
    lg = json.loads(lg_path.read_text())["results"]
    tail = json.loads(tail_path.read_text())
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.6))

    # Panel 1: NLL across MCAR provenance visibility {100, 75, 50, 25, 0}%
    ax = axes[0]
    vis_splits = ["vis_100_obs", "vis_75_mcar", "vis_50_mcar", "vis_25_mcar", "vis_00_hidden"]
    vis_pct = [100, 75, 50, 25, 0]
    for key, lbl, col, ls, mk in (
        ("B5_classical_cluster_bayes", "B5 Classical Cluster", "#000000", "--", "s"),
        ("B5_fallback_hybrid", "B5 + M1 Fallback Hybrid", "#56B4E9", "-.", "P"),
        ("M1_history_only", "M1 History-Only", "#E69F00", "-", "^"),
        ("M2_cluster_aware", "M2 Obs-Only (Brittle)", "#D55E00", "-", "x"),
        ("M2_mixed_provenance", "M2 Mixed-Provenance", "#0072B2", "-", "o"),
        ("M3_set_attention", "M3 Set Attention", "#CC79A7", ":", "D"),
    ):
        ys = [prov["results_by_split"][s][key]["nll_mean"] for s in vis_splits]
        ax.plot(vis_pct, ys, color=col, ls=ls, marker=mk, lw=1.8, ms=5, label=lbl)
    ax.invert_xaxis()
    ax.set_xticks(vis_pct)
    ax.set_xlabel("Observed Provenance Visibility (% MCAR)")
    ax.set_ylabel("Negative Log-Likelihood (lower is better)")
    ax.set_title("Partial & Hidden Provenance Degradation")
    ax.legend(frameon=False, fontsize=7.3, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel 2: Exact Latent-Partition KL on small worlds (n <= 6)
    ax = axes[1]
    s_keys = ["small_vis100", "small_vis50", "small_vis00"]
    s_lbls = ["100% Obs\n(H=0.0)", "50% MCAR\n(H=2.1)", "0% Hidden\n(H=3.0)"]
    x = np.arange(len(s_keys))
    w = 0.2
    for idx, (mkey, mlbl, col) in enumerate(
        [
            ("B4_indep_bayes", "B4 Indep Bayes", "#D55E00"),
            ("B5_classical_cluster_bayes", "B5 Cluster Bayes", "#999999"),
            ("M2_mixed_provenance_ens", "M2 Mixed-Prov", "#0072B2"),
            ("M3_set_attention_ens", "M3 Set Attn", "#CC79A7"),
        ]
    ):
        vals = [lg[s]["models"][mkey]["kl_to_latent_exact"] for s in s_keys]
        ax.bar(x + (idx - 1.5) * w, vals, w, color=col, label=mlbl)
    ax.set_xticks(x)
    ax.set_xticklabels(s_lbls)
    ax.set_ylabel("KL(O4_latent_exact || p_model) [nats]")
    ax.set_title("Small Worlds (n <= 6): Latent-Graph Marginal")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel 3: Tail-Risk Audit (N=2,000 noisy k=16, c=0.80) — Unconditional HC Error Freq vs Coverage
    ax = axes[2]
    cond = tail["results_by_condition"]["noisy_c080_k16_n2000"]
    models_tail = [
        ("O2_single_world", "O2 Exact Oracle", "#000000", "*"),
        ("B5_classical_cluster_bayes", "B5 Classical Cluster", "#009E73", "s"),
        ("B6_robust_shift_g15", "B6 Robust Shift", "#56B4E9", "P"),
        ("M2_cluster_aware_s0", "M2 Cluster-Aware", "#D55E00", "o"),
        ("M2_temp_scaled", "M2 Temp-Scaled", "#CC79A7", "X"),
        ("M2_mixed_provenance", "M2 Mixed-Prov", "#0072B2", "D"),
        ("M2_conservative_abstain", "M2 Cons. Abstain", "#E69F00", "^"),
    ]
    for mkey, mlbl, col, mk in models_tail:
        t90 = cond[mkey]["tail_audit"]["by_threshold"]["0.90"]
        cov = t90["coverage"]
        uf = t90["unconditional_hc_error_freq"]
        lo = uf - t90["unconditional_ci95_low"]
        hi = t90["unconditional_ci95_high"] - uf
        ax.errorbar([cov], [uf], yerr=[[lo], [hi]], fmt=mk, color=col, ms=7.5, capsize=3, label=mlbl)
    ax.set_xlabel("Coverage at tau = 0.90 (C_0.90)")
    ax.set_ylabel("Unconditional HC Error Freq (e_0.90 / N)")
    ax.set_title("OOD Noisy Copy (k=16, N=2,000): Tail Error vs. Coverage")
    ax.legend(frameon=False, fontsize=7.3, loc="upper left")
    ax.grid(alpha=0.25)

    fig.suptitle("AUDIT-002: PROVENANCE UNCERTAINTY & TAIL-RISK DIAGNOSTICS (PRELIMINARY — DEV ONLY)", y=1.02, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _latest_summary(prefix: str) -> Path:
    candidates = sorted(Path("results").glob(f"{prefix}*/summary.json"))
    if not candidates:
        return Path("results") / f"{prefix}-001" / "summary.json"
    return candidates[-1]


def main() -> None:
    generated = []
    for p in (
        plot_architecture_diagram(),
        plot_e0_validation(_latest_summary("E0-ORACLE")),
        plot_e1_pilot(_latest_summary("E1-PILOT")),
        plot_e2_pilot(_latest_summary("E2-PILOT")),
        plot_audit002_source_dropout(),
        plot_audit002_provenance_and_tail(),
    ):
        if p is not None:
            generated.append(str(p))
    print("Generated figures:", generated)


if __name__ == "__main__":
    main()

