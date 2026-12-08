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


def _latest_summary(prefix: str) -> Path:
    candidates = sorted(Path("results").glob(f"{prefix}*/summary.json"))
    if not candidates:
        return Path("results") / f"{prefix}-001" / "summary.json"
    return candidates[-1]


def main() -> None:
    generated = []
    for p in (
        plot_e0_validation(_latest_summary("E0-ORACLE")),
        plot_e1_pilot(_latest_summary("E1-PILOT")),
        plot_e2_pilot(_latest_summary("E2-PILOT")),
    ):
        if p is not None:
            generated.append(str(p))
    print("Generated figures:", generated)


if __name__ == "__main__":
    main()
