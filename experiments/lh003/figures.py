"""Figures for human review, produced from archived aggregates."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from .coupling import asymptotic
from .tables import read

INK = "#132e48"
TEAL = "#007769"
RED = "#b43f24"
GRAY = "#56687a"
mpl.rcParams.update(
    {
        "font.size": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#B4C0CC",
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "axes.axisbelow": True,
        "grid.color": "#e2e8ee",
        "pdf.fonttype": 42,
        "svg.hashsalt": "E4-R1",
    }
)
DIR = Path("research/aiwild27_lh003/figures")


def finish(fig, name):
    fig.tight_layout(pad=1.15, w_pad=2.6)
    DIR.mkdir(exist_ok=True, parents=True)
    fig.savefig(DIR / (name + ".png"), dpi=175)
    plt.close(fig)


def bars(ax, labels, rows, unit=1.0, color=TEAL):
    vals = np.array([[r[k] for r in rows] for k in ("mean", "lo", "hi")]) * unit
    y = np.arange(len(rows))[::-1]
    ax.barh(y, vals[0], height=0.57, color=color, alpha=0.86)
    ax.errorbar(
        vals[0], y, xerr=[vals[0] - vals[1], vals[2] - vals[0]], fmt="none", capsize=3, color=INK
    )
    ax.set_yticks(y, labels)
    ax.grid(axis="x")


def limits():
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.linspace(0, 1, 201)
    for u, v, dep, label, c in [
        (0.2, 0.8, True, "80% check, unrestricted", RED),
        (0.2, 0.8, False, "80% check, independent", INK),
        (0.02, 0.95, True, "Precise check, unrestricted", TEAL),
    ]:
        a.plot(
            x, [asymptotic(u, v, budget=w, dependent=dep) for w in x], lw=2.5, label=label, color=c
        )
    a.set(
        xlabel="Expected checks per legitimate task (cap)",
        ylabel="Limiting legitimate clearance",
        ylim=(0.15, 1.04),
    )
    a.set_title("A   What the instrument adds", pad=10)
    a.legend(frameon=False, fontsize=9, loc="upper left")
    a.grid(axis="y")
    d = [r for r in read("probe/frontier.json") if r["budget"] == 0.5 and r["n"] <= 32]
    for field, label, c in [
        ("power", "Independent, optimized", INK),
        ("simple_power", "Independent, simple screen", TEAL),
    ]:
        b.plot([z["n"] for z in d], [z[field] for z in d], marker="o", color=c, label=label, lw=2)
    z = [r for r in read("coupled/values.json") if r["u"] == 0.2 and r["B"] == 0.5]
    b.plot(
        [r["n"] for r in z],
        [r["lower"] for r in z],
        color=RED,
        marker="s",
        label="Unrestricted coupling",
        lw=2,
    )
    b.set(xlabel="Number of ordinary reports", ylabel="Legitimate clearance", ylim=(0.12, 0.61))
    b.set_title("B   One to 32 reports, cap 0.5", pad=10)
    b.grid(axis="y")
    b.legend(frameon=False, fontsize=9, loc="lower right")
    finish(fig, "frontier")


def learning():
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.0))
    d = read("c/analysis/anchor_summary.json")["0.1"]
    bars(
        a,
        ["Repeated fit", "Joint fit", "Audit only"],
        [d[k + "_merge"]["false_3"] for k in ["captured", "joint", "protected"]],
        100,
        [RED, TEAL, GRAY],
    )
    a.axvline(5, ls="--", color=INK)
    a.set_title("A   Same merged test reader", pad=10)
    a.set_xlabel("False clearance by look 3 (%)")
    d = read("sensitivity/analysis/summary.json")
    rows = [
        "nominal/M2visible-M2mixed",
        "nominal/visible_pool-mixed_pool",
        "nominal/masked-M2mixed",
        "noisy_complete/M2visible-M2mixed",
        "wrong/M2visible-M2mixed",
    ]
    for j, k in enumerate(rows):
        x = d[k]
        b.plot([x["lo"], x["hi"]], [j, j], color=INK, lw=2)
        b.scatter(x["mean"], j, color=TEAL, zorder=3)
    b.axvline(0, ls="--", color=GRAY)
    b.set_yticks(
        np.arange(5),
        ["Nominal", "Pooled history", "Random mask", "Noisy, complete", "Flipped tags"],
    )
    b.invert_yaxis()
    b.set_title("B   Missing-feature controls", pad=10)
    b.set_xlabel("Brier difference vs mixed training")
    b.grid(axis="x")
    finish(fig, "learning")


def calendar():
    d = read("calendar/analysis/aggregate.json")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3))
    methods = [
        "shared",
        "ordinary",
        "fresh",
        "adaptive_matched",
        "fresh_retry",
        "split_retry",
        "fresh_no_host",
    ]
    labels = ["Shared", "Ordinary", "Fresh", "Adaptive", "Retry", "Split cap", "No host"]
    for j, (ax, k, title) in enumerate(
        zip(
            axes,
            ["bad", "good", "cost"],
            ["Bad bookings (%)", "Legitimate bookings (%)", "Cost per request"],
            strict=True,
        )
    ):
        bars(
            ax,
            labels if j == 0 else [""] * len(labels),
            [d["critical__" + m][k] for m in methods],
            100 if j < 2 else 1,
            [RED, TEAL, INK][j],
        )
        ax.set_title(title, pad=12)
    finish(fig, "calendar")


if __name__ == "__main__":
    limits()
    learning()
    calendar()
