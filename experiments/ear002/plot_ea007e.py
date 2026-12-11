"""Render seven panels from archived results only."""

import json
import sys
from hashlib import sha256
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(root):
    data = json.loads((root / "prospective/statistics.json").read_text())
    hist = json.loads((root / "history/replay.json").read_text())
    target = root / "figures"
    target.mkdir(exist_ok=True)
    palette = ["#007972", "#bd5226", "#365599", "#73508d", "#8b7332"]
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.prop_cycle": plt.cycler(color=palette),
            "figure.figsize": (7.6, 4.25),
            "axes.titleweight": "bold",
            "axes.titlepad": 14,
        }
    )
    manifest = {}

    def save(label, title, y, source):
        ax = plt.gca()
        ax.set_title(title, loc="left")
        ax.set_ylabel(y)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, ncol=2, fontsize=9, loc="upper left", bbox_to_anchor=(1, 1))
        path = target / f"{label}.png"
        plt.tight_layout()
        plt.savefig(path, dpi=190)
        plt.close()
        manifest[label] = {"sha256": sha256(path.read_bytes()).hexdigest(), "source": source}

    for k in ("default", "flat", "flipped", "regularized"):
        plt.plot([r["iteration"] for r in hist[k]], [r["brier"] for r in hist[k]], "o-", label=k)
    plt.xscale("log")
    plt.xticks([1, 5, 18, 50, 100], ["1", "5", "18", "50", "100"])
    plt.xlabel("EM iteration  ·  first archived fit")
    save(
        "01_history", "More iterations preserve the error", "Row Brier loss", "history/replay.json"
    )
    m = data["measurement"]
    labs = [
        "clean",
        "copies",
        "groups",
        "missing",
        "target",
        "anchors",
        "selection",
        "mixed",
        "noise",
    ]
    for j, k in enumerate(("full", "cut", "ridge", "protected")):
        plt.bar(
            np.arange(9) + 0.2 * (j - 1.5),
            [m["structural"][str(i)]["16"][k] for i in range(9)],
            width=0.19,
            label=k,
        )
    plt.xticks(range(9), labs, rotation=35, ha="right")
    save(
        "02_structure",
        "Which assumptions break prediction with 16 anchors?",
        "Test Brier loss",
        "measurement.structural",
    )
    for k in ("ridge", "anchored", "full", "cut", "hybrid"):
        plt.plot([12, 36, 96], [m[str(i)][k]["brier"] for i in [12, 36, 96]], "o-", label=k)
    plt.xticks([12, 36, 96])
    plt.xlabel("Gold labels disclosed in VerifyBench")
    save("03_external", "VerifyBench-Hard  ·  100 shared test items", "Brier loss", "measurement")
    for k in ("active", "joint_classical", "goodness", "credal"):
        plt.plot(
            range(11),
            [data["criticism"][str(i)][k]["power"][2] for i in range(11)],
            "o-",
            label=k.replace("_", " "),
        )
    plt.xticks(range(11), [f"K{i}" for i in range(11)])
    plt.xlabel("Calibration condition")
    save(
        "04_detection",
        "Detection by check 64 depends on observable evidence",
        "Alarm fraction",
        "criticism.power",
    )
    for k in (0, 3, 4, 6, 9):
        plt.plot(
            [16, 32, 64, 128], data["criticism"][str(k)]["active"]["power"], "o-", label=f"K{k}"
        )
    plt.xticks([16, 32, 64, 128])
    plt.axvline(64, color="gray", ls=":")
    plt.xlabel("Checks purchased  ·  decision at 64")
    save(
        "05_delay",
        "Targeted alarms accumulate over four scheduled looks",
        "Cumulative fraction",
        "criticism.power",
    )
    keys = list(data["cube"])[:-1]
    for j, k in enumerate(("robust_fixed", "robust", "bayes", "stop")):
        plt.bar(
            np.arange(6) + 0.2 * (j - 1.5),
            [data["cube"][i][k]["net"] for i in keys],
            width=0.19,
            label=k.replace("_", " "),
        )
    plt.axhline(0, color="gray", lw=0.7)
    plt.xticks(range(6), keys, rotation=30, ha="right")
    save("06_stopping", "Flexible horizons avoid expensive investigation", "Net payoff", "cube")
    d = data["transfer"]["panels"]
    for j, k in enumerate(("bayes", "conservative", "calibration_first")):
        plt.scatter(
            [100 * r["frozen_points"][k]["net"]["0.30"]["mean"]["H"] for r in d.values()],
            np.arange(len(d)) + 0.15 * (j - 1),
            label=k.replace("_", " "),
        )
    plt.yticks(range(len(d)), d.keys())
    plt.xlabel("Expected violations (%)  ·  original calibration retained")
    save(
        "07_transfer",
        "InstructionWorld  ·  only familiar utility matching is primary",
        "Panel",
        "transfer.panels",
    )
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    plot(Path(sys.argv[1]))
