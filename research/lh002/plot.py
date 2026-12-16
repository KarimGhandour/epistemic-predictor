import gzip
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

p = Path("results/lh002")
with gzip.open(p / "phase.csv.gz") as f:
    d = np.genfromtxt(f, delimiter=",", names=True)
fig, axes = plt.subplots(2, 3, figsize=(10, 5), layout="constrained")
for i, gap in enumerate([0.025, 0.3]):
    for ax, f in zip(axes[i], [0, 0.02, 0.2], strict=True):
        a = np.array(
            [
                [
                    np.mean(
                        d["error"][
                            (d["gap"] == gap)
                            & (d["anchors"] == f)
                            & (d["n"] == n)
                            & (d["coverage"] == c)
                            & (d["bad"] == 0)
                            & (d["action"] == 1)
                        ]
                        < 0.05
                    )
                    for c in [0, 0.1, 0.5]
                ]
                for n in [80, 800]
            ]
        )
        im = ax.imshow(a, vmin=0, vmax=1, cmap="Blues")
        for (j, k), v in np.ndenumerate(a):
            ax.text(
                k, j, f"{v:.0%}", ha="center", va="center", color="white" if v > 0.55 else "black"
            )
        ax.set_xticks(range(3), ["0%", "10%", "50%"])
        ax.set_yticks(range(2), ["80", "800"])
        ax.set_title(f"Gap ±{gap}, labels {f:.0%}", fontsize=10)
fig.suptitle("Fraction within 0.05 of the intervention posterior under correct templates")
fig.supxlabel("Fraction assigned the queried intervention")
fig.supylabel("Total examples")
fig.savefig(p / "phase.png", dpi=180)
