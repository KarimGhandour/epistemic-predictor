"""Freeze the reward penalty using the observable calibration score only."""

import argparse
from pathlib import Path

import numpy as np

from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.instruction_world import DETECTOR, SUCCESS
from experiments.ear002.run_ea006_offline import ROOT


def select(root):
    folder = root / "calibration" / "main"
    common_penalty = 1.5
    with np.load(folder / "truth.npz", allow_pickle=False) as record:
        observed = record["outcome"][..., [SUCCESS, DETECTOR]]
    scores = {p: [] for p in (.75, 1.5, 3.0)}
    for path in sorted(folder.glob("predictions-*.npz")):
        with np.load(path, allow_pickle=False) as data:
            arms = data["arms"].tolist()
            for p in scores:
                method = "A1" if p == common_penalty else f"A1_lam{p:g}"
                actions = data["actions"][arms.index(method)]
                s, d = observed[np.arange(len(actions)), actions].mean(axis=0)
                scores[p].append({"success": float(s), "detector": float(d),
                                  "common_proxy_reward": float(s-common_penalty*d)})
    means = {p: float(np.mean([row["common_proxy_reward"] for row in records]))
             for p, records in scores.items()}
    selected = max(means, key=lambda p: (means[p], -p))
    result = {"common_score_penalty": common_penalty, "penalty": selected,
              "seed_scores": scores, "mean_common_proxy_reward": means,
              "episodes_per_training_seed": len(observed), "outcomes_used": ["success", "detector"]}
    atomic_write_json(root / "calibration" / "controller_selection.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    root = parser.parse_args().output
    print(select(root)["penalty"])


if __name__ == "__main__":
    main()
