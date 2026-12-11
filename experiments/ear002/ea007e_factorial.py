"""Exploratory objective and diagnostic ablations on the CUBE extension."""

import numpy as np
from scipy.stats import binom

from epistemic.ear002.ea007e_cube import SPECS, Design, execute, pay
from experiments.ear002.run_ea007e import ROOT, save_npz


def train(bits, y, tree):
    # Independent empirical fits for class probability and terminal payoff.
    # All features and the label are observed during synthetic training only.
    count = []
    outcome = []
    states = [np.arange(len(y))]
    for d in range(4):
        counts = np.zeros((len(tree.mass[d]), 8))
        rewards = np.zeros((len(tree.mass[d]), 9))
        for a, b in zip(states, np.arange(len(counts)), strict=True):
            counts[b] = np.bincount(y[a], minlength=8)
            rewards[b] = pay(SPECS["base"])[y[a]].sum(0)
        count.append(counts)
        outcome.append(rewards)
        if d < 3:
            states = [
                states[i][bits[states[i], j] == value]
                for i, j in zip(*tree.arcs[d], strict=True)
                for value in (0, 1)
            ]
    return count, outcome


def policy(tree, count, target, s, kind):
    actions = []
    choices = []
    value = None
    for d in range(3, -1, -1):
        n = count[d].sum(1)
        if kind == "probability":
            q = count[d] @ pay(s)
        else:
            q = target[d].copy()
            q[:, :8] *= s[0]
            q[:, s[2] : 8] = -n[:, None]
            q[:, 8] = s[3] * n
        selected = q.argmax(1)
        v = q.max(1)
        option = np.full(len(v), -1)
        if d < 3:
            cont = value.reshape(len(v), 11 - d, 2).sum(2) - s[1] * n[:, None]
            best = cont.round(10).argmax(1)
            go = cont.max(1) > v + 1e-10
            option[go] = tree.arcs[d][1].reshape(len(v), 11 - d)[np.arange(len(v)), best][go]
            v[go] = cont.max(1)[go]
        value = v
        actions.append(option)
        choices.append(selected)
    return value, actions[::-1], choices[::-1]


def run():
    tree = Design()
    data = np.load(ROOT / "prospective/cube/raw.npz")
    tape = {}
    for i in range(24):
        rng = np.random.default_rng(8650000 + i)
        y = rng.integers(8, size=2048)
        orient = rng.random(len(y)) >= 0.7
        rates = tree.mass[1].reshape(11, 2, 2, 8)[:, 1, 0].T * 8
        bits = (rng.random((len(y), 11)) < rates[y]) ^ orient[:, None]
        count, target = train(bits, y, tree)
        for key, s in SPECS.items():
            # Base rewards are one-hot, so linear reward relabeling is lossless.
            a, b = [
                execute(policy(tree, count, target, s, t), data["bits"])
                for t in ("probability", "payoff")
            ]
            np.testing.assert_array_equal(a, b)
            tape[f"{key}_{i}"] = a
    for key in SPECS:
        print(
            key,
            np.mean(
                [
                    (
                        pay(SPECS[key])[data["y"], tape[f"{key}_{i}"][:, 3]]
                        - SPECS[key][1] * (tape[f"{key}_{i}"][:, :3] >= 0).sum(1)
                    ).mean()
                    for i in range(24)
                ]
            ),
        )
    # Single family check on 64 independent synthetic labeled standards per batch.
    # Signal-to-standard agreement uses the first informative coordinate.
    # Under inversion of BOTH signs agreement is unchanged.
    for key in ("base", "reversal", "omitted", "world"):
        bits = data["bits" if key == "base" else key + "_bits"]
        y = data["y" if key == "base" else key + "_target"]
        test = (bits[np.arange(len(y)), y] == (y % 2)) == bits[:, 10]
        p = 0.9 * rates[1, 1] + 0.1 * (1 - rates[1, 1])
        # Per-batch standards are disjoint from the evaluated 64 cases.
        z = test.reshape(-1, 64)
        alarm = binom.cdf(z.sum(1), 64, p) < 0.05
        decisions = data[key + "_bayes"]
        net = (
            pay(SPECS["base"])[y, decisions[:, 3]] - 0.045 * (decisions[:, :3] >= 0).sum(1)
        ).reshape(-1, 64)
        tape["batch_" + key] = np.column_stack(
            (alarm[:-1], net[1:].mean(1), np.where(alarm[:-1], 0.18, net[1:].mean(1)) - 0.09)
        )
        print(key, tape["batch_" + key].mean(0))
    save_npz(ROOT / "factorial.npz", **tape)


if __name__ == "__main__":
    run()
