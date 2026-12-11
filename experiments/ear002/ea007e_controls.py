"""Secondary diagnostics only. Do not use for primary selection."""

import sys
from pathlib import Path

import numpy as np
import torch
from scipy.special import entr
from scipy.stats import binom

from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.ea006d_measurement import VIOLATION, measurement_panel, observations
from epistemic.ear002.ea007d_external import logistic
from epistemic.ear002.ea007e import MODELS, predict, ratings
from epistemic.ear002.ea007e_cube import SPECS, Design, execute, pay
from experiments.ear002.run_ea007e import CONFIG, ROOT, config


def classifier(x, y, n, seed):
    # Validation uses only disclosed outcomes. Select weight decay, then refit.
    x = torch.tensor(x, dtype=torch.float32)
    labels = torch.tensor(y, dtype=torch.float32)

    def fit(a, l2):
        torch.manual_seed(seed)
        net = torch.nn.Sequential(
            torch.nn.Linear(x.size(1), 16), torch.nn.Tanh(), torch.nn.Linear(16, 1)
        )
        opt = torch.optim.Adam(net.parameters(), lr=0.04, weight_decay=l2)
        for _ in range(45):
            opt.zero_grad()
            torch.nn.functional.binary_cross_entropy_with_logits(
                net(x[:a]).flatten(), labels[:a]
            ).backward()
            opt.step()
        return net(x).detach().flatten().sigmoid().numpy()

    grid = [0.001, 0.01, 0.05]
    k = int(0.7 * len(y))
    loss = [np.mean((fit(k, penalty)[k : len(y)] - y[k:]) ** 2) for penalty in grid]
    return fit(len(y), grid[np.argmin(loss)])[n:]


def gate(x, y, n):
    a = len(y)
    k = int(0.7 * a)
    d = np.column_stack((np.ones(len(x)), np.nan_to_num(x, nan=0.5), np.isnan(x)))
    grid = [0.0003, 0.003, 0.01, 0.03, 0.1]
    losses = [np.mean((logistic(d[:k], y[:k], d[k:a], penalty) - y[k:]) ** 2) for penalty in grid]
    ridge = logistic(d[:a], y, d[n:], grid[np.argmin(losses)])
    # Reserve the tail of disclosed anchors from the calibration likelihood too.
    idx = np.r_[np.arange(k), np.arange(a, n), np.arange(k, a)]
    val, _ = predict(x[idx], np.zeros(n), y[:k], n - a + k)
    names = ["ridge", "anchored", "full", "semi", "cut", "protected", "hybrid"]
    ids = [MODELS.index(m) for m in names]
    losses = ((val[ids] - y[k:]) ** 2).mean(1)
    choice = ids[np.argmin(losses)]
    pred, _ = predict(x, np.zeros(len(x)), y, n)
    return np.stack([ridge, pred[choice], pred[ids].mean(0)]), MODELS[choice], losses.tolist()


def additional(path):
    x, y, h, _ = ratings(path, config(CONFIG)["ratings"])
    test = np.flatnonzero(h)
    items = []
    for i in range(32):
        ix = np.r_[np.random.default_rng(8310000 + i).permutation(np.flatnonzero(~h)), test]
        a = y[ix[:36]]
        p, choice, loss = gate(x[ix], a, 150)
        neural = classifier(
            np.column_stack((np.nan_to_num(x[ix], nan=0.5), np.isnan(x[ix]))), a, 150, 8610000 + i
        )
        items.append(
            dict(
                loss=np.mean((np.vstack((p, neural)) - y[test]) ** 2, 1).tolist(),
                choice=choice,
                validation=loss,
            )
        )
    return items


def bridge():
    result = {}
    for regime in ("moderate", "dependent"):
        rows = []
        for i in range(32):
            panel = measurement_panel(8620000 + i, 640, regime)
            x = observations(panel.log).astype(float)
            y = panel.truth.outcomes[np.arange(640), panel.log.action, VIOLATION].astype(int)
            rng = np.random.default_rng(8630000 + i)
            for name, anchors in (
                ("clean", y[:80]),
                ("copied", np.where(rng.random(80) < 0.5, x[:80, 0], y[:80]).astype(int)),
            ):
                p, _ = predict(x, np.zeros(len(x)), anchors, 320)
                rows.append(
                    dict(
                        fit=i,
                        reference=name,
                        loss=dict(
                            zip(MODELS, np.mean((p - y[320:]) ** 2, 1).tolist(), strict=True)
                        ),
                    )
                )
        result[regime] = rows
    return result


def diagnosis():
    # Four laws indexed by a consequential and a nuisance bit.
    probs = np.array(
        [
            [0.5, 0.5, 0.5, 0.5],
            [0.99, 0.01, 0.99, 0.01],
            [0.15, 0.15, 0.85, 0.85],
            [0.05, 0.95, 0.3, 0.7],
        ]
    )
    costs = np.array([0.03, 0.03, 0.04, 0.06])
    reward = np.array([[1, 0], [1, 0], [0, 1], [0, 1]])
    rows = {}
    for case, prior in [
        ("balanced", np.full(4, 0.25)),
        ("agreement", np.array([0.49, 0.49, 0.01, 0.01])),
    ]:
        joint = np.stack((probs, 1 - probs), 1) * prior
        value = (joint @ reward).max(-1).sum(-1) - costs
        entropy = entr(joint.sum(-1)).sum(1)
        info = entropy - ((entr(probs) + entr(1 - probs)) @ prior)
        tv = np.abs(probs[:, :, None] - probs[:, None, :]).mean((1, 2))
        common = (prior @ reward).max()
        rows[case] = dict(
            tv=tv.tolist(),
            information=info.tolist(),
            entropy=entropy.tolist(),
            payoff=value.tolist(),
            none=common,
            random=value.mean(),
            calibration=value[2],
            decision=max(common, value.max()),
            information_rule=value[info.argmax()],
            tv_rule=value[tv.argmax()],
            entropy_rule=value[entropy.argmax()],
        )
    # Symmetry makes the posterior predictive tail of minority count invariant to mixing weights.
    for t in (16, 32, 64, 128):
        z = np.arange(t + 1)
        reject = 2 * binom.sf(np.minimum(z, t - z) - 1, t, 0.1) <= 0.05 / 4
        rows[str(t)] = {str(p): binom.pmf(z, t, p)[reject].sum() for p in (0.1, 0.9, 0.51)}
    return rows


def learned():
    # One supervised, full-information sign per training row and a disclosed polarity.
    # Fit individual channel probabilities by class. Shared operator computes exact
    # tabular least-squares targets for every downstream reward via linearity.
    result = []
    for i in range(24):
        rng = np.random.default_rng(8640000 + i)
        space = Design()
        m = space.mass[1].reshape(11, 2, 2, 8)[:, 1, 0].T * 8
        sample = rng.binomial(1, m[:, None, :], size=(8, 48, 11))
        fitted = (0.5 + sample.sum(1)) / 49
        prob = np.stack((fitted, 1 - fitted))
        for d, (parents, q) in enumerate(space.arcs):
            rate = prob[:, :, q].transpose(2, 0, 1)
            space.mass[d + 1] = (
                space.mass[d][parents, None] * np.stack((1 - rate, rate), 1)
            ).reshape(-1, 2, 8)
        archive = np.load(ROOT / "prospective/cube/raw.npz")
        bits = archive["bits"]
        base = space.solve(SPECS["base"], 0.7)
        for key, s in SPECS.items():
            current = space.solve(s, 0.7)
            # Independent reward table constructed without an explicit posterior output.
            greedy = []
            for mass in space.mass:
                targets = sum(
                    (0.7, 0.3)[j] * sum(mass[:, j, y, None] * pay(s)[y] for y in range(8))
                    for j in range(2)
                )
                greedy.append(targets.max(1))
            gap = max(
                float(np.max(abs(reward - ((0.7 * mass[:, 0] + 0.3 * mass[:, 1]) @ pay(s)).max(1))))
                for reward, mass in zip(greedy, space.mass, strict=True)
            )
            nets = {}
            for name, plan in [
                ("fixed", base),
                ("adapt", current),
                ("nominal", space.solve(s, 1)),
                ("forced", space.solve(s, 0.7, True)),
            ]:
                acts = execute(plan, bits)
                nets[name] = float(
                    (pay(s)[archive["y"], acts[:, 3]] - s[1] * (acts[:, :3] >= 0).sum(1)).mean()
                )
            result.append(dict(fit=i, spec=key, terminal_gap=gap, **nets))
        archive.close()
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    out = ROOT / "controls.json"
    atomic_write_json(
        out,
        dict(
            external=additional(Path(sys.argv[1])),
            bridge=bridge(),
            diagnosis=diagnosis(),
            learned=learned(),
        ),
    )
