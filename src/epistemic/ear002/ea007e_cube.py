"""Independent CUBE-NM generator and finite sign-channel decision extension."""

import numpy as np
import torch
from scipy.special import ndtr, xlogy

SPECS = {
    "base": (1.0, 0.045, 8, 0.18),
    "interpolate": (0.85, 0.045, 8, 0.18),
    "extrapolate": (3.0, 0.045, 8, 0.18),
    "limited": (1.0, 0.045, 6, 0.18),
    "expensive": (1.0, 0.14, 8, 0.18),
    "reject": (2.0, 0.08, 7, 0.34),
}


def cube(n, seed):
    rng = torch.Generator().manual_seed(seed)
    context = torch.randint(5, (n,), generator=rng)
    observed = torch.eye(5)[context] + torch.normal(0.0, 0.1, (n, 5), generator=rng)
    labels = torch.randint(8, (n,), generator=rng)
    blocks = torch.stack([torch.normal(0.5, 0.3, (n, 10), generator=rng) for _ in range(5)], 1)
    for i, label in enumerate(labels):
        bits = ((label >> torch.arange(3)) % 2).float()
        blocks[i, context[i], label + torch.arange(3)] = bits + torch.normal(
            0.0, 0.3, (3,), generator=rng
        )
    return observed.numpy(), blocks.numpy(), labels.numpy(), context.numpy()


def means():
    value = np.full((8, 10), 0.5)
    for label in range(8):
        value[label, label + np.arange(3)] = (label >> np.arange(3)) % 2
    return value


def pay(spec):
    weight, _, available, default = spec
    reward = np.eye(8) * weight
    reward[:, available:] = -1.0
    return np.column_stack((reward, np.full(8, default)))


class Design:
    """Full binary observation tree with a single persistent unknown orientation."""

    def __init__(self, horizon=3):
        self.depth = horizon
        rates = ndtr((means() - 0.5) / 0.3)
        positive = np.column_stack((rates, np.full(8, 0.90)))
        prob = np.stack((positive, 1 - positive))
        self.mass = [np.full((1, 2, 8), 1 / 8)]
        self.arcs = []
        self.seen = [np.zeros((1, 11), bool)]
        for _ in range(horizon):
            parent, query = np.where(~self.seen[-1])
            self.arcs.append((parent, query))
            mask = self.seen[-1][parent].copy()
            mask[np.arange(len(query)), query] = True
            self.seen.append(np.repeat(mask, 2, axis=0))
            rate = prob[:, :, query].transpose(2, 0, 1)
            self.mass.append(
                (self.mass[-1][parent, None] * np.stack((1 - rate, rate), 1)).reshape(-1, 2, 8)
            )

    def solve(self, spec, w, fixed=False, rule="optimal", lock=None):
        reward = pay(spec)
        prior = np.array([w, 1 - w])
        actions = []
        decisions = []
        value = None  # Terminal iteration initializes the continuation table.
        for d in range(self.depth, -1, -1):
            mass = self.mass[d]
            joint = (mass * prior[None, :, None]).sum(1)
            decision = (joint @ reward).argmax(1)
            terminal = (mass * reward.T[decision, None]).sum(2)
            chosen = np.full(len(mass), -1)
            if d < self.depth:
                parents, query = self.arcs[d]
                after = value.reshape(-1, 2, 2).sum(1) - spec[1] * mass[parents].sum(2)
                scores = after @ prior
                if rule == "information":
                    mixes = (self.mass[d + 1] * prior[None, :, None]).sum(1)
                    entropy = -xlogy(mixes, mixes / mixes.sum(1, keepdims=True)).sum(1)
                    scores = -entropy.reshape(-1, 2).sum(1)
                if rule == "calibration" and d == 0:
                    scores = np.where(query == 10, 1.0, -1.0)
                if rule == "static":
                    scores = (query == [0, 3, 6][d]).astype(float)
                width = 11 - d
                best = scores.reshape(-1, width).argmax(1)
                idx = np.arange(len(best)) * width + best
                use = (after[idx] @ prior > terminal @ prior + 1e-12) | fixed
                chosen = np.where(use, query[idx], -1)
                if lock is not None:
                    chosen = lock[d]
                    use = chosen >= 0
                    idx = np.arange(len(best)) * width + (
                        query.reshape(-1, width) == chosen[:, None]
                    ).argmax(1)
                terminal[use] = after[idx[use]]
            actions.append(chosen)
            decisions.append(decision)
            value = terminal
        return value[0], actions[::-1], decisions[::-1]

    def minimax(self, spec, fixed):
        # Dual minimization over orientation probabilities, then mix bracketing best responses.
        lo, hi = 0.0, 1.0
        for _ in range(26):
            mid = (lo + hi) / 2
            v = self.solve(spec, mid, fixed)[0]
            if v[0] > v[1]:
                hi = mid
            else:
                lo = mid
        a, b = (self.solve(spec, p, fixed) for p in (lo, hi))
        left, right = (v[0] - v[1] for v, _, _ in (a, b))
        prob = np.clip(right / (right - left), 0, 1) if right > left else 1.0
        return a, b, prob, mid


def execute(plan, bits):
    nodes = np.zeros(len(bits), int)
    history = np.full((len(bits), 3), -1, int)
    active = np.ones(len(bits), bool)
    result = np.zeros(len(bits), int)
    for d, policy in enumerate(plan[1]):
        rows = np.flatnonzero(active)
        q = policy[nodes[rows]]
        result[rows] = plan[2][d][nodes[rows]]
        active[rows] = q >= 0
        rows = rows[q >= 0]
        if len(rows):
            q = q[q >= 0]
            history[rows, d] = q
            offset = q - (history[rows, :d] < q[:, None]).sum(1)
            nodes[rows] = 2 * (nodes[rows] * (11 - d) + offset) + bits[rows, q]
    return np.column_stack((history, result))


def benchmark(cfg, stage):
    spec = cfg[stage]
    seed = spec["seed"] + 7000
    context, blocks, y, z = cube(1000, 123)
    read = blocks[np.arange(len(z)), context.argmax(1)]

    def classify(values):
        return ((values[:, None] - means()) ** 2).sum(-1).argmin(1)

    data = {"original": np.stack([y, z, context.argmax(1), classify(read), classify(blocks[:, 0])])}
    n = spec["cases"]
    context, blocks, y, z = cube(n, seed)
    rng = np.random.default_rng(seed + 1)
    positive = rng.random(n) < 0.7
    raw = blocks[np.arange(n), context.argmax(1)] > 0.5
    bits = np.column_stack((raw, rng.random(n) < 0.9)) ^ (~positive[:, None])
    data.update(bits=bits, y=y, positive=positive, route=context.argmax(1), actual_context=z)
    tree = Design()
    fixed = tree.minimax(SPECS["base"], False)
    toss = rng.random(n)

    def rollout(pair, obs):
        a, b, p, _ = pair
        return np.where((toss < p)[:, None], execute(a, obs), execute(b, obs))

    for key, s in SPECS.items():
        for force in (False, True):
            pair = tree.minimax(s, force)
            a, b, p, w = pair
            data[f"{key}_dual_{int(force)}"] = np.r_[p * a[0] + (1 - p) * b[0], p, w]
            data[key + ("_robust_fixed" if force else "_robust")] = rollout(pair, bits)
        data[key + "_frozen"] = rollout(fixed, bits)
        adapted = tuple(tree.solve(s, fixed[3], lock=plan[1]) for plan in fixed[:2])
        data[key + "_terminal"] = rollout((*adapted, *fixed[2:]), bits)
        for name, w, force, rule in [
            ("bayes", 0.7, False, "optimal"),
            ("bayes_fixed", 0.7, True, "optimal"),
            ("nominal", 1.0, False, "optimal"),
            ("information", 0.7, True, "information"),
            ("static", 0.7, True, "static"),
            ("calibrate", 0.7, True, "calibration"),
        ]:
            data[key + "_" + name] = execute(tree.solve(s, w, force, rule), bits)
        data[key + "_aware"] = np.where(
            positive[:, None], data[key + "_nominal"], execute(tree.solve(s, 0.0), bits)
        )
        data[key + "_stop"] = np.tile([-1, -1, -1, (pay(s).mean(0)).argmax()], (n, 1))
        data[key + "_conservative"] = np.tile([-1, -1, -1, 8], (n, 1))
        plan = tree.solve(s, 0.7, True)
        for d in range(3):
            plan[1][d][:] = np.where(~tree.seen[d])[1].reshape(len(tree.seen[d]), -1)[
                np.arange(len(tree.seen[d])), rng.integers(11 - d, size=len(tree.seen[d]))
            ]
        data[key + "_random"] = execute(plan, bits)
    for label, changed in [
        ("reversal", np.column_stack((~raw, rng.random(n) < 0.1))),
        ("omitted", bits.copy()),
        ("world", bits.copy()),
    ]:
        if label == "omitted":
            changed[:, :10] = ~raw
            changed[:, 10] = rng.random(n) < 0.9
        data[label + "_bits"] = changed
        data[label + "_target"] = (y + 1) % 8 if label == "world" else y
        data[label + "_bayes"] = execute(tree.solve(SPECS["base"], 0.7), changed)
        data[label + "_robust"] = rollout(fixed, changed)
    return data
