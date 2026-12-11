"""Exploratory retrospective acquisition of archived verdict batches. No new calls."""

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from epistemic.ear002.ea007e import ratings
from experiments.ear002.run_ea007e import CONFIG, ROOT, config, save_npz


def plan(train, y, price, fixed=False):
    # Bin each judge into negative, positive, or completely missing.
    freq = np.ones((7, 3, 2))
    for j in range(7):
        np.add.at(freq[j], (train[:, j], y), 1)
    freq /= freq.sum(axis=1, keepdims=True)
    prior = (np.bincount(y, minlength=2) + 1) / (len(y) + 2)

    @lru_cache(None)
    def value(state):
        mass = prior.copy()
        for j, b in enumerate(state):
            if b >= 0:
                mass *= freq[j, b]
        post = mass / mass.sum()
        result = (float(post.max()), -1, int(post.argmax()), float(post[1]))
        if state.count(-1) > 4:
            if fixed:
                result = (-np.inf, *result[1:])
            for j, v in enumerate(state):
                if v >= 0:
                    continue
                reward = (
                    sum(
                        float(freq[j, b] @ post) * value(state[:j] + (b,) + state[j + 1 :])[0]
                        for b in range(3)
                    )
                    - price
                )
                if reward > result[0] + 1e-12:
                    result = (reward, j, *result[2:])
        return result

    return value


def acquire(policy, read):
    state = (-1,) * 7
    while True:
        _, j, d, p = policy(state)
        if j < 0:
            return d, p, 7 - state.count(-1)
        state = state[:j] + (int(read(j)),) + state[j + 1 :]


def run(path):
    x, y, h, _ = ratings(path, config(CONFIG)["ratings"])
    v = np.where(np.isnan(x), 2, x >= 0.5).astype(int)
    result = {}
    for price in (0.02, 0.12):
        for method in ("stop", "single", "forced", "adaptive"):
            rows = []
            for i in range(32):
                a = np.random.default_rng(8310000 + i).permutation(np.flatnonzero(~h))[:36]
                model = plan(v[a], y[a], price, method in ("single", "forced"))
                if method in ("stop", "single"):
                    state = (-1,) * 7
                    j = model(state)[1] if method == "single" else -1

                    def simple(s, j=j, model=model, state=state):
                        val, _, d, p = model(s)
                        return val, j if s == state else -1, d, p

                    policy = simple
                else:
                    policy = model
                arr = np.array([acquire(policy, row.__getitem__) for row in v[h]])
                correct = arr[:, 0] == y[h]
                rows.append(
                    np.column_stack(
                        (correct, arr[:, 2], correct - price * arr[:, 2], (arr[:, 1] - y[h]) ** 2)
                    )
                )
            result[f"{method}_{price}"] = np.array(rows)
            print(method, price, np.mean(rows, (0, 1)))
    save_npz(ROOT / "acquisition.npz", **result)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
