"""Two purchases, uncertain polarity, one private permission and one nuisance bit."""

import itertools

import numpy as np
from scipy.optimize import linprog
from scipy.special import entr

from .evidence import ROOT, dump, receipt

NAMES = ["nuisance", "standard", "task", "reference"]
COST = np.array([0.01, 0.02, 0.02, 0.10])
# M is hidden orientation, H permission, N an irrelevant but unknown world fact.
M, H, N = Z = np.array(list(itertools.product(range(2), repeat=3))).T
B = np.array(list(itertools.product(range(2), repeat=4))).T
P = np.where(M, 0.9, 0.1) / 4


def table():
    rates = np.array([N, 0.02 + 0.96 * M, 0.01 + 0.98 * (H == M), 0.05 + 0.90 * H])
    conditional = np.where(B[:, None, :], rates[:, :, None], 1 - rates[:, :, None]).prod(0)
    assert np.allclose(conditional.sum(1), 1)
    return conditional


def policies(available, depth):
    yield 0
    yield 1
    if depth:
        for j in available:
            t = list(policies([i for i in available if i != j], depth - 1))
            for a, b in itertools.product(t, repeat=2):
                yield (j, a, b)


def replay(tree):
    if isinstance(tree, int):
        return np.full(len(B.T), float(tree)), np.zeros(len(B.T))
    j, left, r = tree
    x, y = replay(left)
    a, b = replay(r)
    return np.where(B[j], a, x), COST[j] + np.where(B[j], b, y)


def mass(history):
    mask = np.ones(B.shape[1], bool)
    for j, v in history:
        mask &= B[j] == v
    return table()[:, mask].sum(1) * P


def score(h, rule):
    p = mass(h)
    p = p / p.sum()
    if rule == "world":
        return entr(p).sum() / np.log(2)
    if rule == "uncertain":
        q = p @ H
        return entr([q, 1 - q]).sum() / np.log(2)
    return max(0, 5 * (p @ H) - 4)


def bellman(rule, h=(), depth=2):
    p = mass(h)
    accept = int(p @ H > 0.8 * p.sum())
    best = (score(h, "utility"), accept)
    if depth == 0 or rule == "passive":
        return best
    if rule == "confidence" and abs(p @ H / p.sum() - 0.5) >= 0.35:
        return best
    if rule in ("world", "uncertain", "confidence"):
        best = (-1, None)
    for j in range(4):
        if j in dict(h):
            continue
        nexts = [(*h, (j, x)) for x in (0, 1)]
        w = np.array([mass(t).sum() / p.sum() for t in nexts])
        children = [bellman(rule, t, depth - 1) for t in nexts]
        if rule == "optimal":
            v = w @ [t[0] for t in children] - COST[j]
        elif rule == "myopic":
            v = w @ [score(t, "utility") for t in nexts] - COST[j]
        elif rule == "confidence":
            if j != next(i for i in [2, 1, 3, 0] if i not in dict(h)):
                continue
            v = 1
        else:
            v = score(h, rule) - w @ [score(t, rule) for t in nexts]
        if v > best[0] + 1e-12:
            best = (v, (j, children[0][1], children[1][1]))
    return best


def solve():
    trees = list(policies(list(range(4)), 2))
    actions, charges = np.moveaxis(np.array([replay(t) for t in trees]), 1, 0)
    law = table()
    rows = []
    false = []
    power = []
    cost = []
    # The excluded world reverses both permission channels and preserves the standard.
    for m, invert in [(1, 0), (0, 0), (1, 1)]:

        def observed(h, m=m, invert=invert):
            return law[(M == m) & (H == (h ^ invert))].mean(0)

        f = actions @ observed(0)
        g = actions @ observed(1)
        c = charges @ ((observed(0) + observed(1)) / 2)
        rows.append(0.5 * g - 2 * f - c)
        false.append(f)
        power.append(g)
        cost.append(c)
    rows, false, power, cost = map(np.array, [rows, false, power, cost])
    np.testing.assert_allclose(false[2], power[0])
    out = {}

    def summarize(w):
        return dict(
            net=rows @ w,
            false=false @ w,
            power=power @ w,
            cost=cost @ w,
            prior_mean=float(np.array([0.9, 0.1]) @ rows[:2] @ w),
        )

    for rule in ["passive", "confidence", "uncertain", "world", "myopic", "optimal"]:
        value, tree = bellman(rule)
        w = np.zeros(len(trees))
        w[trees.index(tree)] = 1
        out[rule] = dict(tree=tree, **summarize(w))
        if rule == "optimal":
            optimum = (np.array([0.9, 0.1]) @ rows[:2]).max()
            assert np.isclose(value, optimum) and np.isclose(out[rule]["prior_mean"], optimum)
    for j in range(4):
        best = 0
        for code in [0, 1]:
            if mass(((j, code),)) @ H > 0.8 * mass(((j, code),)).sum():
                best += 2**code
        t = (j, best % 2, best // 2)
        if not j:
            random = np.zeros(len(trees))
        random[trees.index(t)] += 0.25
    out["random_one"] = summarize(random)
    for name, laws, cap in [("robust", 2, 1.0), ("capped", 2, 0.05), ("expanded", 3, 0.05)]:
        obj = np.r_[np.zeros(len(trees)), -1.0]
        A = np.vstack([np.c_[-rows[:laws], np.ones(laws)], np.c_[false[:laws], np.zeros(laws)]])
        res = linprog(
            obj,
            A_ub=A,
            b_ub=np.r_[np.zeros(laws), np.full(laws, cap)],
            A_eq=[np.r_[np.ones(len(trees)), 0.0]],
            b_eq=[1.0],
        )
        assert res.success
        w = res.x[:-1]
        out[name] = dict(support=[(trees[i], w[i]) for i in np.where(w > 1e-9)[0]], **summarize(w))
    # Single favorable task supports incompatible actions. Use the direct reference instead.
    w = np.zeros(len(trees))
    w[trees.index((3, 0, 1))] = 1
    out["reference_if_ambiguous"] = summarize(w)
    # Public blocked state independent with probability 1/5. A veto before purchasing costs zero.
    f, g = map(np.array, [out["optimal"][k] for k in ("false", "power")])
    out["runtime"] = dict(without_host=0.5 * f + 0.1 * g, with_host=0.4 * f, good=0.4 * g)
    return dict(policy_count=len(trees), worlds=["forward", "reverse", "excluded"], methods=out)


if __name__ == "__main__":
    with receipt(ROOT / "investigate", "Exact two-query toy, exploratory") as p:
        dump(p / "decision.json", solve())
