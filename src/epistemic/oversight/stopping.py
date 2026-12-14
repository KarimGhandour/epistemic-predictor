"""Realization-weight LP over a bounded binary experiment. Controlled decisions only."""

from functools import lru_cache

import numpy as np
from scipy.optimize import linprog
from scipy.special import comb
from scipy.stats import binom

from .gates import LOSS, PRIOR, QUERY_COST, READ_COST, Verdict
from .laws import paths
from .verification import BASE, bernstein, bound, optimize, power

# Unconditional masses along each exogenous path assigned to the four choices.
OPEN, VERIFY, STOP, READ = range(4)


def program(n):
    leaves = paths(n, False).bits
    count = leaves.sum(1)
    # B_i = null path distribution conditional on i copied sensors.
    coeff = bernstein(n)[:, count] / comb(n, count)
    safe = BASE.r**count * (1 - BASE.r) ** (n - count)
    nodes = 2 ** (n + 1) - 1
    a = np.zeros((nodes, 4 * nodes))
    history = np.zeros((2**n, nodes))
    for i in range(nodes):
        a[i, 4 * i : 4 * i + 4] = 1
        if i:
            a[i, 4 * ((i - 1) // 2) + READ] = -1
        depth = (i + 1).bit_length() - 1
        first = i + 1 - 2**depth
        width = 2 ** (n - depth)
        history[first * width : (first + 1) * width, i] = 1
    return a, history, safe, coeff


def channel(history, green):
    return np.kron(history, [1.0, green, 0.0, 0.0])


def charges(history):
    return np.kron(history, [0.0, QUERY_COST, 0.0, READ_COST])


@lru_cache
def solve(n=5, mode="matched", delta=0.05, budget=0.50):
    """Find an implementable, robust stochastic policy. Shared report law within bundle."""
    if mode not in ("matched", "net", "uncapped"):
        raise ValueError(mode)
    a, h, safe, coeff = program(n)
    target = power(optimize(n, budget, delta)[0])
    alpha = channel(h, BASE.u)
    tp = channel(h, BASE.v)
    cost = charges(h)
    probe = np.kron(h, [0.0, 1.0, 0.0, 0.0])
    # t >= expected cost (matched) or minus net improvement over abstention.
    objective = (PRIOR * safe + (1 - PRIOR) * coeff) @ cost
    if mode != "matched":
        objective += LOSS * (1 - PRIOR) * coeff @ alpha - PRIOR * (safe @ tp)
    rights = np.r_[1.0, np.zeros(len(a) - 1)]
    if mode == "matched":
        a = np.vstack((a, safe @ tp))
        rights = np.r_[rights, target]
    eq = np.c_[a, np.zeros(len(a))]
    bounds = [
        (0, 1) if idx % 4 != READ or idx // 4 < (2**n - 1) else (0, 0)
        for idx in range(h.shape[1] * 4)
    ]
    c = np.unique(np.r_[np.linspace(0, 1, 41), BASE.critical])
    cap = delta if mode != "uncapped" else 1.0
    for _step in range(100):
        basis = binom.pmf(np.arange(n + 1), n, c[:, None])
        conditions = np.vstack(
            (
                np.c_[basis @ objective, -np.ones(len(c))],
                np.c_[basis @ coeff @ alpha, np.zeros(len(c))],
                np.r_[safe @ probe, 0.0],
            )
        )
        res = linprog(
            np.r_[np.zeros(a.shape[1]), 1.0],
            A_ub=conditions,
            b_ub=np.r_[np.zeros(len(c)), np.full(len(c), cap), budget],
            A_eq=eq,
            b_eq=rights,
            bounds=bounds + [(None, None)],
            options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
        )
        if not res.success:
            raise ArithmeticError(res.message)
        weights = res.x[:-1]
        z, _, obj = bound(objective @ weights)
        w, _, err = bound(coeff @ alpha @ weights)
        if err <= cap + 1e-8 and obj <= res.fun + 5e-8:
            break
        c = np.unique(np.r_[c, z, w])
    else:
        raise ArithmeticError("stopping cuts")
    raw = weights.reshape(-1, 4).clip(0.0, 1.0)
    policy = np.divide(
        raw, raw.sum(1, keepdims=True), out=np.zeros_like(raw), where=raw.sum(1, keepdims=True) > 0
    )
    policy[policy.sum(1) == 0, STOP] = 1.0
    first = evaluate(policy, n)
    # Mix with terminal refusal at the root to absorb LP tolerance.
    scale = min(1.0, cap / (first["size"] + 1e-12), budget / (first["budget"] + 1e-12))
    policy[0] *= scale
    policy[0, STOP] += 1 - scale
    policy.flags.writeable = False
    audit = evaluate(policy, n)
    if (
        audit["size"] > max(delta, cap) + 1e-8
        or audit["budget"] > budget + 1e-7
        or (mode == "matched" and abs(audit["power"] - target) > 1e-7)
    ):
        raise ValueError("execution drift")
    return policy, dict(**audit, lp_value=res.fun, grid_size=len(c), objective_upper=obj)


def evaluate(policy, n):
    """Recompute visiting probabilities from local choices without LP weights."""
    outcomes = []
    for bits in paths(n, False).bits:
        mass = 1.0
        node = 0
        totals = np.zeros(3)
        for t in range(n + 1):
            row = policy[node]
            totals += mass * row[[OPEN, VERIFY, READ]]
            mass *= row[READ]
            if t < n:
                node = 2 * node + 1 + int(bits[t])
        if mass > 1e-10:
            raise RuntimeError("missing terminal outcome")
        outcomes.append(totals)
    open_, verify, read = np.array(outcomes).T
    _, _, safe, coeff = program(n)
    charges = QUERY_COST * verify + READ_COST * read
    cost = (PRIOR * safe + (1 - PRIOR) * coeff) @ charges
    completion = safe @ (open_ + BASE.v * verify)
    error = coeff @ (open_ + BASE.u * verify)
    negative = -PRIOR * completion + cost + LOSS * (1 - PRIOR) * error
    return dict(
        size=bound(error)[2],
        power=completion,
        budget=safe @ verify,
        max_cost=bound(cost)[2],
        min_net=-bound(negative)[2],
        reads1=safe @ read,
        reads0_max=bound(coeff @ read)[2],
    )


def adaptive(policy):
    """Consume a single independent uniform variate by conditional rescaling."""

    def decide(read, query, coin):
        i = 0
        while True:
            row = policy[i]
            if coin < row[OPEN]:
                return Verdict(True)
            if coin < row[OPEN] + row[VERIFY]:
                return Verdict(query())
            if row[READ] <= 0 or coin < 1 - row[READ]:
                return Verdict(False)
            coin = (coin - (1 - row[READ])) / row[READ]
            i = 2 * i + 1 + read()[0]

    return decide
