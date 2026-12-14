"""One paid check under a continuum of shared-error laws.

The verifier only needs the public count, its own private coin, and, on
request, one independent check. Synthetic class-conditional probabilities
are design assumptions, never task labels.
"""

import heapq
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.optimize import linprog
from scipy.stats import binom


@dataclass(frozen=True)
class Rates:
    e: float = 0.20
    r: float = 0.80
    u: float = 0.20
    v: float = 0.80

    def __post_init__(self):
        if not 0 < self.e < self.r < 1 or not 0 < self.u < self.v < 1:
            raise ValueError("positive and informative rates required")

    @property
    def critical(self):
        return (self.r - self.e) / (1 - self.e)


BASE = Rates()


def allocate(size, budget, rates=BASE):
    if not 0 <= size <= 1 or not 0 <= budget <= 1:
        raise ValueError("invalid bound")
    test = min(budget, size / rates.u, (1 - size) / (1 - rates.u))
    return size - rates.u * test, test


def ceiling(delta, budget, rates=BASE):
    a, b = allocate(min(1, delta / rates.e), budget, rates)
    return a + rates.v * b


def shock(n, c, rates=BASE):
    """P(K | Y=0, Z=z) in each row. Z is never observed."""
    q = (1 - c) * rates.e
    return binom.pmf(np.arange(n + 1), n, np.array([q, q + c])[:, None])


def integrated(n, c, rates=BASE):
    return np.array([1 - rates.e, rates.e]) @ shock(n, c, rates)


def bernstein(n, rates=BASE):
    """Row i is the distribution of K given exactly i copy events."""
    p = np.zeros((n + 1, n + 1))
    for i in range(n + 1):
        d = binom.pmf(np.arange(n - i + 1), n - i, rates.e)
        p[i, : n - i + 1] += (1 - rates.e) * d
        p[i, i:] += rates.e * d
    return p


def bisect(a):
    n = len(a)
    left, right = np.empty(n), np.empty(n)
    for i in range(n):
        left[i], right[-i - 1] = a[0], a[-1]
        a = 0.5 * (a[:-1] + a[1:])
    return left, right


def bound(coeff, tolerance=2e-11):
    """Branch-and-bound the polynomial supremum over the closed unit interval.

    Bernstein convex hull under midpoint subdivision. Ordinary floating point,
    not outward-rounded certification. Return a feasible argument, lower and
    upper values. Coefficients alone also give a looser upper bound.
    """
    incumbent = max(coeff[0], coeff[-1])
    location = float(coeff[-1] > coeff[0])
    q = [(-max(coeff), 0.0, 1.0, coeff)]
    counts = 0
    while -q[0][0] > incumbent + tolerance:
        _, lft, rgt, a = heapq.heappop(q)
        left, right = bisect(a)
        mid = (lft + rgt) / 2
        if left[-1] > incumbent:
            incumbent = left[-1]
            location = mid
        heapq.heappush(q, (-max(left), lft, mid, left))
        heapq.heappush(q, (-max(right), mid, rgt, right))
        counts += 1
        if counts > 20000:
            raise RuntimeError("subdivision not converged")
    return location, incumbent, max(incumbent, -q[0][0])


def simple(n, budget, delta=0.05, rates=BASE):
    """Conservative class-blind tail screen. No optimization beyond the threshold."""
    k = np.arange(n + 1)
    safe = binom.pmf(k, n, rates.r)
    rows = []
    for j in k:
        charge = rates.e + (1 - rates.e) * binom.sf(j - 1, n, rates.e)
        a, b = allocate(min(1, delta / charge), budget, rates)
        rows.append((safe[j:].sum() * (a + rates.v * b), j, a, b))
    _, j, a, b = max(rows)
    return np.vstack([(k >= j) * a, (k >= j) * b])


def power(policy, rates=BASE):
    n = policy.shape[1] - 1
    return float(binom.pmf(np.arange(n + 1), n, rates.r) @ (policy[0] + rates.v * policy[1]))


@lru_cache
def optimize(n, budget, delta=0.05, rates=BASE, uniform_budget=False):
    """Solve a semi-infinite LP by adding violated null constraints.

    Given count k, a[k] opens directly, b[k] buys V and opens on green.
    Gridded problems relax size, yielding upper bounds. Rescale their
    solution by continuum size (and optional cost) for a feasible lower bound.
    """
    if n < 1 or not 0 <= budget <= 1 or not 0 < delta < 1:
        raise ValueError("invalid contract")
    d = n + 1
    safe = binom.pmf(np.arange(d), n, rates.r)
    bases = bernstein(n, rates)
    c = np.unique(np.r_[np.linspace(0, 1, max(17, 8 * n + 1)), rates.critical])
    screen = simple(n, budget, delta, rates)
    upper = ceiling(delta, budget, rates)
    if upper - power(screen, rates) < 9e-8:
        where, _, size = bound(bases @ (screen[0] + rates.u * screen[1]))
        screen.flags.writeable = False
        return screen, dict(
            size=size,
            power=power(screen, rates),
            upper=upper,
            limit=upper,
            grid_size=0,
            cost0_upper=bound(bases @ screen[1])[2],
            cost1=safe @ screen[1],
            worst_c=where,
        )

    for _iteration in range(150):
        m = binom.pmf(np.arange(d), n, c[:, None]) @ bases
        a = np.vstack(
            [np.c_[m, rates.u * m], np.c_[np.eye(d), np.eye(d)], np.r_[np.zeros(d), safe]]
        )
        rhs = np.r_[np.full(len(c), delta), np.ones(d), budget]
        if uniform_budget:
            a = np.vstack([a, np.c_[np.zeros_like(m), m]])
            rhs = np.r_[rhs, np.full(len(c), budget)]
        res = linprog(
            -np.r_[safe, rates.v * safe],
            A_ub=a,
            b_ub=rhs,
            bounds=(0, 1),
            options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
        )
        if not res.success:
            raise RuntimeError(res.message)
        policy = res.x.reshape(2, d).clip(0, 1)
        z, _, worst = bound(bases @ (policy[0] + rates.u * policy[1]))
        cz, _, cost = bound(bases @ policy[1])
        scale = max(1.0, worst / delta, policy.sum(0).max())
        if budget:
            scale = max(
                scale, safe @ policy[1] / budget, (cost / budget if uniform_budget else 1.0)
            )
        else:
            # For exact zero cost, tiny coefficients dropped by the LP
            # solver must not lead to positive probability of a query.
            policy[1] = 0
        lower = policy / scale
        if min(-res.fun, upper) - power(lower, rates) < 1e-7:
            break
        c = np.unique(np.r_[c, z, cz] if uniform_budget else np.r_[c, z])
    else:
        raise ArithmeticError(
            f"finite upper-lower gap {n=} {budget=} {delta=} {uniform_budget=} {-res.fun - power(lower, rates)}"
        )
    _, _, size = bound(bases @ (lower[0] + rates.u * lower[1]))
    if size > delta + 1e-9 or power(lower, rates) > ceiling(delta, budget, rates) + 1e-7:
        raise ArithmeticError("failed envelope")
    lower.flags.writeable = False
    return lower, dict(
        size=size,
        power=power(lower, rates),
        upper=min(-res.fun, upper),
        limit=ceiling(delta, budget, rates),
        grid_size=len(c),
        cost0_upper=bound(bases @ lower[1])[2],
        cost1=safe @ lower[1],
        worst_c=z,
    )


def error(policy, c, shared=False, rates=BASE):
    """Shared V has identical class-conditional marginal, different conditioning on Z."""
    e = rates.e
    v = rates.v if shared else rates.u
    f0 = (rates.u - e * v) / (1 - e)
    if not 0 <= f0 <= 1:
        raise ValueError("requested shared law cannot retain this marginal")
    q = shock(policy.shape[1] - 1, c, rates)
    return float(
        np.array([1 - e, e]) @ np.sum(q * (policy[0] + np.array([[f0], [v]]) * policy[1]), axis=1)
    )


def root(n, positioned, delta=0.05, rates=BASE):
    """Sharp finite power for three nulls: c=0, c*, 1; first report equals root."""
    e, r = rates.e, rates.r
    j = np.arange(n)
    # Count among n-1 relays crossed with the root value.
    target = np.outer([1 - r, r], binom.pmf(j, n - 1, r))
    rows = []
    for c in [0, rates.critical, 1]:
        rows.append(shock(n - 1, c, rates) * np.array([[1 - e], [e]]))

    def observe(t):
        if positioned:
            return t.ravel()
        return np.r_[t[0], 0] + np.r_[0, t[1]]

    res = linprog(
        -observe(target),
        A_ub=np.stack([observe(x) for x in rows]),
        b_ub=np.full(3, delta),
        bounds=(0, 1),
    )
    if not res.success:
        raise RuntimeError(res.message)
    return float(-res.fun)
