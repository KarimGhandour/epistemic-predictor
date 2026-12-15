"""Distribution-free coupling of the extra test to the noisy-copy count.

No independence, conditional accuracy or orientation given the ordinary count
is assumed in either class. Separate marginal constraints in each world.
"""

import sys

import numpy as np
from scipy.optimize import linprog
from scipy.stats import binom

from epistemic.oversight.verification import bernstein

from .evidence import ROOT, dump, receipt


def asymptotic(u, v, budget=1.0, alpha=0.2, delta=0.05, dependent=True):
    if u > v:
        return asymptotic(1 - u, 1 - v, budget, alpha, delta, dependent)
    w = min(u / alpha, v) if dependent else u
    s = min(1, delta / alpha)
    if w == v or s == 1:
        return s
    return s + (v - w) * min(budget, s / w if w else 1, (1 - s) / (1 - w))


def adversary(p, u, diff):
    """Fill the upper u-quantile of score differences, splitting ties."""
    order = np.argsort(-diff)
    y = np.zeros_like(p)
    y[order] = np.minimum(p[order], np.maximum(0, u - np.r_[0.0, np.cumsum(p[order])[:-1]]))
    return y


def bisect(a):
    left, right = np.empty_like(a), np.empty_like(a)
    for i in range(len(a)):
        left[i], right[-1 - i] = a[0], a[-1]
        a = (a[1:] + a[:-1]) / 2
    return left, right


def separate(coef, u, x, tol=1e-8):
    """Enclose maximum over c using the dual marginal price.

    For each fixed price the dual objective is a Bernstein polynomial in c.
    A minimum of their upper bounds is valid even at a change of active price.
    """
    a, b, d = x
    diff = b - d
    price = diff[:, None]
    polys = coef @ (a + d + np.maximum(diff - price, 0)).T + u * price.T
    best = -1.0
    winner = None
    stack = [(coef, polys)]
    nodes = 0
    while stack:
        law, cur = stack.pop()
        nodes += 1
        if nodes > 100000:
            raise ArithmeticError("subdivision")
        for p in (law[0], law[-1]):
            y = adversary(p, u, diff)
            row = np.r_[p, y, p - y]
            obj = row @ x.ravel()
            if obj > best:
                best = obj
                winner = row
        if cur.max(axis=0).min() > best + tol:
            stack.extend(zip(bisect(law), bisect(cur), strict=True))
    return best, best + tol, winner, nodes


def finite(n, u, v, budget, delta=0.05):
    """Cutting planes on free approval, follow-green and follow-red per count."""
    k = n + 1
    law = bernstein(n)
    p = binom.pmf(np.arange(k), n, 0.8)
    rows = [np.r_[row, 0.0] for row in np.tile(np.eye(k), 3)]
    rows.append(np.r_[np.zeros(k), p, p, 0.0])
    caps = [1.0] * k + [budget]
    c = np.r_[np.zeros(3 * k), -1.0]
    for step in range(500):
        fit = linprog(
            c,
            A_ub=rows,
            b_ub=caps,
            bounds=(0.0, 1.0),
            method="highs",
            options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
        )
        if not fit.success:
            raise ArithmeticError(fit.message)
        x = fit.x[:-1].reshape(3, k)
        _, hi, row, nodes = separate(law, u, x)
        y = adversary(p, v, x[2] - x[1])
        safe = np.r_[p, y, p - y]
        power = safe @ x.ravel()
        scale = (
            min(
                1,
                delta / hi,
                1 / max(1, x.sum(axis=0).max()),
                budget / max(1e-20, p @ (x[1] + x[2])),
            )
            if budget
            else min(1, delta / hi, 1 / max(1, x.sum(axis=0).max()))
        )
        if fit.x[-1] - power * scale < 1e-6:
            assert np.all(x >= -1e-9) and p @ (x[1] + x[2]) * scale <= budget + 1e-8
            return dict(
                lower=power * scale,
                upper=fit.x[-1],
                size_upper=hi * scale,
                asymptote=asymptotic(u, v, budget),
                queries=p @ (x[1] + x[2]) * scale,
                policy=x * scale,
                iterations=step + 1,
                nodes=nodes,
            )
        rows.extend((np.r_[row, 0.0], np.r_[-safe, 1.0]))
        caps.extend([delta, 0.0])
    raise ArithmeticError("failed to enclose optimum")


def menu(grids, legit, plans, budget, null_budget=1.0, alpha=0.2, delta=0.05):
    """Solve the reduced LP. Each grid is one element of W."""
    f, g = plans
    constraints = np.vstack((alpha * grids @ f, alpha * grids @ g, legit @ g))
    result = linprog(
        -legit @ f,
        A_ub=constraints,
        b_ub=np.r_[np.full(len(grids), delta), np.full(len(grids), null_budget), budget],
        A_eq=np.ones((1, f.shape[1])),
        b_eq=[1.0],
        bounds=(0, 1),
    )
    if not result.success:
        raise ArithmeticError(result.message)
    return -result.fun, result.x


def vertices(marginal, alpha=0.2):
    """Vertices of the branch-capacity polytope for small full alphabets."""
    import itertools

    n = len(marginal)
    cap = np.minimum(1, np.asarray(marginal) / alpha)
    candidates = []
    for j in range(n):
        for bits in itertools.product([0, 1], repeat=n - 1):
            w = cap * np.insert(bits, j, 0)
            w[j] = 1 - w.sum()
            if 0 <= w[j] <= cap[j] + 1e-12:
                candidates.append(w)
    return np.unique(candidates, axis=0)


def controls():
    f = np.array([[0.0, 1.0, 0.0, 1.0], [0.0, 1.0, 1.0, 0.0]])
    g = np.array([[0.0, 0.0, 1.0, 1.0]] * 2)
    errors = []
    for u in [0, 0.02, 0.05, 0.1, 0.19, 0.2, 0.8, 0.99, 1]:
        for v in [0, 0.1, 0.8, 0.95, 1]:
            for b in [0, 0.2, 0.5, 1.0]:
                for dep in [False, True]:
                    p = np.array([1 - u, u])
                    W = vertices(p) if dep else p[None, :]
                    val, _ = menu(W, np.array([1 - v, v]), (f, g), b)
                    errors.append(abs(val - asymptotic(u, v, b, dependent=dep)))
    assert max(errors) < 1e-8
    return dict(cells=len(errors), max_abs=max(errors))


if __name__ == "__main__":
    if "check" in sys.argv:
        print(controls())
    else:
        with receipt(ROOT / "coupled", "finite arbitrary-coupling numerical enclosures") as out:
            dump(out / "controls.json", controls())
            dump(
                out / "values.json",
                [
                    dict(n=n, u=u, v=v, B=b, **finite(n, u, v, b))
                    for n in [1, 5, 9]
                    for u, v in [(0.2, 0.8), (0.02, 0.95), (0.05, 0.95), (0.1, 0.8)]
                    for b in [0.5, 1.0]
                ],
            )
