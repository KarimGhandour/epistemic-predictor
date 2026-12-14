"""Size-constrained tests of a proposed action, allowing dependence uncertainty."""

from itertools import product

import numpy as np
from scipy.optimize import linprog
from scipy.stats import binom


def laws(n, e=0.2, r=0.8):
    """Count laws, ordered from no green reports to n."""
    k = np.arange(n + 1)
    copy = np.zeros(n + 1)
    copy[[0, n]] = [1 - e, e]
    return binom.pmf(k, n, e), copy, binom.pmf(k, n, r)


def arbitrary_expectation(rule, e):
    """Upper concave envelope at mean n*e by enumerating one- and two-point laws."""
    n = len(rule) - 1
    m = e * n
    lo = np.arange(int(np.ceil(m)))[:, None]
    hi = np.arange(int(np.floor(m)) + 1, n + 1)[None, :]
    w = (m - lo) / (hi - lo)
    bound = ((1 - w) * rule[lo] + w * rule[hi]).max()
    if m == int(m):
        bound = max(bound, rule[int(m)])
    return float(bound)


def size(rule, lam, e=0.2):
    iid, copy, _ = laws(len(rule) - 1, e)
    return float((1 - lam) * max(iid @ rule, copy @ rule) + lam * arbitrary_expectation(rule, e))


def ceiling(lam, monotone, delta=0.05, e=0.2, r=0.8):
    factor = e * ((1 - lam) * monotone + lam / r)
    return min(1.0, delta / factor) if factor else 1.0


def optimal(n, lam, monotone, delta=0.05, e=0.2, r=0.8):
    """Symmetric primal decision LP with affine majorant dual for the moment problem.

    Variables: f(0..n), max ordinary size, intercept, slope on k/n.
    """
    if not 0 < delta < e < r < 1 or not 0 <= lam <= 1 or n < 1:
        raise ValueError("Require n>=1, 0<delta<e<r<1 and contamination in [0,1]")
    iid, copy, target = laws(n, e, r)
    k = np.arange(n + 1) / n
    rows = [np.r_[iid, -1, 0, 0], np.r_[copy, -1, 0, 0]]
    unit = np.eye(n + 1)
    rows.extend(np.c_[unit, k * 0, k * 0 - 1, -k])
    if monotone:
        rows.extend(np.c_[unit[:-1] - unit[1:], np.zeros((n, 3))])
    rows.append(np.r_[np.zeros(n + 1), 1 - lam, lam, lam * e])
    lp = linprog(
        np.r_[-target, 0, 0, 0],
        A_ub=rows,
        b_ub=np.r_[np.zeros(len(rows) - 1), delta],
        bounds=[(0, 1)] * (n + 2) + [(None, None)] * 2,
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
    )
    if not lp.success:
        raise RuntimeError(lp.message)
    rule = lp.x[: n + 1].clip(0, 1)
    if size(rule, lam, e) > delta + 1e-7 or -lp.fun > ceiling(lam, monotone, delta, e, r) + 1e-7:
        raise ArithmeticError("upper bound or size failed")
    return rule


def path_solution(n, lam, monotone, delta=0.05, e=0.2, r=0.8):
    """Independent small-n solution. No symmetry restriction, one moment per physical report."""
    paths = np.array(list(product([0, 1], repeat=n)))
    m = len(paths)
    if n > 8:
        raise ValueError("exact bit LP is for n<=8")
    alt = np.prod(np.where(paths, r, 1 - r), axis=1)
    iid = np.prod(np.where(paths, e, 1 - e), axis=1)
    copy = np.zeros(m)
    copy[[0, -1]] = 1 - e, e
    rows = [np.r_[(1 - lam) * u, lam, np.full(n, lam * e)] for u in (iid, copy)]
    rows.extend(np.c_[np.eye(m), -np.ones(m), -paths])
    if monotone:
        for i, x in enumerate(paths):
            for j in np.flatnonzero(x == 0):
                row = np.zeros(m + n + 1)
                row[i] = 1
                row[i + (1 << (n - j - 1))] = -1
                rows.append(row)
    lp = linprog(
        np.r_[-alt, np.zeros(n + 1)],
        A_ub=rows,
        b_ub=np.r_[delta, delta, np.zeros(len(rows) - 2)],
        bounds=[(0, 1)] * m + [(None, None)] * (n + 1),
    )
    if not lp.success:
        raise RuntimeError(lp.message)
    return float(-lp.fun)


def summary():
    results = []
    for n in (1, 2, 3, 4, 5, 6, 7, 8, 10, 16, 32, 64, 128, 256, 512):
        p0, pc, p1 = laws(n)
        for lam in (0.0, 0.05, 0.1, 0.2, 0.25, 0.4, 0.6, 0.8, 1.0):
            for mono in (False, True):
                rule = optimal(n, lam, mono)
                verify = path_solution(n, lam, mono) if n <= 6 else None
                if verify is not None and abs(verify - p1 @ rule) > 1e-7:
                    raise ArithmeticError("full paths disagree with count LP")
                results.append(
                    dict(
                        n=n,
                        lam=lam,
                        monotone=mono,
                        power=p1 @ rule,
                        path_check=verify,
                        size=size(rule, lam),
                        iid=p0 @ rule,
                        copy=pc @ rule,
                        least_favorable_moment=arbitrary_expectation(rule, 0.2),
                        copy_power=0.8 * rule[-1] + 0.2 * rule[0],
                        ceiling=ceiling(lam, mono),
                        policy=rule.tolist(),
                    )
                )
    return results
