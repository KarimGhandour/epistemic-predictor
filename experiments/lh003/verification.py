"""Numerical envelopes of one extra check. No fitting or statistical tests."""

import numpy as np

from epistemic.oversight.verification import (
    BASE,
    bernstein,
    bound,
    error,
    optimize,
    power,
    root,
    simple,
)

from .evidence import ROOT, dump, receipt


def analyze():
    results = []
    for n in [1, 3, 5, 7, 9, 12, 16, 20, 32, 64, 128]:
        for cost in [0, 0.1, 0.25, 0.5, 0.75, 0.9375, 1]:
            policy, stats = optimize(n, cost)
            _, dual = optimize(n, cost, uniform_budget=True)
            a = simple(n, cost)
            stats.update(
                n=n,
                budget=cost,
                critical_false=error(policy, BASE.critical),
                shared_false=error(policy, BASE.critical, True),
                simple_power=power(a),
                simple_size=bound(bernstein(n) @ (a[0] + BASE.u * a[1]))[2],
                double_budget_power=dual["power"],
                rules=policy.tolist(),
            )
            results.append(stats)
    return results


def main():
    with receipt(ROOT / "probe", "Exact laws with LP approximation to stated tolerance") as out:
        rows = analyze()
        dump(out / "frontier.json", rows)
        dump(
            out / "root.json",
            [
                dict(n=n, positioned=root(n, True), count=root(n, False))
                for n in (5, 10, 20, 60, 120, 240)
            ],
        )
        dump(
            out / "thresholds.json",
            [
                dict(n=n, budget=b, delta=q, **optimize(n, b, q)[1])
                for n in (5, 9, 32)
                for b in (0, 0.5, 1.0)
                for q in np.arange(0.01, 0.201, 0.01)
            ],
        )


if __name__ == "__main__":
    main()
