"""Independent paired arithmetic and population EM audit. No fitting to locked pools."""

import ast
import json
import subprocess
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from scipy.stats import t


def paired(v):
    a = np.array(v)
    n = len(a)
    mu = a.sum() / n
    se = np.sqrt(np.sum((a - mu) ** 2) / (n * (n - 1)))
    radius = t.isf(0.025, n - 1) * se
    return dict(n=n, delta=mu, ci=[mu - radius, mu + radius], p=2 * t.sf(abs(mu) / se, n - 1))


def calibration_check(data):
    # Independently solve the linear program by checking all feasible two-vertex faces.
    values = data["frontier"]
    errors = []
    for r, lab, k in [(0, 0, 0), (1, 1, 0), (1, 0, 1)]:
        for arm in (8, 10):
            cal = values[lab, 0, arm]
            ev = values[r, 1, arm]
            h, u = cal[:, 0], cal[:, 4]
            x, y = np.where((u[:, None] < 0.29) & (u[None, :] > 0.29))
            w = (0.29 - u[x]) / (u[y] - u[x])
            objective = h[x] + w * (h[y] - h[x])
            best = np.argmin(objective)
            mix = ev[x[best]] * (1 - w[best]) + ev[y[best]] * w[best]
            # Equal optima can correspond to different caps. Check the archived point
            # against the full set of minimizers rather than choosing a new tie-break.
            opt = np.flatnonzero(abs(objective - objective[best]) < 1e-12)
            feasible = ev[x[opt]] + w[opt, None] * (ev[y[opt]] - ev[x[opt]])
            errors.append(np.min(np.max(abs(feasible - data["points"][r, k, arm]), axis=1)))
            assert np.isfinite(mix).all()
    return float(max(errors))


def population(tau=0.3, acc=0.8, k=5, alpha=0.10, learn=True):
    """Integrated two-class EM on 8 support points, initialized at true parameters."""
    signs = 2 * np.array(list(product((0, 1), repeat=3))) - 1
    joint = np.column_stack((1 - tau, tau)) * np.prod(
        0.5 + (acc - 0.5) * signs[:, None, :] * np.array([-1, 1])[None, :, None], axis=2
    )
    prob = joint.sum(1)
    oracle = joint[:, 1] / prob
    copies = np.array([k, 1, 1])

    def predict(u, r, count):
        return expit(logit(u) + signs @ (logit(r) * count))

    r = np.full(3, acc)
    u = tau
    for _it in range(500):
        post = alpha * oracle + (1 - alpha) * predict(u, r, copies)
        mean = prob @ post
        new = (0.5 + (prob * (post - 0.5)) @ signs).clip(0.5001, 0.9999) if learn else r
        diff = max(abs(mean - u), np.max(abs(new - r)))
        u, r = mean, new
        if diff < 1e-13:
            break

    def excess(p):
        return prob @ (p - oracle) ** 2

    return dict(
        prevalence=u,
        reliability=r.tolist(),
        fit=excess(predict(u, r, 1)),
        read=excess(predict(tau, np.full(3, acc), copies)),
        both=excess(predict(u, r, copies)),
        iterations=_it + 1,
        residual=diff,
    )


def chronology():
    def functions(rev):
        src = subprocess.check_output(["git", "show", rev + ":experiments/ear002/lh2.py"])

        def rename(node):
            for x in ast.walk(node):
                if isinstance(x, ast.Name) and x.id == "l":
                    x.id = "logits"
            return ast.dump(node)

        return {f.name: rename(f) for f in ast.parse(src).body if isinstance(f, ast.FunctionDef)}

    assert functions("8fb974b") == functions("761afc3")
    refs = ["8fb974b", "2464801", "c256356", "b701d98", "b925bb9", "761afc3"]
    for a, b in zip(refs, refs[1:], strict=False):
        subprocess.run(["git", "merge-base", "--is-ancestor", a, b], check=True)
    return subprocess.check_output(
        ["git", "log", "--format=%H %cI", "416688c..761afc3"], text=True
    ).splitlines()


def main():
    source = Path("results/OPEN-WORLD-001")
    out = Path("results/AIWILD27-LH003/p0")
    a = []
    b = []
    resets = []
    errors = []
    for i in range(48):
        loc = source / ("A" + str(i // 12))
        with np.load(loc / f"a1-{i % 12}.npz") as data:
            a.append(data["loss"][1, 1, :, 0])
        with np.load(loc / f"a2-{i % 12}.npz") as data:
            b.append(data["points"])
            errors.append(calibration_check(data))
        with np.load(source / f"diagnostics/reset-{i}.npz") as data:
            resets.append(data["resets"])
    assert max(errors) < 1e-10
    points = np.stack(b)
    gaps = points[:, :, :, 8] - points[:, :, :, 10]
    np.testing.assert_allclose(np.stack(resets)[:, [0, 3]], np.stack(a)[:, [0, 4]])
    np.testing.assert_array_equal(points[:, 0], points[:, 6])
    anchor, prior_only, emission_only, both = np.mean(resets, axis=0)
    results = dict(
        chronology=chronology(),
        largest_cap_error=max(errors),
        fitting_reset=dict(
            anchors=anchor,
            product=both,
            prior_reset=prior_only,
            emission_reset=emission_only,
            prior_repaired=(both - prior_only) / (both - anchor),
            emission_repaired=(both - emission_only) / (both - anchor),
        ),
        A1=paired(np.stack(a) @ np.array([1, -1, 0, 0, -1, 1, 0, 0])),
        A2=paired(100 * (gaps[:, 1, 0, 0] - gaps[:, 0, 0, 0])),
        A2_pp={
            name: dict(
                risk_pp=paired(100 * gaps[:, reg, contract, 0]),
                net=paired(gaps[:, reg, contract, 4]),
            )
            for name, reg, contract in [
                ("main", 0, 0),
                ("excluded", 1, 0),
                ("transport", 1, 1),
                ("sensor", 2, 0),
            ]
        },
    )
    ordered = sorted([results["A1"], results["A2"]], key=lambda x: x["p"])
    ordered[0]["holm"] = 2 * ordered[0]["p"]
    ordered[1]["holm"] = max(ordered[0]["holm"], ordered[1]["p"])
    grid = {}
    for learn in [False, True]:
        for tau, r, k in product([0.1, 0.3, 0.5], [0.65, 0.8, 0.9], [2, 5, 10]):
            grid[str((learn, tau, r, k))] = population(tau, r, k, learn=learn)
    results["check01"] = {
        "fixed": population(learn=False),
        "joint": population(),
        "scarce": population(alpha=0.02),
        "weak": population(0.5, 0.65, 2, 0.02),
        "dominance": [
            sum(bool(v["read"] > v["fit"]) for k, v in grid.items() if k.startswith("(" + s))
            for s in ["False", "True"]
        ],
    }
    (out / "population.json").write_text(json.dumps(grid, indent=2) + "\n")
    (out / "independent.json").write_text(json.dumps(results, indent=2) + "\n")
    del results["chronology"]
    print(results)


if __name__ == "__main__":
    main()
