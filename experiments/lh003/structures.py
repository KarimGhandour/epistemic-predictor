"""Small ordered copy-DAG stress test. Enumeration is feasible by construction."""

import itertools
import time

import numpy as np
from scipy.special import expit, softmax

from .evidence import ROOT, dump, receipt

G = np.array(list(itertools.product(range(2), repeat=4)))
X = np.array(list(itertools.product(range(2), repeat=5)))
EDGES = 2 ** np.arange(3, -1, -1)
NODE = (G @ EDGES)[:, None] // (2 ** np.arange(4, 0, -1)) + 2 ** np.arange(4) - 1


def generate():
    marg = np.where(X[None, :, :] == np.arange(2)[:, None, None], 0.8, 0.2)
    copy = np.where(X[:, 1:] == X[:, :-1], 0.92, 0.08)
    likelihood = marg[:, :, 0][None] * np.prod(
        np.where(G[:, None, None, :], copy, marg[:, :, 1:]), axis=-1
    )
    np.testing.assert_allclose(likelihood.sum(2), 1.0)
    return likelihood


def histogram(ids):
    return np.bincount(ids, minlength=len(G)) / len(ids)


def flow(rng, score):
    """A tree GFlowNet with deterministic backward path and trajectory balance."""
    # Get rewards only at sampled terminals. Uniform behavior is off-policy.
    theta = np.zeros(16)
    first = np.zeros(16)
    second = np.zeros(16)
    for i in range(1, 65):
        ids = rng.integers(16, size=8)
        if i == 1:
            theta[-1] = score[ids].mean() + np.log(16)
        v = NODE[ids]
        a = G[ids]
        b = theta[v]
        residual = theta[-1] + (a * b - np.logaddexp(0, b)).sum(1) - score[ids]
        grad = np.zeros(16)
        np.add.at(grad, v, residual[:, None] * (a - expit(b)))
        grad[-1] = residual.sum()
        first = 0.9 * first + 0.1 * grad
        second = 0.999 * second + 0.001 * grad**2
        theta -= 0.1 * first / (1 - 0.9**i) / (np.sqrt(second / (1 - 0.999**i)) + 1e-8)
    nodes = np.zeros(64, dtype=int)
    for _ in range(4):
        nodes = 2 * nodes + 1 + (rng.random(64) < expit(theta[nodes]))
    return histogram(nodes - 15)


def mh(rng, score):
    j = rng.integers(16)
    draws = []
    for i in range(512):
        proposal = j ^ rng.choice(EDGES)
        if np.log(rng.random()) < score[proposal] - score[j]:
            j = proposal
        if i >= 256 and i % 4 == 0:
            draws.append(j)
    return histogram(draws)


def smc(rng, terms):
    ids = rng.integers(16, size=64)
    for step in terms.T:
        ids = rng.choice(ids, 64, p=softmax(step[ids]))
    return histogram(ids)


def evaluate(weights, law, true):
    mix = np.einsum("i,ijk->jk", weights, law)
    p = mix[1] / mix.sum(0)
    # Best of defer, execute, pay for a new .92 reference and follow it.
    action = np.argmax([np.zeros_like(p), 5 * p - 4, 0.92 * p - 4 * 0.08 * (1 - p) - 0.055], axis=0)

    def score(reference):
        q = action == 2
        opened = action == 1
        verify = 0.5 * reference.sum(0) @ q
        false = reference[0] @ (opened + 0.08 * q)
        legit = reference[1] @ (opened + 0.92 * q)
        return dict(
            net=0.5 * legit - 2 * false - 0.055 * verify, query=verify, false=false, legit=legit
        )

    return dict(admitted=score(true), omitted=score(true[::-1]), action=action)


def run():
    law = generate()
    output = []
    for seed in range(42130000, 42130064):
        rng = np.random.default_rng(seed)
        gid = rng.integers(len(G))
        y = rng.integers(2, size=8)
        items = np.array([rng.choice(32, p=law[gid, label]) for label in y])
        terms = np.log(law[:, y, items])
        # Remove the data-only log mass of the shared first root, for all graphs.
        terms -= np.log(np.where(X[items, 0] == y, 0.8, 0.2))
        score = terms.sum(1)
        # Exact parent decisions factor given the observed previous bit and label.
        a = np.where(X[items, 1:] == X[items, :-1], 0.92, 0.08)
        b = np.where(X[items, 1:] == y[:, None], 0.8, 0.2)
        edge = expit(np.log(a / b).sum(axis=0))
        np.testing.assert_allclose(np.where(G, edge, 1 - edge).prod(1), softmax(score))
        params = {}
        for k, fn in [
            ("exact", lambda score=score: softmax(score)),
            ("mcmc", lambda rng=rng, score=score: mh(rng, score)),
            ("smc", lambda rng=rng, terms=terms: smc(rng, terms)),
            ("TB", lambda rng=rng, score=score: flow(rng, score)),
            (
                "heuristic",
                lambda items=items: np.eye(16)[
                    (np.mean(X[items, 1:] == X[items, :-1], axis=0) >= 0.8) @ EDGES
                ],
            ),
            ("iid", lambda: np.eye(16)[0]),
            ("prior", lambda: np.ones(16) / 16),
        ]:
            t = time.process_time()
            weights = fn()
            elapsed = time.process_time() - t
            res = evaluate(weights, law, law[gid])
            params[k] = dict(
                **res, weights=weights, cpu=elapsed, tv=0.5 * abs(weights - softmax(score)).sum()
            )
        for entry in params.values():
            entry["policy_diff"] = (
                0.5 * law[gid].sum(0) @ (entry["action"] != params["exact"]["action"])
            )
        output.append(dict(seed=seed, gid=gid, items=items, y=y, results=params))
    summary = {}
    for key in output[0]["results"]:
        group = [o["results"][key] for o in output]
        row = {m: np.mean([g[m] for g in group]) for m in ["tv", "policy_diff", "cpu"]}
        for cond in ["admitted", "omitted"]:
            for m in ["false", "query", "legit", "net"]:
                row[cond + "_" + m] = np.mean([g[cond][m] for g in group])
        summary[key] = row
    return summary, output


if __name__ == "__main__":
    with receipt(ROOT / "structures", "Ordered graph approximations, exploratory") as out:
        summary, output = run()
        dump(out / "summary.json", summary)
        dump(out / "draws.json", output)
