"""Independent M1 likelihood replay. Pass Radar archive root."""

import sys
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from scipy.stats import multivariate_normal

from experiments.ear002.c2 import cross, out, rng, save


def draw(g, n):
    g.random(n)  # unused group
    y = g.random(n) < 0.35

    def bit():
        return y ^ (g.random(n) < 0.26)

    shared = bit()
    return y, np.column_stack(
        [bit()] + [np.where(g.random(n) < 0.75, shared, bit()) for _ in range(6)]
    ).astype(float)


def oracle(x):
    def joint(h):
        hit = np.where(h == x, 0.74, 0.26)
        return hit[:, 0] * sum(
            (0.74 if b == h else 0.26) * np.prod(0.75 * (x[:, 1:] == b) + 0.25 * hit[:, 1:], axis=1)
            for b in range(2)
        )

    a = 0.35 * joint(1)
    return a / (a + 0.65 * joint(0))


def replay(i, broken):
    g = rng(9114000 + i)
    y, x = draw(g, 400)
    target, test = draw(g, 800)
    idx = g.choice(400, 32, replace=False)
    anchors = np.sort(idx)
    labels = y[idx if broken else anchors].astype(float)
    train = x[anchors]
    prior = logit((labels.sum() + 1) / 34)

    def density(h):
        t = train[labels == h]
        m = t.mean(0)
        cov = (t - m).T @ (t - m) / len(t)
        reg = 0.85 * cov + 0.15 * np.diag(cov.diagonal().clip(0.001)) + 0.001 * np.eye(7)
        return multivariate_normal.logpdf(test, m, reg)

    gauss = expit(np.clip(prior + density(1) - density(0), -30, 30))
    u = np.delete(x, anchors, axis=0)
    w = labels
    for iteration in range(11):
        data = train if iteration == 0 else np.vstack([train, u])
        weights = np.stack([1 - w, w])
        probs = ((weights @ data + 1) / (weights.sum(1, keepdims=True) + 2)).clip(0.001, 0.999)
        bias = logit((1 + w.sum()) / (2 + len(w)))
        vec = np.diff(logit(probs), axis=0)[0]
        intercept = np.diff(np.log1p(-probs).sum(1))[0]
        evidence = test @ vec + intercept
        if iteration == 0:
            residual = train - probs[labels.astype(int)]
            r = np.nan_to_num(np.corrcoef(residual.T))[np.triu_indices(7, 1)].mean().clip(0, 0.95)
            atten = expit((prior + evidence / (1 + 6 * r)).clip(-25, 25))
            cut = expit((prior + evidence).clip(-25, 25))
        w = np.r_[labels, expit((bias + u @ vec + intercept).clip(-25, 25))]
    full = expit((bias + evidence).clip(-25, 25))
    return ((np.array([full, cut, gauss, atten, oracle(test)]) - target) ** 2).mean(1)


def run(root):
    a, b = np.array([[replay(i, broken) for i in range(64)] for broken in [False, True]])

    def contrast(v):
        return 2 * v[:, 1] - v[:, 0] - v[:, 2]

    ref = np.load(root / "results/EA-007F/f2_p2_vector.npz")["p2_diff_vec"]
    err = abs(contrast(a) - ref).max()
    assert err < 1e-7, err
    np.savez_compressed(out / "m1.npz", correct=a, fault=b)
    return dict(
        correct=a.mean(0).tolist(),
        fault=b.mean(0).tolist(),
        old=contrast(b).mean(),
        max_error=err,
        gap=cross((a[:, 3] - a[:, 4])[:, None], 9313000),
    )


if __name__ == "__main__":
    save("m1", lambda: run(Path(sys.argv[1])))
