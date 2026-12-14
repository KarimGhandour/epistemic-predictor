"""Evidence processes and stopping laws on finite observable trees."""

import numpy as np
from scipy.optimize import minimize_scalar

from .laws import expand, levels, ratio


def composite(bank, alt, branches):
    """Full-history supremum likelihood, local rectangular and local KL projection.

    For multi-outcome histories the two-law projection uses a scalar convex
    optimization. Projected factors are tested against each kernel and
    normalized upwards in the denominator to absorb numerical residuals.
    """
    a = levels(alt, branches)
    d = levels(bank, branches)
    maximum = [ratio(x, b.max(0)) for x, b in zip(a, d, strict=True)]
    rect = [np.ones(1)]
    ripr = [np.ones(1)]
    for i, k in enumerate(branches):
        q = ratio(a[i + 1].reshape(-1, k), a[i][:, None])
        laws = ratio(d[i + 1].reshape(len(bank), -1, k), d[i][:, :, None])
        m = laws.max(0)
        # No approval on an observation impossible under the whole bank
        # via local products. Distinct from positive/full-history evidence.
        rect_inc = np.divide(q, m, out=np.zeros_like(q), where=m > 0)
        rect.append((rect[-1][:, None] * rect_inc).ravel())
        if k == 2:
            valid = d[i] > 0
            u = laws[:, :, 1]
            hi = np.max(np.where(valid, u, 0), axis=0)
            lo = np.min(np.where(valid, u, 1), axis=0)
            b = np.clip(q[:, 1], lo, hi)
            center = np.stack([1 - b, b], axis=1)
        elif len(bank) == 2:
            uniq, idx = np.unique(
                np.round(np.c_[laws[0], laws[1], q], 13), axis=0, return_inverse=True
            )
            centers = []
            for z in uniq:
                left_vec, r, y = z.reshape(3, k)

                def neg_growth(w, left=left_vec, right=r, target=y):
                    return -np.log((w * left + (1 - w) * right).clip(1e-300)) @ target

                w = minimize_scalar(
                    neg_growth, bounds=(0, 1), method="bounded", options={"xatol": 1e-13}
                ).x
                centers.append(w * left_vec + (1 - w) * r)
            center = np.array(centers)[idx]
        else:
            raise ValueError("Use two kernels or a binary alphabet")
        f = np.divide(q, center, out=np.zeros_like(q), where=center > 0)
        f /= np.maximum(1, (laws * f[None, :, :]).sum(-1).max(0))[:, None]
        ripr.append((ripr[-1][:, None] * f).ravel())
    return dict(ui=maximum, rectangular=rect, projection=ripr)


def inverse_mass(model, branches, prior=0.5):
    """Normalized inverse posterior of 0, E=(1-prior)/P(0|prefix)."""
    return [ratio((1 - prior) * x[0] + prior * x[1], x[0]) for x in levels(model, branches)]


def first(events):
    """First look time, or zero if no crossing."""
    return (np.argmax(events, axis=1) + 1) * np.any(events, axis=1)


def stopped(x, pmf, threshold=20, *, strict=False):
    hits = x > threshold if strict else x >= threshold - 1e-11
    t = first(hits)
    dist = np.bincount(t, weights=pmf, minlength=x.shape[1] + 1)
    return dict(
        cross=pmf @ (t > 0),
        final=pmf @ hits[:, -1],
        stop_mass=dist.tolist(),
        mean_reads=pmf @ np.where(t > 0, t, x.shape[1]),
    )


def diagnose(process, true, branches, delta=0.05):
    """Assess conditional drift on every positive-probability node and actual crossing.

    For zero assigned mass under both models we choose E=0, recording
    that the process has left its declared support.
    """
    if not np.isclose(process[0][0], 1):
        raise ValueError("not normalized")
    p = levels(true, branches)
    worst = 0.0
    positive = []
    infinite_mass = 0.0
    for i, k in enumerate(branches):
        u = process[i + 1]
        a = p[i + 1] > 0
        infinite_mass = max(infinite_mass, float(p[i + 1][~np.isfinite(u)].sum()))
        s = np.multiply(p[i + 1], u, out=np.zeros_like(u), where=a).reshape(-1, k).sum(1)
        before = np.multiply(process[i], p[i], out=np.zeros_like(p[i]), where=p[i] > 0)
        with np.errstate(invalid="ignore"):
            drift = ratio(s, before)
        drift = np.where((p[i] > 0) & (np.isfinite(before)), drift, 0.0)
        worst = max(worst, drift.max())
        positive.append(float(p[i][drift > 1 + 1e-9].sum()))
    return dict(
        max_drift=float(worst) if np.isfinite(worst) else "infinite",
        singular_prefix_mass=infinite_mass,
        positive_drift_mass_by_step=positive,
        **stopped(expand(process), true, 1 / delta),
    )
