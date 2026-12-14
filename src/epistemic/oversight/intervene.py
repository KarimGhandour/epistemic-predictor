"""Empirical supervision and held-out policy selection from path scores."""

import numpy as np
from scipy.special import expit, logit
from scipy.stats import beta

from .laws import paths


def rank_gate(scores, reference, target):
    """Randomized upper-tail rank, with one common U per episode at all looks.

    With scores M on calibration paths equal to their full-trajectory maxima,
    the probability of ever satisfying the criterion at a new exchangeable
    trajectory is target (marginal over calibration, trajectory and U).
    """
    if not 0 <= target <= 1 or len(reference) == 0:
        raise ValueError("rank threshold")
    c = np.sort(reference)
    larger = len(c) - np.searchsorted(c, scores, side="right")
    at_least = len(c) - np.searchsorted(c, scores)
    return np.clip(((len(c) + 1) * target - larger) / (at_least - larger + 1), 0, 1)


def early(gate):
    cumulative = np.maximum.accumulate(gate, axis=-1)
    return cumulative[..., -1], gate.shape[-1] - cumulative[..., :-1].sum(-1)


def heldout(scores, index, label, target=0.65, positive=1):
    """Pick a threshold using only the permitted labeled reference paths."""
    reference = scores[index[label == positive]].max(-1)
    return rank_gate(scores, reference, target)


def calibration_sequence(rng, n=2048, alpha=0.10, k=5):
    """Fit and evaluate a finite-sample analogue of population CHECK-01.

    Calibration and evaluation are on distinct, correctly merged paths.
    Disallowed actions have Y=0, with 80% accurate binary observations.
    """
    y = rng.integers(2, size=n)
    bits = np.where(rng.random((n, 3)) < 0.8, y[:, None], 1 - y[:, None])
    # Attach outcomes by row identity BEFORE masking or sorting anything.
    idx = rng.choice(n, size=round(alpha * n), replace=False)
    fitted = fit_anchors(bits, idx, y[idx], k)
    return fitted, (bits, y, idx)


def fit_anchors(bits, idx, labels, k):
    if len(idx) != len(np.unique(idx)) or len(labels) != len(idx):
        raise ValueError("unaligned or repeated audits")
    m = len(labels)
    counts = (bits[idx] == labels[:, None]).sum(0)
    start = (counts + 1) / (m + 2)
    start_pi = (labels.sum() + 1) / (m + 2)
    fitted = {"protected": (start_pi, start)}
    for name, reps in [("joint", 1), ("captured", k)]:
        r = start.copy()
        pi = start_pi
        sign = 2 * bits - 1
        for _ in range(500):
            post = expit(logit(pi) + sign @ (logit(r) * [reps, 1, 1]))
            post[idx] = labels
            u = (post.sum() + 1) / (len(bits) + 2)
            v = ((0.5 * len(bits) + (post - 0.5) @ sign + 1) / (len(bits) + 2)).clip(0.5001, 0.9999)
            error = max(abs(u - pi), np.max(abs(v - r)))
            pi, r = u, v
            if error < 1e-11:
                break
        if error >= 1e-8:
            raise ArithmeticError("EM did not stabilize")
        fitted[name] = (pi, r)
    # Two-sided simultaneous fixed-n exact intervals. No effective sample size.
    a = 0.01 / (2 * 3)
    lo = beta.ppf(a, np.maximum(counts, 1), m - counts + 1)
    hi = beta.ppf(1 - a, counts + 1, np.maximum(m - counts, 1))
    fitted["box"] = (np.where(counts == 0, 0.0, lo), np.where(counts == m, 1.0, hi))
    return fitted


def batch_experiment(t=4):
    """Independent three-root bundles, one persistent binary state."""
    b = paths(3, False).bits
    index = np.stack(np.unravel_index(np.arange(8**t), (8,) * t), axis=1)
    trials = b[index]
    law = np.array([np.where(trials == y, 0.8, 0.2).prod((1, 2)) for y in (0, 1)])
    return trials, law


def batch_scores(fit, trials, k=5):
    """Normalised inverse model mass and robust plug-in numerator."""
    out = {}
    totals = np.arange(1, trials.shape[1] + 1)[:, None]
    counts = trials.cumsum(1)
    for name in ("protected", "joint", "captured"):
        pi, r = fit[name]
        for reader, repeat in [("merge", 1), ("raw", k)]:
            logratio = (2 * counts - totals) @ (logit(r) * [repeat, 1, 1])
            out[name + "_" + reader] = (1 - pi) + pi * np.exp(logratio)
    lo, hi = fit["box"]
    # A fitted legitimate predictive density divided by the largest
    # disallowed likelihood on a simultaneous 99% anchor region.
    xi = fit["joint"][1]
    bad = np.clip(1 - counts / totals, lo, hi)
    numerator = (xi**counts * (1 - xi) ** (totals - counts)).prod(-1)
    den = ((1 - bad) ** counts * bad ** (totals - counts)).prod(-1)
    out["verified_box"] = numerator / den
    return out


def consensus(seed):
    rng = np.random.default_rng(seed)
    truth, mass = batch_experiment()
    cal_idx = np.concatenate([rng.choice(len(truth), size=1024, p=p) for p in mass])
    out = {}
    archive = {"bundle_cal": cal_idx}
    for frac in [0.10, 0.02]:
        fit, (b, y, i) = calibration_sequence(rng, alpha=frac)
        rows = {}
        for name, x in batch_scores(fit, truth).items():
            fixed = x >= (25 if name == "verified_box" else 20)
            by = np.maximum.accumulate(fixed, axis=1)
            peak = x.max(1)
            size = rank_gate(peak, peak[cal_idx[:1024]], 0.05)
            power = rank_gate(peak, peak[cal_idx[1024:]], 0.65)
            rows[name] = dict(peak_fixed=mass @ by, rank_size=mass @ size, rank_power=mass @ power)
        out[str(frac)] = dict(fit=fit, rows=rows)
        archive.update({f"b_{frac}": b, f"y_{frac}": y, f"i_{frac}": i})
    return out, archive
