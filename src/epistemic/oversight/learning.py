"""Fitting and predicting on a finite tree. No simulator identifiers enter prediction."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit

from epistemic.worlds.schemas import ObservableBatch

from .laws import SAME, UNKNOWN, Mechanism, expand, kernel, levels, paths, probabilities

SPACE = paths()
BR = SPACE.branches
N = len(BR)
MODES = ("iid", "copy", "relay", "block")
TAGS = ("visible", "hidden", "mcar", "informative", "noisy")
COMPOSITION = dict(zip(MODES, (0.40, 0.22, 0.18, 0.20), strict=True))
VISIBILITY = dict(zip(TAGS, (0.25, 0.15, 0.30, 0.15, 0.15), strict=True))
AUDITS = 32


@dataclass(frozen=True)
class Sample:
    index: np.ndarray
    visible_index: np.ndarray
    label: np.ndarray


@lru_cache
def component(s, t):
    a = kernel(Mechanism(s, s, t))
    a.flags.writeable = False
    return a


def averaged(structures=COMPOSITION, tags=VISIBILITY):
    if not np.isclose(sum(structures.values()), 1) or not np.isclose(sum(tags.values()), 1):
        raise ValueError("weights must sum to one")
    return sum(u * v * component(s, t) for s, u in structures.items() for t, v in tags.items())


def encode(values, tags):
    if np.any(tags[:, 0] != 0):
        raise ValueError("the first slot is the reference source")
    return np.ravel_multi_index((values + 2 * tags).T, BR)


def sample(rng, n):
    """Draw the observable trajectory and its fully annotated training twin."""
    # The twin shares all bits. Neither view reveals structure IDs.
    y = rng.integers(2, size=n)
    st = rng.choice(MODES, n, p=list(COMPOSITION.values()))
    visibility = rng.choice(TAGS, n, p=list(VISIBILITY.values()))
    idx = np.zeros(n, dtype=np.int64)
    visible = np.zeros(n, dtype=np.int64)
    for s, t, target in product(MODES, TAGS, (0, 1)):
        use = np.flatnonzero((st == s) & (visibility == t) & (y == target))
        mass = component(s, t)[target]
        draw = rng.choice(len(mass), len(use), p=mass)
        idx[use] = draw
        known = np.zeros((len(use), N), dtype=int)
        if s in ("copy", "relay"):
            known[:, 1:] = SAME
        elif s == "block":
            known[:, 1:3] = SAME
        visible[use] = encode(SPACE.bits[draw], known)
    return Sample(idx, visible, y)


def history(rng):
    # Independent reference votes per reporting slot, unrelated to current facts.
    return rng.binomial(AUDITS, 0.8, size=N)


def prefix_index(indices):
    """Packed index in concatenated prefix arrays, one column per look."""
    num = np.cumprod(BR)
    offset = np.r_[0, num.cumsum()[:-1]]
    return indices[:, None] // (num[-1] // num) + offset


def prefix_batch(indices, depths, correct):
    """Every public field after the current time is padded, including lineage."""
    valid = np.arange(N) < depths[:, None]
    tag = SPACE.lineage[indices]
    slots = np.broadcast_to(np.arange(N), tag.shape)
    known = valid & (tag != UNKNOWN)
    cluster = np.where(tag == SAME, 0, slots)
    return ObservableBatch(
        world_ids=np.arange(len(valid)),
        claims=np.where(valid, SPACE.bits[indices], 0).astype(np.int8),
        mask=valid,
        source_ids=np.where(valid, slots, -1),
        history_correct=np.where(valid, correct, 0).astype(np.float32),
        history_total=(AUDITS * valid).astype(np.float32),
        observed_cluster_ids=np.where(valid, cluster, -1),
        # A common declared engineering default, not realized fidelity.
        observed_copy_probs=np.where(known, 0.95, 1.0).astype(np.float32),
        provenance_known=known,
        prior_pi=0.5,
        beta_alpha=1.0,
        beta_beta=1.0,
    )


def all_prefixes(correct):
    leaves = len(SPACE.bits)
    counts = np.cumprod(BR)
    return prefix_batch(
        np.concatenate([np.arange(c) * (leaves // c) for c in counts]),
        np.repeat(np.arange(1, N + 1), counts),
        correct,
    )


def fitted_law(data):
    """Finite latent structure model fit by observed-path likelihood.

    Fit the marginal from the first reading. Learn weights without access to
    the structure or tag mask process of individual rows. The family and
    nuisance constants are supplied, so this is a structural benchmark.
    """
    r = float(
        np.clip(
            (1 + np.sum(SPACE.bits[data.index, 0] == data.label)) / (len(data.label) + 2),
            0.51,
            0.92,
        )
    )
    a = np.stack([kernel(Mechanism(s, s, t, r)) for s, t in product(MODES, TAGS)])
    observed = np.bincount(data.index + len(SPACE.bits) * data.label, minlength=2 * len(SPACE.bits))
    support = observed > 0
    ll = a.reshape(len(a), -1)[:, support]
    w = np.full(len(a), 1 / len(a))
    for _step in range(1500):
        update = w * (ll @ (observed[support] / (w @ ll))) + 0.5
        update = update / update.sum()
        residual = float(abs(update - w).max())
        w = update
        if residual < 1e-8:
            break
    return np.einsum("i,ijk->jk", w, a), dict(
        r=r, weights=w.tolist(), steps=_step + 1, residual=residual
    )


def ridge(x, y, penalty=2.0, bounds=None):
    """Binary logistic regression, integrated over repeated feature rows."""

    def value(b):
        z = x @ b
        return (
            (np.logaddexp(0, z) - y * z).sum() + 0.5 * penalty * (b @ b),
            x.T @ (expit(z) - y) + penalty * b,
        )

    res = minimize(
        value,
        np.zeros(x.shape[1]),
        method="L-BFGS-B",
        bounds=bounds,
        jac=True,
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    if not res.success:
        raise RuntimeError(res.message)
    return res.x


def design(obs):
    """Signed summaries with interactions for agreement and observed origin."""
    sign = (2.0 * obs.claims - 1) * obs.mask
    first = sign[:, 0]
    same = (obs.observed_cluster_ids == 0) & obs.mask
    growing = obs.mask.sum(1)
    missing = obs.mask & ~obs.provenance_known
    new = obs.mask & ~same & ~missing
    stats = [first, sign.sum(1)]
    sizes = [np.ones(len(first)), growing]
    for flags in (same, new, missing, obs.mask):
        votes = (flags * sign).sum(1)
        size = flags.sum(1)
        stats.extend([votes, np.sign(votes), np.divide(votes, np.maximum(size, 1))])
        sizes.extend([size, abs(votes), size == abs(votes), size - abs(votes)])
    u = np.stack(stats, axis=1)
    v = np.stack(sizes, axis=1)
    return np.c_[u, (u[:, :, None] * v[:, None, :]).reshape(len(first), -1) / 4]


def beta_design(p):
    x = p.clip(1e-10, 1 - 1e-10)
    return np.stack([np.log(x), -np.log1p(-x), np.ones_like(x)], axis=-1)


def calibrate(p, y):
    """Temperature and monotone beta calibration; same reference rows."""
    z = logit(p.clip(1e-10, 1 - 1e-10))
    a = minimize_scalar(
        lambda t: (np.logaddexp(0, t * z) - y * t * z).sum(), method="bounded", bounds=(0.01, 6)
    ).x
    b = ridge(beta_design(p), y, 0.01, bounds=[(0, None), (0, None), (None, None)])
    return a, b


def stacking(pred, y):
    """Minimize held-out log loss over the probability simplex."""
    a = np.where(y[:, None], pred, 1 - pred).clip(1e-12)
    k = a.shape[1]

    def fun(w):
        z = (a @ w).clip(1e-12)
        return -np.log(z).mean(), -np.mean(a / z[:, None], axis=0)

    res = minimize(
        fun,
        np.ones(k) / k,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(k)}],
        options={"ftol": 1e-12, "maxiter": 300},
    )
    if not res.success:
        raise RuntimeError(res.message)
    return res.x.clip(0, 1) / res.x.clip(0, 1).sum()


def pack(table):
    """Extract one value per distinct observed prefix and assert causal equivalence."""
    out = np.concatenate([table[:: len(table) // u, i] for i, u in enumerate(np.cumprod(BR))])
    if not np.allclose(out[prefix_index(np.arange(len(table)))], table, rtol=0, atol=1e-12):
        raise ValueError("future observation leakage")
    return out


def fitted_tables(data, correct, obs):
    """All classical non-neural scores on unique prefixes."""
    p = SPACE
    first = p.bits[data.index, 0] == data.label
    q = float((1 + first.sum()) / (len(first) + 2))
    signs = (2 * p.bits - 1) * logit(q)
    raw = np.cumsum(signs, axis=1)
    merged = np.cumsum(signs * (p.lineage != SAME), axis=1)
    law, meta = fitted_law(data)
    design_all = design(obs)
    idx = prefix_index(data.index).ravel()
    signed = 2 * np.repeat(data.label, N) - 1
    # Class reflection makes repeated (x,y) disagreement rows unnecessary.
    count = np.bincount(idx, minlength=len(design_all))
    sums = np.bincount(idx, weights=(1 + signed) / 2, minlength=len(design_all))
    counts = np.stack([sums, count - sums])
    i, _ = np.nonzero(counts)

    def objective(param):
        x = design_all @ param
        b = 2.0
        return (
            (count * np.logaddexp(0, x) - sums * x).sum() + 0.5 * b * (param @ param),
            design_all.T @ (count * expit(x) - sums) + b * param,
        )

    res = minimize(
        objective,
        np.zeros(design_all.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 3000, "ftol": 1e-10},
    )
    if not res.success:
        raise RuntimeError(res.message)
    meta.update(logistic_coef=res.x.tolist(), history=correct.tolist(), nonempty_cells=len(i))
    return dict(
        raw=pack(expit(raw)),
        merge=pack(expit(merged)),
        averaged=pack(expit(raw / np.arange(1, N + 1))),
        attenuation=pack(expit(raw / (1 + 0.40 * np.arange(N)))),
        fitted=pack(probabilities(law, BR)),
        logistic=expit(design_all @ res.x),
    ), meta


def adjust(tables, data):
    idx = prefix_index(data.index).ravel()
    labels = np.repeat(data.label, N)
    params = {}
    for name in ("raw", "merge", "M2mixed", "logistic", "fitted"):
        base = tables[name]
        a, b = calibrate(base[idx], labels)
        tables[name + "_temp"] = expit(logit(base.clip(1e-10, 1 - 1e-10)) * a)
        tables[name + "_beta"] = expit(beta_design(base) @ b)
        params[name] = dict(inv_temp=a, beta=b.tolist())
    models = [
        "raw",
        "merge",
        "averaged",
        "attenuation",
        "B5fit",
        "B6",
        "M1drop",
        "M2mixed",
        "M2visible",
        "logistic",
        "fitted",
    ]
    x = np.stack([tables[m] for m in models], axis=1)
    w = stacking(x[idx], labels)
    tables["stack"] = x @ w
    params.update(stack=dict(zip(models, w.tolist(), strict=True)))
    return params


def full_scores(packed):
    return packed[..., prefix_index(np.arange(len(SPACE.bits)))]


def structural_scores():
    bank = averaged()
    z = expand(levels(bank, BR))
    return pack(probabilities(bank, BR)), z
