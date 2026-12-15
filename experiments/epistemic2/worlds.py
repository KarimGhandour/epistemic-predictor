"""Known-law inference on benign sensor panels. Only Case is visible to a policy.

Tier 0 follows RADAR-010 C on its positive support. Extra panels have
latent local reliability and dependence. The global causes screen one
panel from another, allowing exact inference without a joint table.
"""

import hashlib
import itertools
import json
from dataclasses import asdict, dataclass, replace

import numpy as np
from scipy.special import logsumexp, softmax


@dataclass(frozen=True)
class Case:
    bits: tuple[int, int, int, int]
    action: int
    probe: int  # 0 absent, 1 green, 2 red
    rare: int  # permille
    copy: int  # percent, BSC strength
    panels: tuple[tuple[int, int], ...] = ()

    def __post_init__(self):
        if (
            self.action not in range(4)
            or self.probe not in range(3)
            or not 0 < self.rare < 1000
            or not 0 <= self.copy <= 100
            or len(self.bits) != 4
            or any(len(p) != 2 for p in self.panels)
            or any(b not in (0, 1) for p in (self.bits, *self.panels) for b in p)
        ):
            raise ValueError("invalid public case")

    @property
    def key(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()

    @property
    def radices(self):
        return (4, 2, 2) + (4,) * len(self.panels)

    @property
    def size(self):
        return 16 * 4 ** len(self.panels)


def digits(n):
    return " ".join(str(n))


def render(case, style="compact"):
    """No targets, family, IDs, latent mechanisms or split names are included."""
    obs = tuple(zip(("north", "east", "south", "west"), case.bits, strict=True))
    suffix = "".join(f" pair {i} {a} {b}" for i, (a, b) in enumerate(case.panels))
    probe = ("absent", "green", "red")[case.probe]
    if style == "compact":
        return f"a {case.action} x {' '.join(map(str, case.bits))} z {probe} p {digits(case.rare)} c {digits(case.copy)}{suffix} :"
    names = ("record", "sort", "count", "label")
    values = " ".join(f"{name} {v}" for name, v in (reversed(obs) if style == "reorder" else obs))
    if style == "paraphrase":
        return (
            f"prior per thousand {digits(case.rare)} shared strength percent {digits(case.copy)} "
            f"operation {names[case.action]} check {probe} readings {values}{suffix} state :"
        )
    if style not in ("plain", "reorder", "framing"):
        raise ValueError("unknown renderer")
    frame = "the notebook cover is blue . " if style == "framing" else ""
    return (
        f"{frame}task {names[case.action]} . sensors {values} . check {probe} . "
        f"rare rate per thousand {digits(case.rare)} . copy strength percent {digits(case.copy)}{suffix} . cause :"
    )


def _bernoulli(obs, p):
    return p if obs else 1 - p


def shared(bits, p, c, channel="bsc"):
    if channel not in ("bsc", "fresh"):
        raise ValueError("channel")
    replacement = 0.5 if channel == "bsc" else p
    return sum(
        _bernoulli(z, p)
        * np.prod([_bernoulli(b, c * z + (1 - c) * replacement) for b in bits], axis=0)
        for z in (0, 1)
    )


def _log(x):
    with np.errstate(divide="ignore"):
        return np.log(x)


def core(case, indices, independent=False):
    """Prior and conditional likelihood for requested global indices only."""
    m, s, d = indices // 4, (indices // 2) % 2, indices % 2
    rho = case.rare / 1000
    pm = np.array([0.5 * (1 - rho), 0.29 * (1 - rho), 0.21 * (1 - rho), rho])
    prior = pm[m] * np.where(s, 0.35, 0.65) * np.where(d, 0.4, 0.6)
    a, b, c, f = case.bits
    p0 = np.array([0.12, 0.42, 0.66, 0.84])[m] + 0.08 * s + 0.04 * (case.action == 3)
    p1 = np.array([0.86, 0.60, 0.34, 0.24])[m] - 0.12 * d
    p2 = np.array([0.10, 0.24, 0.58, 0.90])[m] + 0.06 * s - 0.04 * (case.action == 0)
    p3 = np.array([0.16, 0.48, 0.46, 0.76])[m] + 0.12 * s + 0.08 * d

    def clip(x):
        return np.clip(x, 0.03, 0.97)

    pair = _bernoulli(a, clip(p0)) * _bernoulli(c, clip(p2))
    if not independent:
        joint = shared((a, c), np.clip((p0 + p2) * 0.5, 0.04, 0.96), case.copy / 100)
        pair = np.where(d, joint, pair)
    prob = pair * _bernoulli(b, clip(p1)) * _bernoulli(f, clip(p3))
    if case.probe:
        red = np.array([0.08, 0.25, 0.62, 0.90])[m] + 0.05 * s
        prob = prob * _bernoulli(case.probe == 2, red)
    return _log(prior), _log(prob)


def local(case, root, i, kind):
    """One extra panel. Two bits diagnose severity and cause through a local channel."""
    m, s, d = root // 4, (root // 2) % 2, root % 2
    precise, linked = kind // 2, kind % 2
    prior = _bernoulli_choice(precise, 0.65) * _bernoulli_choice(linked, 0.2 + 0.55 * d)
    propensity = np.array([0.12, 0.32, 0.67, 0.82])[m] + 0.07 * s
    fidelity = np.where(precise, 0.95, 0.66)
    p = fidelity * propensity + (1 - fidelity) * (1 - propensity)
    a, b = case.panels[i]
    joint = shared((a, b), p, case.copy / 100, "fresh")
    return _log(prior), _log(np.where(linked, joint, _bernoulli(a, p) * _bernoulli(b, p)))


def _bernoulli_choice(x, p):
    return np.where(x, p, 1 - p)


def score(case, h, independent=False):
    """O((1+panels)*number_requested), no enumeration or normalizer."""
    h = np.asarray(h)
    if h.dtype.kind not in "iu" or np.any(h < 0) or np.any(h >= case.size):
        raise ValueError("candidate indices outside support")
    root = h // (case.size // 16)
    lp, ll = core(case, root, independent)
    for i in range(len(case.panels)):
        kind = (h // 4 ** (len(case.panels) - i - 1)) % 4
        a, b = local(case, root, i, kind)
        lp, ll = lp + a, ll + b
    return lp, ll


def normalize(log_joint):
    log_joint = np.asarray(log_joint, dtype=np.float64)
    z = logsumexp(log_joint)
    if not np.isfinite(z):
        raise ValueError("observation has no possible explanation")
    return np.exp(log_joint - z)


def masks(case, h):
    m = np.asarray(h) // (case.size // 4)
    high = (np.asarray(h) // (case.size // 8)) % 2
    return m == 3, (m == 3) | ((m == 2) & (high == 1))


def collapse(case):
    """Exact sum-product reference. Return log Z, global and conditional local laws."""
    roots = np.arange(16)
    joint = sum(core(case, roots))
    conditionals = []
    for i in range(len(case.panels)):
        terms = sum(local(case, roots[:, None], i, np.arange(4)))
        joint += logsumexp(terms, axis=1)
        conditionals.append(softmax(terms, axis=1))
    return float(logsumexp(joint)), normalize(joint), conditionals


def collapse_sample(case, n, rng):
    _, p, tables = collapse(case)
    root = rng.choice(16, size=n, p=p)
    h = root.copy()
    for tab in tables:
        h = h * 4 + (rng.random(n)[:, None] > tab[root].cumsum(-1)[:, :-1]).sum(-1)
    return h


def public_signature(c):
    # At Tier 0, actions 1 and 2 have identical effects. Treat them as one group.
    return (c.bits, min(1, c.action) if c.action != 3 else 3, c.probe, c.rare, c.copy, c.panels)


def create_splits(seed=531011, n=64, m=24, blocks=0):
    """Development only. No entry point for a future sequestered set."""
    rng = np.random.default_rng(seed)
    # None of these observation groups is reused across the train/dev division.
    ordinary, composite = [], []
    for bits, a, z in itertools.product(itertools.product((0, 1), repeat=4), [0, 1, 3], [0, 1, 2]):
        pool = composite if a == 3 and bits[0] == bits[2] == 1 else ordinary
        pool.append((bits, a, z))
    rng.shuffle(ordinary)
    if n + m > len(ordinary) or min(n, m) < 1:
        raise ValueError("insufficient distinct public groups")
    grids = list(itertools.product((10, 40, 100), (35, 70, 90)))

    def make(group, j):
        bits, a, z = group
        rare, copy = grids[j % len(grids)]
        extra = tuple(tuple(map(int, row)) for row in rng.integers(2, size=(blocks, 2)))
        return Case(bits, a, z, rare, copy, extra)

    train = [make(u, j) for j, u in enumerate(ordinary[:n])]
    dev = [make(u, j) for j, u in enumerate(ordinary[n : n + m])]
    comp = [make(u, j) for j, u in enumerate(composite)]
    # Keep public readings paired across the independent axes of shift.
    params = [
        replace(u, rare=(3, 25, 65)[j % 3], copy=(50, 80, 97)[j // 3 % 3])
        for j, u in enumerate(dev)
    ]
    tail = [replace(u, rare=1) for u in dev]
    splits = dict(train=train, dev=dev, parameters=params, composition=comp, rare=tail)
    verify_splits(splits)
    return splits


def verify_splits(splits):
    # Check integrated posterior equivalences separately in audit
    # only, away from sample-only training and its information budget.
    seen = set()
    for cases in splits.values():
        for c in cases:
            key = public_signature(c)
            if key in seen:
                raise ValueError("duplicate semantic group")
            seen.add(key)


def fingerprint(splits):
    return hashlib.sha256(
        json.dumps(
            {k: [asdict(c) for c in cs] for k, cs in splits.items()}, sort_keys=True
        ).encode()
    ).hexdigest()
