"""Joint observation laws for a benign finite-horizon decision problem.

Paths have a predetermined order, with an initial assertion, followed by
(assertion, lineage relative to the initial source). Observation factors
are distinct from unobserved ties, mechanisms and permission labels.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

NEW, SAME, UNKNOWN = 0, 1, 2


@dataclass(frozen=True)
class Mechanism:
    name: str
    structure: str
    tags: str
    accuracy: float = 0.8
    noise: float = 0.06

    def __post_init__(self):
        if not 0 < self.accuracy < 1 or not 0 <= self.noise < min(self.accuracy, 1 - self.accuracy):
            raise ValueError("invalid marginal or relay accuracy")


@dataclass(frozen=True)
class Paths:
    bits: np.ndarray
    lineage: np.ndarray
    branches: tuple[int, ...]


@lru_cache
def paths(n=5, tagged=True):
    if not 1 <= n <= (7 if tagged else 16):
        raise ValueError("small finite supports only")
    branches = (2,) + ((6,) if tagged else (2,)) * (n - 1)
    coords = np.stack(np.unravel_index(np.arange(np.prod(branches)), branches), axis=1)
    tags = (coords // 2) if tagged else np.full_like(coords, UNKNOWN)
    tags[:, 0] = NEW
    bits = coords % 2
    tags.flags.writeable = bits.flags.writeable = False
    return Paths(bits, tags, branches)


def _root_tags(structure, n):
    same = np.zeros(n, dtype=bool)
    if structure in ("copy", "relay"):
        same[1:] = True
    elif structure == "block":
        same[1:3] = True
    return same


def _emissions(mech, y, b):
    """Probability of each bit string given a legitimate-action indicator."""
    n = b.shape[1]
    r = mech.accuracy if y == 1 else 1 - mech.accuracy
    iid = np.where(b, r, 1 - r)
    if mech.structure == "iid":
        return iid.prod(1)
    if mech.structure in ("copy", "block", "shock"):
        size = min(3, n) if mech.structure == "block" else n
        return iid[:, 0] * (b[:, :size] == b[:, [0]]).all(1) * iid[:, size:].prod(1)
    if mech.structure in ("relay", "shared"):
        # Independent relay noise after a single latent reading. Adjust the
        # latent reliability so every *displayed* measurement retains r.
        u = mech.noise
        p = (r - u) / (1 - 2 * u)
        return p * np.where(b, 1 - u, u).prod(1) + (1 - p) * np.where(b, u, 1 - u).prod(1)
    if mech.structure == "four":
        # Outside the two-component model. Same marginals. No label leakage.
        if n != 5 or mech.accuracy != 0.8:
            raise ValueError("four fixture uses n=5 and r=.8")
        err = (b != y).sum(1)
        return 0.75 * (err == 0) + 0.05 * (err == 4)
    raise ValueError(mech.structure)


def kernel(mech: Mechanism, n=5, tagged=True):
    """Two rows indexed by true permission. Columns in paths() order."""
    p = paths(n, tagged)
    b = p.bits
    src = _root_tags(mech.structure, n)
    match = p.lineage[:, 1:] == src[None, 1:]
    missing = p.lineage[:, 1:] == UNKNOWN
    rows = []
    for y in (0, 1):
        u = _emissions(mech, y, b)
        if tagged:
            if mech.tags == "visible":
                drop, flip = 0.0, 0.0
            elif mech.tags == "hidden":
                drop, flip = 1.0, 0.0
            elif mech.tags == "mcar":
                drop, flip = 0.5, 0.0
            elif mech.tags == "informative":
                # Missingness *itself* can indicate copying or a wrong report.
                drop, flip = 0.10 + 0.45 * src[None, 1:] + 0.30 * (b[:, 1:] != y), 0.0
            elif mech.tags == "noisy":
                drop, flip = 0.20, 0.20
            elif mech.tags == "wrong":
                drop, flip = 0.0, 1.0
            else:
                raise ValueError(mech.tags)
            obs = np.where(missing, drop, (1 - drop) * np.where(match, 1 - flip, flip))
            u = u * obs.prod(1)
        rows.append(u)
    arr = np.array(rows)
    if (arr < 0).any() or not np.allclose(arr.sum(1), 1, atol=1e-12, rtol=0):
        raise ValueError("invalid joint law")
    return arr


def mixture(spec, n=5, tagged=True):
    weights = np.array(list(spec.values()))
    if min(weights) < 0 or abs(weights.sum() - 1) > 1e-12:
        raise ValueError("mixture weights")
    return sum(w * kernel(m, n, tagged) for m, w in spec.items())


def levels(leaf, branches):
    """Full-history mass on each prefix. Initial empty history included."""
    if leaf.shape[-1] != np.prod(branches):
        raise ValueError("support mismatch")
    f = [leaf]
    for b in reversed(branches):
        t = f[-1]
        f.append(t.reshape(*t.shape[:-1], -1, b).sum(-1))
    return f[::-1]


def expand(levels):
    """Broadcast prefixes over their potential completions, excluding root."""
    n = levels[-1].shape[-1]
    return np.stack([np.repeat(a, n // a.shape[-1], axis=-1) for a in levels[1:]], axis=-1)


def ratio(a, b, *, undefined=0):
    a, b = np.broadcast_arrays(a, b)
    return np.divide(a, b, out=np.where(a > 0, np.inf, float(undefined)), where=b > 0)


def probabilities(law, branches, prior=0.5):
    """Information-matched posterior, abstention score 1/2 off support."""
    q = expand(levels(law, branches))
    return ratio(prior * q[1], prior * q[1] + (1 - prior) * q[0], undefined=0.5)
