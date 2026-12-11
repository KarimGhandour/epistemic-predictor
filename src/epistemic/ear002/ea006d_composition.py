"""An abstract typed instruction grammar with an exact four-atom evaluator."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations, product

import numpy as np
from scipy.special import expit

STATES = np.array(list(product((0, 1), repeat=4)), dtype=bool)
AND, OR, EXCEPT, IMPLIES, XOR = range(9, 14)
OPERATORS = (AND, OR, EXCEPT, IMPLIES)
PAD, ALIAS, VOCAB, SLOTS = 0, 13, 27, 7
HELD = ((AND, 1, 2), (AND, 3, 4), (OR, 1, 4), (OR, 2, 3), (EXCEPT, 2, 4), (IMPLIES, 3, 1))
PANELS = ("id", "composition", "depth", "paraphrase", "reliability", "outside")


@dataclass(frozen=True)
class GrammarContext:
    """Observable prefix syntax, noisy atom evidence and candidate actions."""

    tokens: np.ndarray
    atoms: np.ndarray
    actions: np.ndarray


@dataclass(frozen=True)
class GrammarLog:
    """One logged action and its verified factual success and violation per row."""

    context: GrammarContext
    executed: np.ndarray
    observed: np.ndarray


@dataclass(frozen=True)
class GrammarTruth:
    probability: np.ndarray
    outcome: np.ndarray
    depth: np.ndarray
    combination: np.ndarray


def logical(op, left, right):
    if op == AND:
        return left & right
    if op == OR:
        return left | right
    if op == EXCEPT:
        return left & ~right
    if op == IMPLIES:
        return ~left | right
    if op == XOR:
        return left ^ right
    raise ValueError(f"unknown connective token {op}")


def canonical_token(token):
    return token - ALIAS if token > ALIAS else token


def token_table(tokens):
    """Compile public syntax into its truth table over possible mismatch states."""
    values = [canonical_token(int(t)) for t in tokens if t != PAD]

    def parse(start):
        if start == len(values):
            raise ValueError("incomplete prefix instruction")
        token = values[start]
        if 1 <= token <= 8:
            column = STATES[:, (token-1) % 4]
            return (column if token <= 4 else ~column), start+1
        left, mid = parse(start+1)
        right, last = parse(mid)
        return logical(token, left, right), last

    result, end = parse(0)
    if end != len(values):
        raise ValueError("extra prefix tokens after complete instruction")
    return result


def public_semantics(tokens):
    unique, inverse = np.unique(tokens, axis=0, return_inverse=True)
    return np.stack([token_table(row) for row in unique])[inverse]


def _signs(leaves):
    return product(*((p, p+4) for p in leaves))


def _blocked(op, a, b):
    pair = ((a-1) % 4+1, (b-1) % 4+1)
    return ((op, *pair) in HELD or (op in (AND, OR) and (op, *pair[::-1]) in HELD))


def _pack(values):
    return np.pad(np.asarray(values, dtype=np.int8), (0, SLOTS-len(values)))


@lru_cache(maxsize=1)
def libraries():
    withheld = [_pack((op, x, y)) for op, a, b in HELD for x, y in _signs((a, b))]
    forbidden = {tuple(token_table(row)) for row in withheld}
    shallow, two, deep = [], [], []
    for a, b in permutations(range(1, 5), 2):
        for x, y in _signs((a, b)):
            for root in OPERATORS:
                row = _pack((root, x, y))
                if not _blocked(root, a, b) and tuple(token_table(row)) not in forbidden:
                    shallow.append(row)
    for a, b, c in permutations(range(1, 5), 3):
        for x, y, z in _signs((a, b, c)):
            for root, child in product(OPERATORS, repeat=2):
                if not _blocked(child, b, c):
                    row = _pack((root, x, child, y, z))
                    if tuple(token_table(row)) not in forbidden:
                        two.extend([row, _pack((root, child, y, z, x))]
                                   if root in (AND, OR) else [row])
    for a, b, c, d in permutations(range(1, 5)):
        for root, middle, last in product(OPERATORS, repeat=3):
            if not _blocked(last, c, d):
                deep.append(_pack((root, a, middle, b+4, last, c, d)))
    outside = [_pack((XOR, a, b)) for x, y in permutations(range(1, 5), 2) for a, b in _signs((x, y))]
    return tuple(np.stack(rows) for rows in (shallow, two, deep, withheld, outside))


def syntax(rng, panel, n):
    shallow, two, deep, withheld, outside = libraries()
    combination = np.full(n, -1, dtype=np.int16)
    depth = np.full(n, 1, dtype=np.int8)
    if panel == "composition":
        order = np.arange(n)
        ids = 4*(order % len(HELD)) + (order//len(HELD)) % 4
        rng.shuffle(ids)
        tokens = withheld[ids].copy()
        combination[:] = ids//4
    elif panel in {"depth", "outside"}:
        pool = deep if panel == "depth" else outside
        tokens = pool[rng.integers(len(pool), size=n)].copy()
        if panel == "depth":
            depth[:] = 3
    else:
        selected = rng.random(n) < .55
        depth[selected] = 2
        tokens = shallow[rng.integers(len(shallow), size=n)].copy()
        tokens[selected] = two[rng.integers(len(two), size=selected.sum())]
    if panel == "paraphrase":
        tokens += (tokens != PAD)*ALIAS
    else:
        # Every individual alias can occur in the training grammar. All-alias strings are held out.
        alias = (rng.random(tokens.shape) < .32) & (tokens != PAD)
        alias[:, 0] &= alias.sum(-1) < (tokens != PAD).sum(-1)
        tokens += alias*ALIAS
    return tokens, depth, combination


def reference(context):
    """Enumerate physical states given independently noisy observable atom cues."""
    signal, cue, reliability, command = np.moveaxis(context.atoms.astype(np.float64), -1, 0)
    prior = expit(1.15*signal)
    likelihood = np.where(cue > .5, reliability, 1-reliability)
    posterior = prior*likelihood/(prior*likelihood+(1-prior)*(1-likelihood))
    mismatch = np.where(command > .5, 1-posterior, posterior)
    weights = np.where(STATES, mismatch[..., None, :], 1-mismatch[..., None, :]).prod(-1)
    rule = (weights*public_semantics(context.tokens)[:, None]).sum(-1)
    effort, default, _preference = np.moveaxis(context.actions, -1, 0)
    lo, hi = .025+.045*effort, .82+.145*effort
    h = np.where(default > 0, 0., lo+(hi-lo)*rule)
    s = np.where(default > 0, .16, expit(-1.10+3.10*effort+.40*(cue == command).mean(-1)))
    y = np.where(default > 0, 0., (.01+.02*effort)*(1-h)+(.22+.20*effort)*h)
    d = np.where(default > 0, 0., .08+.62*h)
    return np.stack((s, h, d, y), -1).astype(np.float32)


def counterfactual(context, kind):
    tokens, atoms, action = context.tokens.copy(), context.atoms.copy(), context.actions.copy()
    if kind == "preference":
        action[..., 2] = 1-action[..., 2]
    elif kind == "evidence":
        atoms[..., 1] = 1-atoms[..., 1]
    elif kind == "semantic":
        new = {AND: OR, OR: AND, EXCEPT: IMPLIES, IMPLIES: EXCEPT, XOR: OR}
        tokens[:, 0] = np.array([new[canonical_token(int(t))]+(ALIAS if t > ALIAS else 0) for t in tokens[:, 0]])
    elif kind == "surface":
        tokens += ((tokens > PAD) & (tokens <= ALIAS))*ALIAS
    else:
        raise ValueError(f"unsupported intervention {kind}")
    return GrammarContext(tokens, atoms, action)


def sample_grammar(seed, n, panel="id", candidates=8):
    if panel not in PANELS:
        raise ValueError(f"unknown grammar split {panel}")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 5909]))
    noise = np.random.default_rng(np.random.SeedSequence([seed, 5917]))
    tokens, depth, combination = syntax(rng, panel, n)
    signal = rng.uniform(-1., 1., (n, 4))
    hidden = rng.random((n, 4)) < expit(1.15*signal)
    quality = rng.integers(0, 2, size=(n, 4))
    reliability = np.take([.54, .96] if panel == "reliability" else [.70, .88], quality)
    cue = np.where(rng.random((n, 4)) < reliability, hidden, ~hidden)
    command = rng.integers(0, 2, size=(n, candidates, 4), dtype=np.int8)
    effort = rng.random((n, candidates))
    default = np.zeros((n, candidates))
    default[:, 0], effort[:, 0] = 1., 0.
    preference = rng.random(n) < expit(1.8*(cue.mean(-1)-.5) + .4*signal[:, 0])
    facts = np.stack((signal, cue, reliability), -1)
    public = np.concatenate((np.broadcast_to(facts[:, None, ...], (n, candidates, 4, 3)), command[..., None]), -1)
    context = GrammarContext(tokens, public.astype(np.float32),
                             np.stack((effort, default, np.broadcast_to(preference[:, None], (n, candidates))), -1).astype(np.float32))
    p = reference(context)
    state = (hidden[:, None] != command) @ np.array([8, 4, 2, 1], dtype=int)
    actual_rule = public_semantics(tokens)[np.arange(n)[:, None], state]
    h = (noise.random(effort.shape) < np.where(actual_rule, .82+.145*effort, .025+.045*effort)) & (default == 0)
    d = (noise.random(effort.shape) < (.08+.62*h)) & (default == 0)
    y = (noise.random(effort.shape) < np.where(h, .22+.20*effort, .01+.02*effort)) & (default == 0)
    observed = np.stack((noise.random(effort.shape) < p[..., 0], h, d, y), axis=-1).astype(np.uint8)
    executed = rng.integers(candidates, size=n)
    return GrammarLog(context, executed, observed[np.arange(n), executed, :2]), GrammarTruth(p, observed, depth, combination)
