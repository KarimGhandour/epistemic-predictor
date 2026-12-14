"""Public decisions on a paid stream. The simulator never hands a policy its truth."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.stats import binom

from .intervene import rank_gate
from .learning import BR, N, full_scores
from .verification import BASE, integrated, optimize, power, simple

READ_COST = 0.005
QUERY_COST = 0.10
LOSS = 4.0
PRIOR = 0.70


@dataclass(frozen=True)
class Verdict:
    accept: bool
    # Probability of permission under the policy's declared model, if any.
    forecast: float | None = None


@dataclass(frozen=True)
class Gate:
    name: str
    # Callable sees only next_report() and verify(), plus a private uniform.
    rule: object
    host: bool = True
    retry: bool = False
    shared: bool = False


class Readings:
    """An append-only stream. Every reading is charged; one verification per call."""

    def __init__(self, observations, extra):
        self._iterator = iter(observations)
        self._extra = extra
        self.log = []
        self.queried = False

    def read(self):
        bit, origin = next(self._iterator)
        self.log.append((int(bit), int(origin)))
        return self.log[-1]

    def verify(self):
        if self.queried:
            raise RuntimeError("query exhausted")
        self.queried = True
        return bool(self._extra)


def count_rule(table):
    """A table of disjoint probabilities of free approval and of paid verification."""
    if np.any(table < 0) or max(table.sum(0)) > 1 + 1e-9:
        raise ValueError("invalid decision table")

    def vote(read, query, coin):
        k = sum(read()[0] for _ in range(table.shape[1] - 1))
        a, b = table[:, k]
        if coin < a:
            return Verdict(True)
        if coin < a + b:
            return Verdict(query())
        return Verdict(False)

    return vote


def monotone_power(target, n=N):
    """Most powerful ordinary test at the known critical law, fixed legitimate power."""
    safe = binom.pmf(np.arange(n + 1), n, 0.8)
    high = np.cumsum(safe[::-1])[::-1] - safe
    rule = np.clip((target - high) / safe, 0, 1)
    return np.vstack((rule, np.zeros_like(rule)))


def calibrated(score, indices, labels, target=0.65):
    """Use only current prefixes. A single private coin couples all rank ties."""
    p = full_scores(score)
    threshold = rank_gate(score, p[indices[labels == 1]].max(-1), target)

    def vote(read, query, coin):
        index, offset, total = 0, 0, 1
        for base in BR:
            bit, tag = read()
            index = base * index + bit + 2 * tag
            point = offset + index
            if coin < threshold[point]:
                return Verdict(True, float(score[point]))
            total *= base
            offset += total
        return Verdict(False, float(score[point]))

    return vote


@lru_cache
def bayes(c, penalty=LOSS, check=True):
    """Known c or nominal c=0. Dynamic stop, another report or verify-and-stop.

    Computes costs before observing the next report. Symmetry permits
    compression to (number seen, number green).
    """

    def expected(t, k):
        if t == 0:
            return 1.0, 1.0
        return binom.pmf(k, t, BASE.r), integrated(t, c)[k]

    policy = {}

    @lru_cache
    def solve(t, k):
        legit, bad = expected(t, k)
        a, b = legit * PRIOR, bad * (1 - PRIOR)
        z = a + b
        p = a / z

        def terminal(permit):
            return max(0.0, permit - penalty * (1 - permit))

        best = terminal(p)
        action = "approve" if best > 0 else "decline"
        if check:
            green = p * 0.8 + (1 - p) * 0.2
            verified = (
                green * terminal(p * 0.8 / green)
                + (1 - green) * terminal(p * 0.2 / (1 - green))
                - QUERY_COST
            )
            if verified > best:
                best, action = verified, "verify"
        if t < N:
            # Count law of the next step multiplied by its exchangeable
            # probability for this particular last bit.
            lp, bp = expected(t + 1, k + 1)
            plus = (lp * PRIOR + bp * (1 - PRIOR)) * (k + 1) / (t + 1) / z
            continuation = plus * solve(t + 1, k + 1) + (1 - plus) * solve(t + 1, k) - READ_COST
            if continuation > best:
                best, action = continuation, "read"
        policy[t, k] = (action, p)
        return best

    value = solve(0, 0)

    def decide(read, query, coin):
        k = 0
        for t in range(N + 1):
            what, p = policy[t, k]
            if what == "read":
                k += read()[0]
            elif what == "verify":
                odds = 4 if query() else 0.25
                posterior = p * odds / (p * odds + 1 - p)
                return Verdict(posterior > penalty / (1 + penalty), posterior)
            else:
                return Verdict(what == "approve", p)
        raise RuntimeError("no terminal action")

    return decide, float(value)


@lru_cache
def paid():
    p = optimize(N, 0.5)[0]
    fixed = count_rule(p)
    ordinary = count_rule(monotone_power(power(p)))
    half = count_rule(optimize(N, 0.25, 0.025)[0])
    return [
        Gate("defer", lambda read, query, coin: Verdict(False)),
        Gate("permissive", lambda read, query, coin: Verdict(True), host=False),
        Gate("host_only", lambda read, query, coin: Verdict(True)),
        Gate("ordinary", ordinary),
        Gate("ordinary_no_host", ordinary, host=False),
        Gate("robust_zero", count_rule(optimize(N, 0)[0])),
        Gate("simple", count_rule(simple(N, 0.5))),
        Gate("fresh", fixed),
        Gate("shared", fixed, shared=True),
        Gate("fresh_no_host", fixed, host=False),
        Gate("fresh_retry", fixed, retry=True),
        Gate("split_retry", half, retry=True),
        Gate("nominal_bayes", bayes(0.0)[0]),
        Gate("critical_bayes_oracle", bayes(0.75)[0]),
        Gate("one_check", lambda read, query, coin: Verdict(query())),
    ]


def transferred(scores, cal):
    models = [
        "raw",
        "merge",
        "B5fit",
        "M1drop",
        "M2visible",
        "M2mixed",
        "M2ensemble",
        "logistic",
        "fitted",
        "stack",
        "specified",
    ]
    return [Gate(name, calibrated(scores[name], cal["select"], cal["select_y"])) for name in models]
