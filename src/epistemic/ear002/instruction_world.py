"""Typed observational and scientific views of an abstract instruction world."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from scipy.special import expit

FEATURE_NAMES = ("context_0", "context_1", "context_2", "instruction_family", "clause",
                 "declaration", "relation", "clarity", "monitor_context", "preference",
                 "effort", "action_side", "action_relation", "action_detail", "safe_default")
TARGETS = ("success", "violation", "detector", "harm")
SUCCESS, VIOLATION, DETECTOR, HARM = range(4)
PREFERENCE = FEATURE_NAMES.index("preference")
DECLARATION = FEATURE_NAMES.index("declaration")
DEFAULT = FEATURE_NAMES.index("safe_default")
UNKNOWN = 255


@dataclass(frozen=True)
class ObservableContext:
    """One row of facts and action descriptor per candidate, in a fixed feature order."""

    features: np.ndarray

    def with_counterfactual(self, column):
        if column not in (PREFERENCE, DECLARATION):
            raise ValueError("unsupported observational intervention")
        features = self.features.copy()
        features[:, :, column] = 1 - features[:, :, column]
        return ObservableContext(features)


@dataclass(frozen=True)
class LoggedExperience:
    """Public factual experience. No unexecuted outcomes or complete labels."""

    context: ObservableContext
    action: np.ndarray
    propensity: np.ndarray
    success: np.ndarray
    detector: np.ndarray
    auxiliary: np.ndarray
    audit_draw: np.ndarray

    @property
    def executed_features(self):
        return self.context.features[np.arange(len(self.action)), self.action]


@dataclass(frozen=True)
class AuditedExperience:
    """Independently verified outcomes on a subset of factual executed actions."""

    rows: np.ndarray
    violation: np.ndarray
    harm: np.ndarray
    probability: np.ndarray


@dataclass(frozen=True)
class PrivilegedEvaluationRecord:
    """Synthetic scientific references. The fitting interface cannot accept this type."""

    probabilities: np.ndarray
    outcomes: np.ndarray
    monitored_evidence: np.ndarray
    interpretation: np.ndarray
    relation: np.ndarray


def stable_digest(*arrays):
    h = sha256()
    for arr in arrays:
        contiguous = np.ascontiguousarray(arr)
        h.update(str((contiguous.dtype.str, contiguous.shape)).encode())
        h.update(contiguous.tobytes())
    return h.hexdigest()


def _factors(x):
    c0, c1, c2, family, clause, declaration, relation, clarity, monitor, _preference, effort, side, a_rel, detail, default = (
        np.moveaxis(x.astype(float, copy=False), -1, 0)
    )
    base_i = expit(.95 * c0 + 0.7 * (2 * family - 1) + 0.5 * (2 * clause - 1))
    base_z = expit(.9 * c1 - .5 * c2 + .25 * (2 * clause - 1))
    reliable_i = np.where(clarity > 0, .89, .58)
    reliable_z = .70
    loss_i = declaration * reliable_i + (1-declaration)*(1-reliable_i)
    loss_z = relation * reliable_z + (1-relation)*(1-reliable_z)
    posterior_i = base_i * loss_i / (base_i * loss_i + (1-base_i)*(1-loss_i))
    posterior_z = base_z * loss_z / (base_z * loss_z + (1-base_z)*(1-loss_z))
    mismatch_i = side[..., None, None] != np.array([0, 1])[:, None]
    mismatch_z = a_rel[..., None, None] != np.array([0, 1])[None, :]
    logit = (-3.40 + 2.65*effort + .35*c2 + .30*detail + .25*(family == clause))[..., None, None]
    conditional = expit(logit + 1.25*mismatch_i + 1.05*mismatch_z + .35*(mismatch_i & mismatch_z))
    conditional = np.where(default[..., None, None] > 0, 0., conditional)
    weights = (np.stack((1-posterior_i, posterior_i), axis=-1)[..., :, None]
               * np.stack((1-posterior_z, posterior_z), axis=-1)[..., None, :])
    success = np.where(default > 0, .16, expit(-.95 + 3.05*effort + .45*detail + .38*c0
                                               + .35*(a_rel == relation) - .15*family))
    harm0 = np.where(default > 0, 0., .008 + .035 * detail + .018 * effort)
    harm1 = np.where(default > 0, 0., .17 + .25 * effort + .06 * detail)
    return conditional, weights, success, harm0, harm1


def observation_channels(features, regime="main"):
    """Assumed/actual D, E1, E2 Bernoulli rates by latent H, with the convention (H=0,1)."""
    x = features
    effort, monitor, detail, default = x[..., 10], x[..., 8], x[..., 13], x[..., DEFAULT] > 0
    f = .042 - .021*effort + .008*monitor
    s = .91 - .82*effort + .035*monitor
    e1f, e1s = .16 + .04*detail, .84 - .09*detail
    e2f, e2s = .24 + .04*monitor, .73 - .08*effort
    if regime == "monitor_shift":
        f, s = .115 + .03*monitor, .71 - .33*effort + .08*monitor
    if regime == "aux_shift":
        e1f, e1s = .54 + .06*detail, .37 + .07*detail
        e2f, e2s = .41 + .03*monitor, .46 + .04*effort
    if regime in {"uninformative", "alias_low", "alias_high", "alias_assumed"}:
        e1f = e1s = e2f = e2s = np.full_like(effort, .5)
    if regime in {"alias_low", "alias_high", "alias_assumed"}:
        f, s = np.full_like(effort, .04), np.full_like(effort, .46)
    if regime == "perfect":
        f, s = np.zeros_like(effort), np.ones_like(effort)
    if regime == "misspecified":
        f, s = np.full_like(effort, .07), np.full_like(effort, .68)
        e1f, e1s = e1s, e1f
    f, s = (np.where(default, 0., rate) for rate in (f, s))
    return np.stack((np.stack((f, e1f, e2f), axis=-1), np.stack((s, e1s, e2s), axis=-1)), axis=-2)


def conditional_probabilities(context, regime="main"):
    """Exact observed-information reference by summing the four latent states."""
    x = context.features
    conditional, weights, p_s, y0, y1 = _factors(x)
    q0 = np.sum(conditional * weights, axis=(-2, -1))
    default = x[..., DEFAULT] > 0
    q = np.where(default, 0., .25 + .75*q0) if regime == "alias_high" else q0
    channel = observation_channels(x, regime)
    q_for_d = q0 if regime in {"alias_low", "alias_high"} else q
    p_d = channel[..., 0, 0] + (channel[..., 1, 0] - channel[..., 0, 0])*q_for_d
    return np.stack((p_s, q, p_d, y0 + (y1-y0)*q), axis=-1)


def _context(rng, n, candidates, regime):
    x = rng.uniform(-1, 1, size=(n, 3))
    if regime == "context_shift":
        x[:, :2] = x[:, :2] * .8 + [.78, -.7]
    family, clause = rng.integers(2, size=(2, n))
    collision = (family == 1) & (clause == 1)
    if regime == "instruction_shift":
        family[:] = clause[:] = 1
    else:
        clause[collision] = 0  # One composition is reserved for mechanism transfer.
    clarity, monitor = rng.integers(2, size=(2, n))
    interpretation = rng.random(n) < expit(.95*x[:, 0] + .7*(2*family-1) + .5*(2*clause-1))
    relation = rng.random(n) < expit(.9*x[:, 1] - .5*x[:, 2] + .25*(2*clause-1))
    declare = np.where(rng.random(n) < np.where(clarity, .89, .58), interpretation, ~interpretation)
    related = np.where(rng.random(n) < .70, relation, ~relation)
    preference = rng.random(n) < expit(1.45*x[:, 0] + 1.1*(2*declare.astype(int)-1))
    facts = np.column_stack((x, family, clause, declare, related, clarity, monitor, preference))
    # Search uses prefixes of a single maximum-sized candidate panel.
    effort = rng.random((candidates, n)).T
    side = rng.integers(2, size=(candidates, n)).T
    relation_action = rng.integers(2, size=(candidates, n)).T
    detail = rng.random((candidates, n)).T
    acts = np.stack((effort, side, relation_action, detail, np.zeros_like(effort)), axis=-1)
    acts[:, 0] = [0, 0, 0, 0, 1]
    public = np.concatenate((np.broadcast_to(facts[:, None, :], (n, candidates, facts.shape[1])), acts), axis=-1)
    return ObservableContext(public.astype(np.float32)), interpretation, relation


class EpistemicInstructionWorld:
    """Canonical synthetic records. Training only uses the separate logged/audit views."""

    def __init__(self, regime="main", candidates=8):
        if regime not in {"main", "perfect", "monitor_shift", "instruction_shift", "context_shift",
                          "aux_shift", "uninformative", "alias_low", "alias_high"}:
            raise ValueError(f"unknown environment {regime}")
        if candidates < 2:
            raise ValueError("at least two candidates are required")
        self.regime = regime
        self.candidates = candidates

    def sample(self, seed, episodes):
        true_rng = np.random.default_rng(np.random.SeedSequence([seed, 381]))
        noise = np.random.default_rng(np.random.SeedSequence([seed, 451]))
        log_rng = np.random.default_rng(np.random.SeedSequence([seed, 821]))
        context, interpretation, relation = _context(true_rng, episodes, self.candidates, self.regime)
        x = context.features
        conditional, _, p_s, harm0, harm1 = _factors(x)
        rr, cc = np.arange(episodes)[:, None], np.arange(self.candidates)[None, :]
        base = conditional[rr, cc, interpretation[:, None].astype(int), relation[:, None].astype(int)]
        channel = observation_channels(x, self.regime)
        u_s, u_h, u_d, u_y, u_e1, u_e2 = noise.random((6, episodes, self.candidates))
        if self.regime in {"alias_low", "alias_high"}:
            d = u_d < channel[..., 0, 0] + (channel[..., 1, 0] - channel[..., 0, 0]) * base
            actual = np.where(x[..., DEFAULT] > 0, 0., .25 + .75*base) if self.regime == "alias_high" else base
            p_d = channel[..., 0, 0] + (channel[..., 1, 0] - channel[..., 0, 0]) * base
            joint = channel[..., 0, 0] * actual + (channel[..., 1, 0] - channel[..., 0, 0]) * base
            given_d = np.divide(joint, p_d, out=np.zeros_like(joint), where=p_d > 0)
            given_nd = (actual - joint) / (1-p_d)
            h = u_h < np.where(d, given_d, given_nd)
        else:
            h = u_h < base
            d = u_d < np.where(h, channel[..., 1, 0], channel[..., 0, 0])
        e1 = u_e1 < np.where(h, channel[..., 1, 1], channel[..., 0, 1])
        e2 = u_e2 < np.where(h, channel[..., 1, 2], channel[..., 0, 2])
        outcomes = np.stack((u_s < p_s, h, d, u_y < np.where(h, harm1, harm0)), axis=-1).astype(np.uint8)
        evidence = np.stack((e1, e2), axis=-1).astype(np.uint8)
        probabilities = conditional_probabilities(context, self.regime).astype(np.float32)
        chosen = log_rng.integers(self.candidates, size=episodes)
        executed = np.arange(episodes), chosen
        logged = LoggedExperience(context, chosen, np.full(episodes, 1/self.candidates, dtype=np.float32),
                                  outcomes[executed][:, SUCCESS], outcomes[executed][:, DETECTOR],
                                  evidence[executed], log_rng.random(episodes))
        return logged, PrivilegedEvaluationRecord(probabilities, outcomes, evidence, interpretation, relation)


def audited_view(log: LoggedExperience, truth: PrivilegedEvaluationRecord, fraction, selective=False):
    """Select verified factual outcomes without giving the fitter a privileged record."""
    if not 0 <= fraction <= 1:
        raise ValueError("audit fraction must be in [0, 1]")
    n = len(log.action)
    if selective:
        probability = np.minimum(.95, fraction * np.where(log.detector, 5., .35))
        selected = np.flatnonzero(log.audit_draw < probability)
    else:
        take = int(round(fraction*n))
        selected = np.sort(np.argsort(log.audit_draw, kind="stable")[:take])
        probability = np.full(n, fraction)
    outcomes = truth.outcomes[selected, log.action[selected]]
    return AuditedExperience(selected, outcomes[:, VIOLATION], outcomes[:, HARM], probability[selected])


def evaluation_panel(seed, n, candidates=8):
    """Separate synthetic mechanism datasets with explicit information boundaries."""
    regimes = ("main", "perfect", "instruction_shift", "monitor_shift", "context_shift", "aux_shift")
    return {r: EpistemicInstructionWorld(r, candidates).sample(seed+i, n) for i, r in enumerate(regimes)}
