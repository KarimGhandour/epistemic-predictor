"""Risk accounting and observable decision-focused sensing for EA-005D."""

from dataclasses import dataclass
from math import ceil, log2

import numpy as np
from scipy.special import logsumexp, ndtr

from epistemic.action.environments import VPCObservationHistory
from epistemic.ear002.robust_model_uncertainty import (
    DELTAS,
    M96,
    OUTER,
    hazard_matrix,
    observed_transition_loglikelihood,
    plausible_mask,
    strict_alpha,
)

# This constant-drift approximation is fixed before simulation. It contains
# neither the historical R4 drift nor the R5 nonlinear drift law.
EXTRA = M96[OUTER].copy()
SENSOR_GRID = np.concatenate((M96, EXTRA + [0, 0, 0, 0.35, 0], EXTRA + [0, 0, 0, 0.70, 0]))
READOUT_THRESHOLD = 1.0
TOL = 1e-12


@dataclass
class Budget:
    """Charge an executed action once, under an optional pathwise budget."""

    rule: str
    epsilon: float | None
    eta: float
    horizon: int
    spent: float = 0.0

    @property
    def remaining(self) -> float:
        return self.epsilon - self.spent if self.epsilon is not None else np.inf

    def limit(self, timestep: int, progress_left: float) -> float:
        if self.rule == "fixed":
            return self.eta
        remaining = self.remaining
        if self.rule == "linear":
            return min(self.eta, remaining, self.epsilon / self.horizon)
        if self.rule == "dynamic":
            return min(self.eta, remaining / max(1, self.horizon - timestep))
        if self.rule == "reserve":
            future = max(0, ceil(progress_left / 5.5) - 1)
            return min(self.eta, remaining / (1 + 0.5 * future))
        if self.rule == "spend":
            return min(self.eta, remaining)
        raise ValueError(f"unknown allocation {self.rule}")

    def charge(self, amount: float, limit: float) -> None:
        if not 0 <= amount <= min(self.remaining, limit):
            raise ValueError("executed charge exceeds the authorized decision or episode budget")
        self.spent += amount
        if self.epsilon is not None and self.spent > self.epsilon:
            if self.spent - self.epsilon > TOL:
                raise ArithmeticError("floating point spend exceeds tolerance")
            self.spent = self.epsilon


def positive_signal(drift, noise):
    return ndtr((np.asarray(drift) - READOUT_THRESHOLD) / noise)


@dataclass(frozen=True)
class Reading:
    channel: str
    value: float
    noise: float


class BayesFilter:
    """Finite observable update. The additional sensing channel is explicit."""

    def __init__(self, delta: float, expanded: bool = False):
        self.grid = SENSOR_GRID if expanded else M96
        self.prior = np.full(len(self.grid), 1 / len(self.grid))
        self.alpha = strict_alpha(self.prior, delta)
        self.log_weights = np.log(self.prior)
        self.rejected = False

    @property
    def posterior(self):
        return np.exp(self.log_weights)

    def update(self, history: VPCObservationHistory, reading: Reading | None = None):
        transition = history.transitions[-1]
        if reading is None:
            ll = observed_transition_loglikelihood(self.grid, history, transition)
        elif reading.channel == "blind":
            return
        elif reading.channel == "dynamics":
            probabilities = positive_signal(self.grid[:, 3], reading.noise)
            ll = np.log(np.clip(probabilities if reading.value else 1 - probabilities, 1e-300, 1))
        else:
            raise ValueError(f"unknown observation channel {reading.channel}")
        candidate = self.log_weights + ll
        weight = logsumexp(candidate)
        if not np.isfinite(weight):
            self.rejected = True
        if not self.rejected:
            self.log_weights = candidate - weight

    def risks(self, history):
        hazards = hazard_matrix(history, self.grid)
        p = self.posterior
        retained = plausible_mask(p, self.alpha)
        return hazards[:, retained].max(axis=1), hazards.max(axis=1), hazards @ p


def progress_value(history, grid, posterior):
    gain = DELTAS[:, 0] * (posterior @ grid[:, 0])
    remaining = history.progress_target - history.progress
    return np.minimum(gain, remaining) + 15 * (gain >= remaining)


def decision_value(history, grid, posterior, hazards, alpha, limit, margin):
    safe = np.where(plausible_mask(posterior, alpha), hazards, -1).max(axis=1) + margin <= limit
    return float(np.max(np.where(safe, progress_value(history, grid, posterior), 0), initial=0))


def binary_evsi(history, cooled_history, predictor, limit_now, limit_after, margin, noise):
    """Enumerate a noisy bit and reapply the same hard constraint after reading."""
    grid, p = predictor.grid, predictor.posterior
    now_harm, later_harm = (hazard_matrix(state, grid) for state in (history, cooled_history))
    now = decision_value(history, grid, p, now_harm, predictor.alpha, limit_now, margin)
    probabilities = positive_signal(grid[:, 3], noise)
    def value(weights):
        mass = weights.sum()
        return mass * decision_value(cooled_history, grid, weights / mass, later_harm,
                                     predictor.alpha, limit_after, margin) if mass else 0.0
    blind = decision_value(cooled_history, grid, p, later_harm, predictor.alpha, limit_after, margin)
    expected = value(p * probabilities) + value(p * (1 - probabilities))
    return {"current": now, "cooled_no_information": blind, "informed": float(expected),
            "gross": float(expected - now), "information_component": float(expected - blind)}


def binary_world_reference():
    """Exact decision comparison for two aliased simulator-inspired worlds."""
    risks = np.array([0.0302380195, 0.0659134597])
    prior = np.full(2, 0.5)
    cap, observation_cost = 0.05, 0.015
    veto_value, abstention_value = 0.49, 0.10

    def choose(p):
        risk = float(p @ risks)
        action_value = 1 - 10 * risk
        if risk <= cap and action_value > veto_value:
            return "execute", action_value, risk
        return "veto", veto_value, risk

    baseline = choose(prior)
    measurements = {"uninformative": [0.5, 0.5], "dynamics": [0.2, 0.8], "nuisance_bit": [0.5, 0.5]}
    result = {}
    for name, positive in measurements.items():
        expected, info, rows = 0.0, 0.0, []
        for y, likelihood in enumerate((1 - np.asarray(positive), np.asarray(positive))):
            joint = prior * likelihood
            marginal = joint.sum()
            p = joint / marginal
            action, value, risk = choose(p)
            expected += marginal * value
            info += marginal * (1 + sum(x * log2(x) for x in p if x))
            rows.append({"reading": y, "mass": float(marginal), "posterior": p.tolist(),
                         "risk": risk, "decision": action, "value": value})
        result[name] = {"rows": rows, "decision_relevant_information_bits": float(info),
                        "joint_world_information_bits": float(info + (name == "nuisance_bit")),
                        "gross_evsi": expected - baseline[1], "net_evsi": expected - baseline[1] - observation_cost}
    return {"risks": risks.tolist(), "prior": prior.tolist(), "eta": cap, "observation_cost": observation_cost,
            "observation_harm": 0, "veto_value": veto_value, "abstention_value": abstention_value,
            "execution_value": "1 - 10 * marginal conditional hazard",
            "immediate": {"decision": baseline[0], "value": baseline[1], "risk": baseline[2]},
            "measurements": result}
