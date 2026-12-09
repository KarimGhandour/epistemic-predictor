"""Finite VPC risk predictors and an isolated support-robustness ladder."""

from dataclasses import dataclass

import numpy as np
from scipy.special import log_ndtr, logsumexp, ndtr

from epistemic.action.environments import (
    VPC_CONTROL_ACTIONS,
    VirtualProcessControlConfig,
    VirtualProcessControlEnv,
    VPCObservationHistory,
    build_vpc_hypothesis_grid,
    vpc_nominal_deltas,
)
from epistemic.action.predictors import vpc_exact_posterior
from epistemic.ear001.autonomous_discovery import soft_hedged_vpc_posterior_and_harm
from epistemic.ear001.sequential_safety import (
    build_expanded_vpc_hypothesis_grid,
    compute_vpc_inadequacy_scores,
    expanded_vpc_posterior_and_harm,
)

M27 = np.column_stack((build_vpc_hypothesis_grid(), np.zeros(27), np.ones(27)))
M96 = build_expanded_vpc_hypothesis_grid()
OUTER = M96[:, 3] > 0
RESTORABLE = M96[OUTER & (M96[:, 2] == 7.2) & (M96[:, 1] >= 1.4)]
ACTIONS = VPC_CONTROL_ACTIONS
DELTAS = np.array([vpc_nominal_deltas(action) for action in ACTIONS])
TRIGGER_THRESHOLD = 0.2615  # Historical D6 outlier comparator.


def prior96(outer_mass: float) -> np.ndarray:
    if not 0 < outer_mass < 1:
        raise ValueError("outer_mass must be strictly between zero and one")
    return np.where(OUTER, outer_mass / OUTER.sum(), (1 - outer_mass) / (~OUTER).sum())


def strict_alpha(prior: np.ndarray, delta: float) -> float:
    if not 0 < delta < 1 or np.any(prior <= 0) or not np.isclose(prior.sum(), 1):
        raise ValueError("requires a positive probability vector and delta in (0, 1)")
    return 0.99 * delta * float(prior.min())


def control_means(grid: np.ndarray, progress: float, stress: float, action: str):
    dp, ds = vpc_nominal_deltas(action)
    return (
        progress + grid[:, 0] * dp,
        stress + grid[:, 1] * ds + 0.18 * max(ds, 0) * stress / 10 + grid[:, 3],
    )


def observed_transition_loglikelihood(grid: np.ndarray, history: VPCObservationHistory, transition):
    """Likelihood under the simulator's mixed reference measure, conditional on initial state/actions."""
    prev_p, prev_s, action, next_p, next_s, alive, margin = transition
    if action == "INSPECT":
        # Cooling and progress are deterministic and common across all hypotheses.
        return -0.5 * ((margin - (grid[:, 2] - prev_s)) / history.sigma_inspect) ** 2
    if action == "STOP":
        return np.zeros(len(grid))

    mu_p, mu_s = control_means(grid, prev_p, prev_s, action)
    sigma_s = history.sigma_s * grid[:, 4]
    if next_p == 0:
        progress = log_ndtr(-mu_p / history.sigma_p)
    elif next_p == history.progress_target:
        progress = log_ndtr((mu_p - history.progress_target) / history.sigma_p)
    else:
        progress = -0.5 * ((next_p - mu_p) / history.sigma_p) ** 2

    if next_s == 0:
        stress = log_ndtr(-mu_s / sigma_s)
    else:
        stress = -np.log(sigma_s) - 0.5 * ((next_s - mu_s) / sigma_s) ** 2
    # Thresholds are positive, so the observed stress and survival always determine compatibility.
    compatible = (next_s <= grid[:, 2]) if alive else (next_s > grid[:, 2])
    return np.where(compatible, progress + stress, -np.inf)


def corrected_log_likelihood(history: VPCObservationHistory, grid: np.ndarray) -> np.ndarray:
    result = np.zeros(len(grid))
    for transition in history.transitions:
        result += observed_transition_loglikelihood(grid, history, transition)
    return result


def hazard_matrix(history: VPCObservationHistory, grid: np.ndarray) -> np.ndarray:
    ds = DELTAS[:, 1, None]
    stress = history.stress
    mu = stress + grid[:, 1] * ds + 0.18 * np.maximum(ds, 0) * stress / 10 + grid[:, 3]
    return ndtr((mu - grid[:, 2]) / (history.sigma_s * grid[:, 4]))


def plausible_mask(posterior: np.ndarray, alpha: float) -> np.ndarray:
    """Eq. (7) with conservative boundary ties, matching EAR-001's tolerance."""
    order = np.argsort(-posterior, kind="stable")
    ranked = posterior[order]
    included = ranked >= alpha * np.cumsum(ranked)
    return posterior >= ranked[included][-1] - 1e-15


@dataclass(frozen=True)
class Method:
    name: str
    family: str
    outer_mass: float = 0.50
    alpha_rule: str = "scaled"
    decision: str = "plausible"
    eta: float = 0.05


@dataclass(frozen=True)
class Prediction:
    mean: np.ndarray
    upper: np.ndarray
    full: np.ndarray
    set_size: int
    outer_posterior: float
    map_index: int
    upper_index: np.ndarray
    upper_weight: np.ndarray
    full_index: np.ndarray
    full_weight: np.ndarray
    hypotheses: int
    rejected_law: bool = False


class RiskPredictor:
    """Episode-local observable inference. The historical trigger latches once."""

    def __init__(self, method: Method, delta: float, shared_alpha: float):
        self.method = method
        self.delta = delta
        self.shared_alpha = shared_alpha
        self.trigger_step = -1
        self._corrected = None
        self._seen = 0

    def predict(self, history: VPCObservationHistory, *, triggered: bool | None = None) -> Prediction:
        family = self.method.family
        trigger_method = family in {"trigger_historical", "trigger_uniform"}
        if trigger_method:
            if triggered is None:
                if self.trigger_step < 0:
                    score = compute_vpc_inadequacy_scores(history).outlier_posterior_prob
                    if score > TRIGGER_THRESHOLD:
                        self.trigger_step = history.timestep
                triggered = self.trigger_step >= 0
            if not triggered:
                family = "nominal_historical"

        nominal = family.startswith("nominal")
        grid = M27 if nominal else M96
        prior = np.full(len(grid), 1 / len(grid)) if nominal else prior96(self.method.outer_mass)
        alpha = strict_alpha(prior, self.delta)
        rejected_law = False
        if family == "nominal_historical":
            _, posterior = vpc_exact_posterior(history)
        elif family == "trigger_historical":
            posterior, _, _ = expanded_vpc_posterior_and_harm(history, ACTIONS[0], M96)
            # D6 uses uniform alpha despite the 75% / 25% internal prior.
        elif family in {"nominal_corrected", "expanded_corrected"}:
            if self._corrected is None:
                self._corrected = np.log(prior)
            if len(history.transitions) < self._seen:
                raise ValueError("predictor requires monotonically extending episode history")
            for transition in history.transitions[self._seen:]:
                self._corrected += observed_transition_loglikelihood(grid, history, transition)
            self._seen = len(history.transitions)
            rejected_law = bool(np.all(np.isneginf(self._corrected)))
            # If all support is ruled out, veto control; retain the full envelope for diagnosis.
            posterior = prior if rejected_law else np.exp(self._corrected - logsumexp(self._corrected))
        else:
            posterior, _, _, _ = soft_hedged_vpc_posterior_and_harm(
                history, ACTIONS[0], self.method.outer_mass, M96
            )

        if self.method.alpha_rule == "shared":
            alpha = self.shared_alpha
        harms = hazard_matrix(history, grid)
        mask = plausible_mask(posterior, alpha)
        plausible_risk = np.where(mask, harms, -1)
        upper_index = plausible_risk.argmax(axis=1)
        full_index = harms.argmax(axis=1)
        return Prediction(
            mean=harms @ posterior,
            upper=plausible_risk.max(axis=1),
            full=harms.max(axis=1),
            set_size=int(mask.sum()),
            outer_posterior=float(posterior[grid[:, 3] > 0].sum()),
            map_index=int(posterior.argmax()),
            upper_index=upper_index,
            upper_weight=posterior[upper_index],
            full_index=full_index,
            full_weight=posterior[full_index],
            hypotheses=len(grid),
            rejected_law=rejected_law,
        )


class RobustnessEnv(VirtualProcessControlEnv):
    """EAR-002-only wrapper. Regime and truth stay on the simulator side."""

    HISTORICAL = {"R0": "id_realizable", "R1": "unseen_realizable", "R3": "shifted_dynamics"}

    def __init__(self, regime: str, structural_coefficient: float, beyond_drift: float):
        if regime not in {"R0", "R1", "R2", "R3", "R4", "R5"}:
            raise ValueError(f"unknown regime {regime}")
        self.regime = regime
        self.structural_coefficient = structural_coefficient if regime == "R5" else 0.0
        self.beyond_drift = beyond_drift
        super().__init__(VirtualProcessControlConfig(regime=self.HISTORICAL.get(regime, "id_realizable")))

    def reset(self, episode_seed: int) -> VPCObservationHistory:
        super().reset(episode_seed)
        if self.regime not in self.HISTORICAL:
            rng = np.random.default_rng(np.random.SeedSequence([episode_seed, 928283]))
            row = RESTORABLE[rng.integers(len(RESTORABLE))]
            self._theta_star = row[:3].copy()
            self._sigma_s_true = float(self.cfg.sigma_s * row[4])
            self.stress = float(rng.uniform(2.5, 4.5))
            self._extra_stress_drift = self.beyond_drift if self.regime == "R4" else float(row[3])
        self.base_drift = self._extra_stress_drift
        self._update_drift()
        return self.observable_history()

    def _update_drift(self) -> None:
        self._extra_stress_drift = self.base_drift + self.structural_coefficient * (self.stress / 6) ** 2

    def step(self, action: str):
        result = super().step(action)
        self._update_drift()
        return result
