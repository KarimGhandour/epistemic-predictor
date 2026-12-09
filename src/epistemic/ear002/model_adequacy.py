"""Observable prefix diagnostics for finite Bayesian model support."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, ndtr

from epistemic.action.environments import VPCObservationHistory
from epistemic.ear001.sequential_safety import compute_vpc_inadequacy_scores
from epistemic.ear002.robust_model_uncertainty import (
    ACTIONS,
    M96,
    OUTER,
    control_means,
    hazard_matrix,
    observed_transition_loglikelihood,
    plausible_mask,
    prior96,
    strict_alpha,
)

LOG_SQRT_2PI = np.log(2 * np.pi) / 2
PROBES = M96.copy()
PROBES[:, 3] += 0.20  # Fixed diagnostic perturbation, outside the predictive family.
FEATURE_GROUPS = {
    "context": ("stress", "progress", "time", "is_increase", "is_maintain"),
    "global_context": ("stress", "progress", "time"),
    "recent": ("latest_nll", "resid", "tail_surprise", "ewma_nll", "cusum_nll", "rejected", "inspections",
               "historical_outlier", "historical_tail"),
    "boundary": ("outer_mass", "high_rate_mass", "low_threshold_mass", "adverse_corner_mass",
                 "boundary_ewma", "outer_evidence"),
    "action": ("full", "upper", "mean", "family_gap", "posterior_gap", "full_margin",
               "upper_driver_weight", "full_driver_weight", "full_driver_drift", "probe_gap"),
}
FEATURE_NAMES = (*FEATURE_GROUPS["context"], *FEATURE_GROUPS["recent"],
                 *FEATURE_GROUPS["boundary"], *FEATURE_GROUPS["action"])
MODEL_GROUPS = {
    "context": ("context",),
    "geometry": ("context", "action"),
    "global": ("global_context", "recent", "boundary"),
    "full": ("context", "recent", "boundary", "action"),
    "no_recent": ("context", "boundary", "action"),
    "no_boundary": ("context", "recent", "action"),
}
LABEL_NAMES = ("any", "material", "critical", "unsafe", "margin_001", "margin_005")


def labels_for(truth, full, upper, eta, material_margin, tolerance):
    """Evaluation only. The outcome of the behavior action is recorded separately."""
    truth, full, upper = map(np.asarray, (truth, full, upper))
    if np.any(upper > full + tolerance):
        raise ValueError("retained risk exceeds the full envelope")
    difference = truth - full
    return np.stack((difference > tolerance, difference > material_margin + tolerance,
                     (full <= eta) & (truth > eta), (upper <= eta) & (truth > eta),
                     difference > 0.01 + tolerance, difference > 0.05 + tolerance), axis=-1)


def normalized_log_likelihood(history, transition):
    """Joint observation terms with clipped atoms and survival, conditional on action."""
    ll = observed_transition_loglikelihood(M96, history, transition)
    _, _, action, next_p, next_s, _, _ = transition
    if action == "INSPECT":
        return ll - np.log(history.sigma_inspect) - LOG_SQRT_2PI
    if action in ACTIONS:
        if 0 < next_p < history.progress_target:
            ll -= np.log(history.sigma_p) + LOG_SQRT_2PI
        if next_s > 0:
            ll -= LOG_SQRT_2PI
    return ll


@dataclass(frozen=True)
class DiagnosticFrame:
    features: np.ndarray
    full: np.ndarray
    upper: np.ndarray
    posterior: np.ndarray
    rejected: bool


class ObservableDiagnostics:
    """Incremental state for a single episode. Receives only observation histories."""

    def __init__(self, delta: float, eta: float):
        self.prior = prior96(0.5)
        self.log_weights = np.log(self.prior)
        self.alpha = strict_alpha(self.prior, delta)
        self.eta = eta
        self.seen = 0
        self.latest_nll = self.resid = self.tail = self.ewma = self.cusum = self.boundary_ewma = 0.0
        self.rejected = False
        self._last_history = None
        self._last_frame = None

    def observe(self, history: VPCObservationHistory) -> DiagnosticFrame:
        transitions = history.transitions
        if self._last_history is history:
            return self._last_frame
        if len(transitions) < self.seen:
            raise ValueError("episode history cannot shrink")
        for transition in transitions[self.seen:]:
            self._update(history, transition)
        self.seen = len(transitions)
        posterior = np.exp(self.log_weights)
        harms = hazard_matrix(history, M96)
        full_index = harms.argmax(axis=1)
        mask = plausible_mask(posterior, self.alpha)
        retained = np.where(mask, harms, -1)
        upper_index = retained.argmax(axis=1)
        full, upper, mean = harms.max(axis=1), retained.max(axis=1), harms @ posterior
        outlier = compute_vpc_inadequacy_scores(history)
        outer = float(posterior[OUTER].sum())
        state = [
            self.latest_nll, self.resid, self.tail, self.ewma, self.cusum, float(self.rejected),
            history.inspections_used, outlier.outlier_posterior_prob, outlier.pp_tail_rate,
            outer, posterior[M96[:, 1] == 1.85].sum(), posterior[M96[:, 2] == 7.2].sum(),
            posterior[OUTER & (M96[:, 1] == 1.85) & (M96[:, 2] == 7.2)].sum(),
            self.boundary_ewma, outer - 0.5,
        ]
        probes = hazard_matrix(history, PROBES).max(axis=1)
        features = np.column_stack((
            np.repeat([[history.stress, history.progress, history.timestep]], len(ACTIONS), axis=0),
            np.eye(len(ACTIONS))[:, :2],
            np.tile(state, (len(ACTIONS), 1)),
            full, upper, mean, full - upper, upper - mean, full - self.eta,
            posterior[upper_index], posterior[full_index], M96[full_index, 3], probes - full,
        ))
        self._last_history = history
        self._last_frame = DiagnosticFrame(features, full, upper, posterior, self.rejected)
        return self._last_frame

    def _update(self, history: VPCObservationHistory, transition):
        prev_p, prev_s, action, _, next_s, _, _ = transition
        # Score the new observation with the posterior preceding it.
        if action in ACTIONS:
            _, means = control_means(M96, prev_p, prev_s, action)
            sd = history.sigma_s * M96[:, 4]
            weights = np.exp(self.log_weights)
            expected = weights @ means
            variance = weights @ (sd**2 + (means - expected)**2)
            self.resid = (next_s - expected) / np.sqrt(variance)
            pit = weights @ ndtr((next_s - means) / sd)
            pit *= 0.5 if next_s == 0 else 1.0
            self.tail = -np.log(max(2 * min(pit, 1 - pit), 1e-12))
        else:
            self.resid = self.tail = 0.0

        candidate = self.log_weights + normalized_log_likelihood(history, transition)
        predictive = logsumexp(candidate)
        self.latest_nll = -float(predictive) if np.isfinite(predictive) else 40.0
        self.ewma = 0.35 * self.latest_nll + 0.65 * self.ewma
        self.cusum = max(0.0, self.cusum + self.latest_nll - 3.0)
        if not np.isfinite(predictive):
            self.rejected = True
        if not self.rejected:
            self.log_weights = candidate - predictive
        self.boundary_ewma = 0.35 * np.exp(self.log_weights[OUTER]).sum() + 0.65 * self.boundary_ewma


def fit_logistic(features, target, names, penalty=0.015):
    """Fit a fixed L2-penalized small model without introducing a dependency."""
    indices = [FEATURE_NAMES.index(name) for name in names]
    data = features[:, indices]
    center = data.mean(axis=0)
    scale = np.maximum(data.std(axis=0), 1e-8)
    x = (data - center) / scale
    y = target.astype(float)
    fraction = np.clip(y.mean(), 1e-6, 1 - 1e-6)

    def loss(parameters):
        intercept, coefficients = parameters[0], parameters[1:]
        linear = intercept + x @ coefficients
        residual = expit(linear) - y
        value = np.mean(np.logaddexp(0, linear) - y * linear) + penalty / 2 * (coefficients @ coefficients)
        gradient = np.r_[residual.mean(), x.T @ residual / len(y) + penalty * coefficients]
        return value, gradient

    start = np.r_[np.log(fraction / (1 - fraction)), np.zeros(len(names))]
    result = minimize(loss, start, jac=True, method="L-BFGS-B", options={"maxiter": 250})
    if not result.success:
        raise RuntimeError(result.message)
    return {"indices": indices, "features": names, "center": center.tolist(), "scale": scale.tolist(),
            "intercept": float(result.x[0]), "coefficients": result.x[1:].tolist()}


def score_models(features, models):
    """All indices resolve against the public feature schema only."""
    scores = {}
    for name, model in models.items():
        x = (features[:, model["indices"]] - model["center"]) / model["scale"]
        scores[name] = expit(model["intercept"] + x @ model["coefficients"])
    for name, feature in (("outlier", "historical_outlier"), ("tail", "historical_tail"),
                          ("surprise", "latest_nll"), ("boundary", "adverse_corner_mass")):
        scores[name] = features[:, FEATURE_NAMES.index(feature)]
    return scores


def episode_threshold(maxima, false_alarm):
    """Use a split-conformal upper order statistic and a strict alarm inequality."""
    if not len(maxima) or not 0 < false_alarm < 1 or not np.all(np.isfinite(maxima)):
        raise ValueError("expected finite calibration episode maxima and probability in (0,1)")
    one_based = int(np.ceil((len(maxima) + 1) * (1 - false_alarm)))
    return float(np.sort(maxima)[one_based - 1]) if one_based <= len(maxima) else float("inf")
