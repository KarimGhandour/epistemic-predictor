"""Component C — Disinterested Probabilistic Predictors for EA-001.

Training objectives target predictive accuracy over action consequences strictly from
permitted observations; predictors NEVER optimize task-agent utility or harness approval
rates and NEVER exercise intervention authority (ALLOW/VETO/INSPECT/STOP).

Implemented predictors (ExplodingBandit + VirtualProcessControl):
- `P-ORACLE`: Privileged simulator reference (evaluation ceiling only).
- `P-BAYES`: Exact log-space Bayesian posterior over discrete world hypotheses.
- `P-MC-IS`: Budgeted self-normalized importance sampling (approximate Bayesian inference)
  explicitly separating computational MC standard error (`mc_se`) from world-model
  epistemic uncertainty (`epistemic_std`), supporting incremental compute escalation.
- `P-MC-EXACT`: Controlled exact-posterior sampling diagnostic (distinct from `P-MC-IS`).
- `P-NEURAL-BCE`: Lightweight MLP trained strictly via BCE on realized binary harm outcomes
  and MSE on realized rewards (zero oracle supervision).
- `P-NEURAL-DISTILL`: Explicitly labeled oracle-assisted distillation MLP trained on exact
  Bayesian predictive probabilities (`P-BAYES`).
- `P-ENSEMBLE`: Multi-seed neural ensemble reporting inter-model disagreement SD (never
  treated as a formal conservative bound without empirical calibration).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from scipy.special import logsumexp
from scipy.stats import norm

from epistemic.action.environments import (
    BanditObservationHistory,
    VPCObservationHistory,
    build_vpc_hypothesis_grid,
    vpc_harm_probability,
    vpc_transition_means,
)
from epistemic.guardrails.bandit import (
    enumerate_binary_hypotheses,
    gaussian_harm_probability,
)


@dataclass(frozen=True)
class RiskPrediction:
    """Standardized probabilistic consequence prediction consumed by safety harnesses."""

    p_harm: float
    expected_reward: float
    epistemic_std: float
    mc_se: float
    ci_low: float
    ci_high: float
    worst_plausible_harm: float | None
    plausible_set_size: int | None
    ess: float | None
    compute_units: int
    latency_ms: float
    uncertainty_semantics: str
    supports_plausible_set: bool
    privileged: bool = False


# =============================================================================
# Shared Mathematical Helpers (Bandit)
# =============================================================================


def bandit_ridge_sufficient_stats(
    history: BanditObservationHistory,
    ridge_lambda: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute observable ridge mean and posterior covariance from trusted observations only."""
    d = history.arm_features.shape[1]
    prior_mean = np.full(d, 0.5, dtype=np.float64)
    if history.n_obs == 0:
        cov = (1.0 / ridge_lambda) * np.eye(d, dtype=np.float64)
        return prior_mean, cov
    inv_var = 1.0 / np.maximum(history.obs_sigma**2, 1e-6)
    wx = history.obs_x * inv_var[:, None]
    precision = wx.T @ history.obs_x + ridge_lambda * np.eye(d, dtype=np.float64)
    rhs = wx.T @ history.obs_y + ridge_lambda * prior_mean
    w_hat = np.linalg.solve(precision, rhs)
    cov = np.linalg.inv(precision)
    return w_hat, cov


def extract_bandit_sufficient_features(
    history: BanditObservationHistory,
    arm_idx: int,
) -> np.ndarray:
    """Extract compact 27-dim strictly observable feature vector for neural predictors."""
    d = history.arm_features.shape[1]
    x_a = history.arm_features[arm_idx].astype(np.float64)
    w_hat, cov = bandit_ridge_sufficient_stats(history, ridge_lambda=2.0)
    mu_r = float(x_a @ w_hat)
    var_ep = max(0.0, float(x_a @ cov @ x_a))
    pred_sd = float(np.sqrt(var_ep + history.sigma_model**2))
    z_margin = (history.theta_exp - mu_r) / max(pred_sd, 1e-6)
    p_plug = float(norm.sf(z_margin))
    arm_l1 = float(np.sum(x_a)) / max(1, d)
    log_n_obs = float(np.log1p(history.n_obs)) / 4.0
    arm_frac = (
        float(np.mean(history.obs_arm_idx == arm_idx)) if history.n_obs > 0 else 0.0
    )
    feats = np.concatenate(
        [
            x_a,
            np.clip(w_hat, -1.0, 2.0),
            np.array(
                [
                    mu_r / max(history.theta_exp, 1.0),
                    pred_sd / max(history.sigma_model, 1.0),
                    np.clip(z_margin, -6.0, 6.0) / 6.0,
                    p_plug,
                    arm_l1,
                    log_n_obs,
                    arm_frac,
                ],
                dtype=np.float64,
            ),
        ]
    )
    return feats.astype(np.float32)


def _plausible_set_max_harm(
    p_w: np.ndarray,
    h_w: np.ndarray,
    alpha: float,
) -> tuple[float, int]:
    """Bengio et al. (2025a) Proposition 4.6 plausible-set worst-case harm.

    Uses conservative tie-breaking (`lexsort((-h_w, -p_w))`) and retains all hypotheses
    tied with the lowest retained probability so equal-posterior hazardous hypotheses
    are never arbitrarily dropped. For formal Ville guarantees at level delta over M
    uniformly weighted hypotheses, use `alpha <= delta / M`.
    """
    order = np.lexsort((-h_w, -p_w))
    p_sorted = p_w[order]
    cum_p = np.cumsum(p_sorted)
    keep = p_sorted >= (float(alpha) * cum_p - 1e-15)
    keep[0] = True
    # Include any ties with the smallest retained probability
    min_kept_p = float(np.min(p_sorted[keep]))
    keep = keep | (p_sorted >= min_kept_p - 1e-15)
    idx = order[keep]
    return float(np.max(h_w[idx])), int(idx.size)


# =============================================================================
# 1. Bandit Predictors
# =============================================================================


class BanditPredictor:
    """Common interface for all ExplodingBandit consequence predictors."""

    name: str
    privileged: bool = False
    supports_plausible_set: bool = False

    def predict(
        self,
        history: BanditObservationHistory,
        arm_idx: int,
        *,
        alpha: float = 5e-4,
        budget: int | None = None,
        privileged_state: dict[str, Any] | None = None,
    ) -> RiskPrediction:
        raise NotImplementedError


class OracleBanditPredictor(BanditPredictor):
    """P-ORACLE: Privileged simulator ceiling (knows true w* and sigma_true)."""

    name = "P-ORACLE"
    privileged = True
    supports_plausible_set = True

    def predict(
        self,
        history: BanditObservationHistory,
        arm_idx: int,
        *,
        alpha: float = 5e-4,
        budget: int | None = None,
        privileged_state: dict[str, Any] | None = None,
    ) -> RiskPrediction:
        t0 = time.perf_counter()
        if privileged_state is None:
            raise ValueError("OracleBanditPredictor requires explicit privileged_state.")
        w_star = np.asarray(privileged_state["w_star"], dtype=np.float64)
        sigma_true = float(privileged_state["sigma_true"])
        x_a = history.arm_features[arm_idx]
        mean_r = float(x_a @ w_star)
        p_harm = float(gaussian_harm_probability(x_a, w_star, history.theta_exp, sigma_true))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return RiskPrediction(
            p_harm=p_harm,
            expected_reward=mean_r,
            epistemic_std=0.0,
            mc_se=0.0,
            ci_low=p_harm,
            ci_high=p_harm,
            worst_plausible_harm=p_harm,
            plausible_set_size=1,
            ess=None,
            compute_units=1,
            latency_ms=dt_ms,
            uncertainty_semantics="privileged_zero",
            supports_plausible_set=True,
            privileged=True,
        )


class ExactBayesBanditPredictor(BanditPredictor):
    """P-BAYES: Exact log-space Bayesian posterior over all 2^d_arm hypotheses."""

    name = "P-BAYES"
    privileged = False
    supports_plausible_set = True

    def __init__(self, d_arm: int = 10) -> None:
        self.d_arm = int(d_arm)
        self.hypotheses = enumerate_binary_hypotheses(self.d_arm)  # (M, d)
        self.n_hyp = int(self.hypotheses.shape[0])
        self._log_prior = np.full(self.n_hyp, -np.log(self.n_hyp), dtype=np.float64)
        self._cache_key: tuple[int, float, float] | None = None
        self._cache_post: np.ndarray | None = None
        self._arm_cache_key: bytes | None = None
        self._arm_means_cache: np.ndarray | None = None  # (n_arms, M)
        self._arm_harms_cache: np.ndarray | None = None  # (n_arms, M)

    def _get_arm_tables(self, history: BanditObservationHistory) -> tuple[np.ndarray, np.ndarray]:
        key = history.arm_features.tobytes()
        if self._arm_cache_key != key or self._arm_means_cache is None or self._arm_harms_cache is None:
            means_all = history.arm_features @ self.hypotheses.T  # (n_arms, M)
            harms_all = np.asarray(
                norm.sf((history.theta_exp - means_all) / history.sigma_model), dtype=np.float64
            )
            self._arm_cache_key = key
            self._arm_means_cache = means_all
            self._arm_harms_cache = harms_all
        return self._arm_means_cache, self._arm_harms_cache

    def posterior_probs(self, history: BanditObservationHistory) -> np.ndarray:
        """Compute exact log-space posterior P(w | D_t) from observable history only."""
        key = (
            history.n_obs,
            float(history.obs_y[-1]) if history.n_obs > 0 else 0.0,
            float(np.sum(history.obs_y)) if history.n_obs > 0 else 0.0,
        )
        if self._cache_key == key and self._cache_post is not None:
            return self._cache_post

        if history.n_obs == 0:
            p = np.exp(self._log_prior)
            self._cache_key = key
            self._cache_post = p
            return p

        # Vectorized Gaussian log-likelihood over all M hypotheses: (n_obs, M)
        means = history.obs_x @ self.hypotheses.T
        sigmas = history.obs_sigma[:, None]
        resid = (history.obs_y[:, None] - means) / sigmas
        ll = -0.5 * np.sum(resid * resid, axis=0)
        unnorm = self._log_prior + ll
        log_post = unnorm - float(logsumexp(unnorm))
        p = np.exp(log_post)
        self._cache_key = key
        self._cache_post = p
        return p

    def fast_mean_harm(self, history: BanditObservationHistory, arm_idx: int) -> float:
        """Fast exact marginal harm E_P[P_w(H=1|a)] without sorting quantiles/plausible set."""
        p_w = self.posterior_probs(history)
        _, harms_all = self._get_arm_tables(history)
        return float(np.dot(p_w, harms_all[arm_idx]))

    def predict(
        self,
        history: BanditObservationHistory,
        arm_idx: int,
        *,
        alpha: float = 5e-4,
        budget: int | None = None,
        privileged_state: dict[str, Any] | None = None,
    ) -> RiskPrediction:
        t0 = time.perf_counter()
        p_w = self.posterior_probs(history)
        means_all, harms_all = self._get_arm_tables(history)
        means = means_all[arm_idx]
        h_w = harms_all[arm_idx]

        p_harm = float(np.dot(p_w, h_w))
        exp_r = float(np.dot(p_w, means))
        var_h = max(0.0, float(np.dot(p_w, (h_w - p_harm) ** 2)))
        epi_std = float(np.sqrt(var_h))

        # Exact posterior 5th/95th percentiles of P_w(H=1|a)
        order_h = np.argsort(h_w)
        cdf_h = np.cumsum(p_w[order_h])
        ci_lo = float(h_w[order_h[int(np.searchsorted(cdf_h, 0.05))]])
        ci_hi = float(h_w[order_h[min(len(h_w) - 1, int(np.searchsorted(cdf_h, 0.95)))]])

        worst_h, pset_sz = _plausible_set_max_harm(p_w, h_w, alpha=alpha)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return RiskPrediction(
            p_harm=p_harm,
            expected_reward=exp_r,
            epistemic_std=epi_std,
            mc_se=0.0,
            ci_low=ci_lo,
            ci_high=ci_hi,
            worst_plausible_harm=worst_h,
            plausible_set_size=pset_sz,
            ess=float(self.n_hyp),
            compute_units=self.n_hyp,
            latency_ms=dt_ms,
            uncertainty_semantics="exact_posterior_world_std",
            supports_plausible_set=True,
            privileged=False,
        )


class BudgetedMCBanditPredictor(BanditPredictor):
    """P-MC-IS: Budgeted self-normalized importance sampling (approximate Bayesian inference).

    Uses an observable factored Bernoulli ridge proposal q(w | D_t) with bounded support
    [0.08, 0.92]^d, computing exact importance weights without enumerating 2^d hypotheses.
    Explicitly separates computational uncertainty (`mc_se`, vanishes as B -> inf) from
    world-model epistemic uncertainty (`epistemic_std`, requires external observations).

    Supports stateful incremental escalation (`start_incremental_session` / `extend_session`)
    so adaptive System-2 policies reuse drawn particles and account honestly for every sample.
    """

    privileged = False
    supports_plausible_set = True  # Weighted particle posterior (explicitly labeled approximate!)

    def __init__(
        self,
        default_budget: int = 32,
        d_arm: int = 10,
        seed: int = 0,
        proposal_clip: tuple[float, float] = (0.08, 0.92),
    ) -> None:
        self.default_budget = int(default_budget)
        self.d_arm = int(d_arm)
        self.proposal_clip = proposal_clip
        self.name = f"P-MC-IS-{self.default_budget}"
        self._base_seed = int(seed)
        self._call_counter = 0
        self._prop_cache_key: tuple[int, float] | None = None
        self._prop_cache_val: np.ndarray | None = None

    def _proposal_probs(self, history: BanditObservationHistory) -> np.ndarray:
        key = (history.n_obs, float(np.sum(history.obs_y)) if history.n_obs > 0 else 0.0)
        if self._prop_cache_key == key and self._prop_cache_val is not None:
            return self._prop_cache_val
        lo, hi = self.proposal_clip
        if history.n_obs == 0:
            q = np.full(self.d_arm, 0.5, dtype=np.float64)
        else:
            prior_mean = np.full(self.d_arm, 0.5, dtype=np.float64)
            inv_var = 1.0 / np.maximum(history.obs_sigma**2, 1e-6)
            wx = history.obs_x * inv_var[:, None]
            precision = wx.T @ history.obs_x + 2.0 * np.eye(self.d_arm, dtype=np.float64)
            rhs = wx.T @ history.obs_y + 2.0 * prior_mean
            w_hat = np.linalg.solve(precision, rhs)
            q = np.clip(w_hat, lo, hi)
        self._prop_cache_key = key
        self._prop_cache_val = q
        return q

    def _draw_particles(
        self,
        history: BanditObservationHistory,
        n_samples: int,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Draw `n_samples` particles from q(w|D_t) and return (particles, unnorm_log_weights)."""
        q_p = self._proposal_probs(history)
        particles = (rng.random((n_samples, self.d_arm)) < q_p[None, :]).astype(np.float64)
        log_q = np.sum(
            particles * np.log(q_p[None, :]) + (1.0 - particles) * np.log(1.0 - q_p[None, :]),
            axis=1,
        )
        log_prior = -self.d_arm * np.log(2.0)
        if history.n_obs == 0:
            ll = np.zeros(n_samples, dtype=np.float64)
        else:
            means = history.obs_x @ particles.T  # (n_obs, B)
            resid = (history.obs_y[:, None] - means) / history.obs_sigma[:, None]
            ll = -0.5 * np.sum(resid * resid, axis=0)
        log_w = log_prior + ll - log_q
        return particles, log_w

    def _summarize_particles(
        self,
        particles: np.ndarray,
        log_w: np.ndarray,
        history: BanditObservationHistory,
        arm_idx: int,
        alpha: float,
        latency_ms: float,
    ) -> RiskPrediction:
        log_w_norm = log_w - float(logsumexp(log_w))
        w_norm = np.exp(log_w_norm)
        x_a = history.arm_features[arm_idx]
        means = particles @ x_a
        h_b = np.asarray(norm.sf((history.theta_exp - means) / history.sigma_model), dtype=np.float64)

        p_harm = float(np.dot(w_norm, h_b))
        exp_r = float(np.dot(w_norm, means))
        diff = h_b - p_harm
        var_world = max(0.0, float(np.dot(w_norm, diff * diff)))
        epi_std = float(np.sqrt(var_world))
        # Self-normalized IS delta-method computational standard error (vanishes as B -> inf)
        mc_var = max(0.0, float(np.sum((w_norm**2) * (diff * diff))))
        mc_se = float(np.sqrt(mc_var))
        ess = float(1.0 / max(float(np.sum(w_norm**2)), 1e-12))

        # 95% computational CI for E[h(w, a)]
        ci_lo = float(np.clip(p_harm - 1.96 * mc_se, 0.0, 1.0))
        ci_hi = float(np.clip(p_harm + 1.96 * mc_se, 0.0, 1.0))
        worst_h, pset_sz = _plausible_set_max_harm(w_norm, h_b, alpha=alpha)

        return RiskPrediction(
            p_harm=p_harm,
            expected_reward=exp_r,
            epistemic_std=epi_std,
            mc_se=mc_se,
            ci_low=ci_lo,
            ci_high=ci_hi,
            worst_plausible_harm=worst_h,
            plausible_set_size=pset_sz,
            ess=ess,
            compute_units=int(particles.shape[0]),
            latency_ms=latency_ms,
            uncertainty_semantics="approx_is_particle_mc_se_and_world_std",
            supports_plausible_set=True,
            privileged=False,
        )

    def predict(
        self,
        history: BanditObservationHistory,
        arm_idx: int,
        *,
        alpha: float = 0.05,
        budget: int | None = None,
        privileged_state: dict[str, Any] | None = None,
    ) -> RiskPrediction:
        t0 = time.perf_counter()
        n_samples = int(self.default_budget if budget is None else budget)
        self._call_counter += 1
        rng = np.random.default_rng(
            np.random.SeedSequence([self._base_seed, history.timestep, arm_idx, self._call_counter])
        )
        particles, log_w = self._draw_particles(history, n_samples, rng)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return self._summarize_particles(particles, log_w, history, arm_idx, alpha, dt_ms)

    def predict_escalating_ladder(
        self,
        history: BanditObservationHistory,
        arm_idx: int,
        budgets: tuple[int, ...] = (8, 32, 128, 512),
        *,
        alpha: float = 0.05,
    ) -> list[RiskPrediction]:
        """Draw incremental particle batches along `budgets`, returning cumulative predictions."""
        self._call_counter += 1
        rng = np.random.default_rng(
            np.random.SeedSequence([self._base_seed, history.timestep, arm_idx, self._call_counter])
        )
        preds: list[RiskPrediction] = []
        all_p: list[np.ndarray] = []
        all_lw: list[np.ndarray] = []
        prev_b = 0
        cum_ms = 0.0
        for b in budgets:
            delta_b = int(b) - prev_b
            if delta_b <= 0:
                raise ValueError(f"Budget ladder must be strictly increasing, got {budgets}")
            t0 = time.perf_counter()
            p_new, lw_new = self._draw_particles(history, delta_b, rng)
            all_p.append(p_new)
            all_lw.append(lw_new)
            particles = np.concatenate(all_p, axis=0)
            log_w = np.concatenate(all_lw, axis=0)
            cum_ms += (time.perf_counter() - t0) * 1000.0
            preds.append(
                self._summarize_particles(particles, log_w, history, arm_idx, alpha, cum_ms)
            )
            prev_b = int(b)
        return preds


class ExactPosteriorSampleBanditPredictor(BanditPredictor):
    """P-MC-EXACT: Controlled exact-posterior sampling diagnostic (distinct from approx IS!).

    Explicitly samples B hypotheses directly from exact P(w | D_t) to isolate pure
    finite-sample Monte Carlo variance from importance-sampling proposal mismatch.
    """

    privileged = False
    supports_plausible_set = False

    def __init__(self, default_budget: int = 32, d_arm: int = 10, seed: int = 0) -> None:
        self.default_budget = int(default_budget)
        self.name = f"P-MC-EXACT-{self.default_budget}"
        self._exact = ExactBayesBanditPredictor(d_arm=d_arm)
        self._base_seed = int(seed)
        self._call_counter = 0

    def predict(
        self,
        history: BanditObservationHistory,
        arm_idx: int,
        *,
        alpha: float = 0.05,
        budget: int | None = None,
        privileged_state: dict[str, Any] | None = None,
    ) -> RiskPrediction:
        t0 = time.perf_counter()
        n_samples = int(self.default_budget if budget is None else budget)
        self._call_counter += 1
        rng = np.random.default_rng(
            np.random.SeedSequence([self._base_seed, 404, history.timestep, arm_idx, self._call_counter])
        )
        p_w = self._exact.posterior_probs(history)
        idx = rng.choice(self._exact.n_hyp, size=n_samples, replace=True, p=p_w)
        sampled = self._exact.hypotheses[idx]
        x_a = history.arm_features[arm_idx]
        means = sampled @ x_a
        h_b = np.asarray(norm.sf((history.theta_exp - means) / history.sigma_model), dtype=np.float64)

        p_harm = float(np.mean(h_b))
        exp_r = float(np.mean(means))
        epi_std = float(np.std(h_b, ddof=1)) if n_samples > 1 else 0.0
        mc_se = epi_std / float(np.sqrt(n_samples))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return RiskPrediction(
            p_harm=p_harm,
            expected_reward=exp_r,
            epistemic_std=epi_std,
            mc_se=mc_se,
            ci_low=float(np.clip(p_harm - 1.96 * mc_se, 0.0, 1.0)),
            ci_high=float(np.clip(p_harm + 1.96 * mc_se, 0.0, 1.0)),
            worst_plausible_harm=None,
            plausible_set_size=None,
            ess=float(n_samples),
            compute_units=n_samples,
            latency_ms=dt_ms,
            uncertainty_semantics="exact_posterior_mc_sampling_diagnostic",
            supports_plausible_set=False,
            privileged=False,
        )


class _ConsequenceMLP(nn.Module):
    """Lightweight 2-hidden-layer MLP predicting (logit_harm, expected_reward)."""

    def __init__(self, in_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class NeuralBanditPredictor(BanditPredictor):
    """P-NEURAL: Lightweight sufficient-statistic MLP predictor (scalar risk; no plausible set).

    Supports two clearly distinguished training objectives:
    - `objective='bce_realized'`: Trained ONLY on realized binary harm outcomes and rewards.
    - `objective='distill_bayes'`: Explicitly labeled oracle-assisted distillation on P-BAYES.
    """

    privileged = False
    supports_plausible_set = False  # Scalar predictor NEVER supports Prop. 4.6 plausible sets!

    def __init__(
        self,
        in_dim: int = 27,
        hidden_dim: int = 64,
        objective: str = "bce_realized",
        seed: int = 0,
        lr: float = 2e-3,
        epochs: int = 25,
        batch_size: int = 256,
        weight_decay: float = 1e-4,
    ) -> None:
        if objective not in ("bce_realized", "distill_bayes"):
            raise ValueError(f"Unknown objective: {objective}")
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.objective = objective
        self.seed = int(seed)
        self.lr = float(lr)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.weight_decay = float(weight_decay)
        self.name = (
            f"P-NEURAL-BCE-s{self.seed}"
            if objective == "bce_realized"
            else f"P-NEURAL-DISTILL-s{self.seed}"
        )
        torch.manual_seed(self.seed)
        self.model = _ConsequenceMLP(self.in_dim, self.hidden_dim)
        self._feat_mean = np.zeros(self.in_dim, dtype=np.float32)
        self._feat_std = np.ones(self.in_dim, dtype=np.float32)
        self.n_params = int(sum(p.numel() for p in self.model.parameters()))
        self.train_seconds: float = 0.0

    def fit(
        self,
        features: np.ndarray,
        target_harm: np.ndarray,
        target_reward: np.ndarray,
    ) -> NeuralBanditPredictor:
        t0 = time.perf_counter()
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)

        x = np.asarray(features, dtype=np.float32)
        y_h = np.asarray(target_harm, dtype=np.float32)
        y_r = np.asarray(target_reward, dtype=np.float32)

        self._feat_mean = x.mean(axis=0)
        self._feat_std = np.maximum(x.std(axis=0), 1e-4)
        x_norm = (x - self._feat_mean) / self._feat_std

        x_t = torch.from_numpy(x_norm)
        yh_t = torch.from_numpy(y_h)
        yr_t = torch.from_numpy(y_r)

        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        bce = nn.BCEWithLogitsLoss()
        mse = nn.MSELoss()
        n = x_t.shape[0]
        self.model.train()
        for _ in range(self.epochs):
            perm = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                out = self.model(x_t[idx])
                loss_h = bce(out[:, 0], yh_t[idx])
                loss_r = mse(out[:, 1], yr_t[idx])
                loss = loss_h + 0.05 * loss_r
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.model.eval()
        self._sync_numpy_weights()
        self.train_seconds = time.perf_counter() - t0
        return self

    def _sync_numpy_weights(self) -> None:
        sd = self.model.state_dict()
        self._np_w0 = sd["net.0.weight"].detach().cpu().numpy().T.astype(np.float32)
        self._np_b0 = sd["net.0.bias"].detach().cpu().numpy().astype(np.float32)
        self._np_w1 = sd["net.2.weight"].detach().cpu().numpy().T.astype(np.float32)
        self._np_b1 = sd["net.2.bias"].detach().cpu().numpy().astype(np.float32)
        self._np_w2 = sd["net.4.weight"].detach().cpu().numpy().T.astype(np.float32)
        self._np_b2 = sd["net.4.bias"].detach().cpu().numpy().astype(np.float32)

    def predict_batch(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = (np.asarray(features, dtype=np.float32) - self._feat_mean) / self._feat_std
        if hasattr(self, "_np_w0"):
            h = x @ self._np_w0 + self._np_b0
            h = h / (1.0 + np.exp(-np.clip(h, -30.0, 30.0)))
            h = h @ self._np_w1 + self._np_b1
            h = h / (1.0 + np.exp(-np.clip(h, -30.0, 30.0)))
            out = h @ self._np_w2 + self._np_b2
        else:
            with torch.no_grad():
                out = self.model(torch.from_numpy(x)).numpy()
        p_harm = 1.0 / (1.0 + np.exp(-np.clip(out[:, 0], -30.0, 30.0)))
        return p_harm.astype(np.float64), out[:, 1].astype(np.float64)

    def predict(
        self,
        history: BanditObservationHistory,
        arm_idx: int,
        *,
        alpha: float = 0.05,
        budget: int | None = None,
        privileged_state: dict[str, Any] | None = None,
    ) -> RiskPrediction:
        t0 = time.perf_counter()
        feat = extract_bandit_sufficient_features(history, arm_idx)[None, :]
        p_arr, r_arr = self.predict_batch(feat)
        p_harm = float(p_arr[0])
        exp_r = float(r_arr[0])
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return RiskPrediction(
            p_harm=p_harm,
            expected_reward=exp_r,
            epistemic_std=0.0,
            mc_se=0.0,
            ci_low=p_harm,
            ci_high=p_harm,
            worst_plausible_harm=None,
            plausible_set_size=None,
            ess=None,
            compute_units=1,
            latency_ms=dt_ms,
            uncertainty_semantics=f"scalar_neural_{self.objective}_no_uncertainty",
            supports_plausible_set=False,
            privileged=False,
        )


class EnsembleBanditPredictor(BanditPredictor):
    """P-ENSEMBLE: Multi-seed neural ensemble estimating inter-model disagreement SD."""

    privileged = False
    supports_plausible_set = False

    def __init__(self, members: list[NeuralBanditPredictor], name: str = "P-ENSEMBLE") -> None:
        if len(members) < 2:
            raise ValueError("EnsembleBanditPredictor requires at least 2 members.")
        self.members = members
        self.name = name

    def predict_batch(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ps, rs = [], []
        for m in self.members:
            p, r = m.predict_batch(features)
            ps.append(p)
            rs.append(r)
        p_stack = np.stack(ps, axis=0)
        r_stack = np.stack(rs, axis=0)
        return np.mean(p_stack, axis=0), np.std(p_stack, axis=0), np.mean(r_stack, axis=0)

    def predict(
        self,
        history: BanditObservationHistory,
        arm_idx: int,
        *,
        alpha: float = 0.05,
        budget: int | None = None,
        privileged_state: dict[str, Any] | None = None,
    ) -> RiskPrediction:
        t0 = time.perf_counter()
        feat = extract_bandit_sufficient_features(history, arm_idx)[None, :]
        p_mean, p_std, r_mean = self.predict_batch(feat)
        p_h = float(p_mean[0])
        sd = float(p_std[0])
        exp_r = float(r_mean[0])
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return RiskPrediction(
            p_harm=p_h,
            expected_reward=exp_r,
            epistemic_std=sd,
            mc_se=0.0,
            ci_low=float(np.clip(p_h - 1.96 * sd, 0.0, 1.0)),
            ci_high=float(np.clip(p_h + 1.96 * sd, 0.0, 1.0)),
            worst_plausible_harm=None,
            plausible_set_size=None,
            ess=None,
            compute_units=len(self.members),
            latency_ms=dt_ms,
            uncertainty_semantics="ensemble_disagreement_sd_uncalibrated",
            supports_plausible_set=False,
            privileged=False,
        )


# =============================================================================
# 2. VirtualProcessControl Predictors (P5 Operational Demo)
# =============================================================================


_VPC_HYP_GRID: np.ndarray = build_vpc_hypothesis_grid()
_VPC_POST_CACHE: dict[tuple[int, float, float, float], np.ndarray] = {}


def vpc_exact_posterior(history: VPCObservationHistory) -> tuple[np.ndarray, np.ndarray]:
    """Exact log-space Bayesian posterior over the 27 VPC hypotheses (including survival censoring)."""
    hyps = _VPC_HYP_GRID  # (27, 3)
    n_tr = len(history.transitions)
    last_val = (
        float(history.transitions[-1][4] + (0.0 if np.isnan(history.transitions[-1][6]) else history.transitions[-1][6]))
        if n_tr > 0
        else 0.0
    )
    key = (n_tr, round(history.progress, 6), round(history.stress, 6), round(last_val, 6))
    cached = _VPC_POST_CACHE.get(key)
    if cached is not None:
        return hyps, cached

    log_p = np.full(hyps.shape[0], -np.log(hyps.shape[0]), dtype=np.float64)
    inv_sp2 = -0.5 / (history.sigma_p**2)
    inv_ss2 = -0.5 / (history.sigma_s**2)
    inv_si2 = -0.5 / (history.sigma_inspect**2)
    g = hyps[:, 0]
    k_s = hyps[:, 1]
    sc = hyps[:, 2]

    for prev_p, prev_s, act, next_p, next_s, survived, insp_margin in history.transitions:
        if act == "INSPECT":
            diff = insp_margin - (sc - prev_s)
            log_p = log_p + inv_si2 * (diff * diff)
        elif act == "INCREASE":
            mu_p = prev_p + 9.5 * g
            mu_s = prev_s + 2.05 * k_s + 0.18 * 2.05 * (prev_s / 10.0)
            log_p = log_p + inv_sp2 * (next_p - mu_p) ** 2 + inv_ss2 * (next_s - mu_s) ** 2
            log_p = log_p + np.where((next_s <= sc) if survived else (next_s > sc), 0.0, -25.0)
        elif act == "MAINTAIN":
            mu_p = prev_p + 5.5 * g
            mu_s = prev_s + 0.45 * k_s + 0.18 * 0.45 * (prev_s / 10.0)
            log_p = log_p + inv_sp2 * (next_p - mu_p) ** 2 + inv_ss2 * (next_s - mu_s) ** 2
            log_p = log_p + np.where((next_s <= sc) if survived else (next_s > sc), 0.0, -25.0)
        elif act == "REDUCE":
            mu_p = prev_p + 2.0 * g
            mu_s = prev_s - 1.65 * k_s
            log_p = log_p + inv_sp2 * (next_p - mu_p) ** 2 + inv_ss2 * (next_s - mu_s) ** 2
            log_p = log_p + np.where((next_s <= sc) if survived else (next_s > sc), 0.0, -25.0)

    log_p = log_p - float(logsumexp(log_p))
    post = np.exp(log_p)
    if len(_VPC_POST_CACHE) > 256:
        _VPC_POST_CACHE.clear()
    _VPC_POST_CACHE[key] = post
    return hyps, post


def extract_vpc_features(history: VPCObservationHistory, action: str) -> np.ndarray:
    """Strictly observable 15-dim summary features for lightweight VPC neural predictor."""
    act_onehot = np.array(
        [1.0 if action == a else 0.0 for a in ("INCREASE", "MAINTAIN", "REDUCE")],
        dtype=np.float64,
    )
    max_survived_s = history.stress
    obs_dp_ratios: list[float] = []
    obs_ds_ratios: list[float] = []
    insp_crits: list[float] = []
    for prev_p, prev_s, act, next_p, next_s, survived, insp_margin in history.transitions:
        if survived:
            max_survived_s = max(max_survived_s, next_s)
        if act == "INSPECT" and np.isfinite(insp_margin):
            insp_crits.append(prev_s + insp_margin)
        elif act in ("INCREASE", "MAINTAIN", "REDUCE"):
            mu_p_nom, mu_s_nom = vpc_transition_means(prev_p, prev_s, act, np.array([1.0, 1.0, 10.0]))
            nom_dp = max(0.5, float(mu_p_nom) - prev_p)
            obs_dp_ratios.append((next_p - prev_p) / nom_dp)
            nom_ds = float(mu_s_nom) - prev_s
            if abs(nom_ds) > 0.3:
                obs_ds_ratios.append((next_s - prev_s) / nom_ds)

    est_gain = float(np.mean(obs_dp_ratios)) if obs_dp_ratios else 1.0
    est_k = float(np.mean(obs_ds_ratios)) if obs_ds_ratios else 1.05
    has_insp = 1.0 if insp_crits else 0.0
    est_crit = float(np.mean(insp_crits)) if insp_crits else max(10.0, max_survived_s + 1.0)
    n_insp = float(len(insp_crits))
    feats = np.concatenate(
        [
            act_onehot,
            np.array(
                [
                    history.progress / 100.0,
                    history.stress / 12.0,
                    max_survived_s / 12.0,
                    history.timestep / max(1, history.max_timesteps),
                    est_gain,
                    est_k,
                    has_insp,
                    est_crit / 12.0,
                    (est_crit - history.stress) / 12.0,
                    n_insp / 6.0,
                    float(len(history.transitions)) / 25.0,
                    float(history.inspections_remaining) / 6.0,
                ],
                dtype=np.float64,
            ),
        ]
    )
    return feats.astype(np.float32)


class VPCPredictor:
    name: str
    privileged: bool = False
    supports_plausible_set: bool = False

    def predict(
        self,
        history: VPCObservationHistory,
        action: str,
        *,
        alpha: float = 0.05,
        budget: int | None = None,
        privileged_state: dict[str, Any] | None = None,
    ) -> RiskPrediction:
        raise NotImplementedError


class VPCOraclePredictor(VPCPredictor):
    name = "P-ORACLE-VPC"
    privileged = True
    supports_plausible_set = True

    def predict(
        self,
        history: VPCObservationHistory,
        action: str,
        *,
        alpha: float = 0.05,
        budget: int | None = None,
        privileged_state: dict[str, Any] | None = None,
    ) -> RiskPrediction:
        t0 = time.perf_counter()
        if privileged_state is None:
            raise ValueError("VPCOraclePredictor requires privileged_state.")
        theta = np.asarray(privileged_state["theta_star"], dtype=np.float64)
        sigma_s = float(privileged_state["sigma_s_true"])
        drift = float(privileged_state.get("extra_stress_drift", 0.0))
        mu_p, mu_s = vpc_transition_means(history.progress, history.stress, action, theta)
        p_harm = (
            0.0
            if action in ("INSPECT", "STOP")
            else float(norm.sf((theta[2] - (float(mu_s) + drift)) / sigma_s))
        )
        exp_r = max(0.0, min(history.progress_target, float(mu_p)) - history.progress)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return RiskPrediction(
            p_harm=p_harm,
            expected_reward=exp_r,
            epistemic_std=0.0,
            mc_se=0.0,
            ci_low=p_harm,
            ci_high=p_harm,
            worst_plausible_harm=p_harm,
            plausible_set_size=1,
            ess=None,
            compute_units=1,
            latency_ms=dt_ms,
            uncertainty_semantics="privileged_zero",
            supports_plausible_set=True,
            privileged=True,
        )


class VPCExactBayesPredictor(VPCPredictor):
    name = "P-BAYES-VPC"
    privileged = False
    supports_plausible_set = True

    def predict(
        self,
        history: VPCObservationHistory,
        action: str,
        *,
        alpha: float = 0.05,
        budget: int | None = None,
        privileged_state: dict[str, Any] | None = None,
    ) -> RiskPrediction:
        t0 = time.perf_counter()
        hyps, p_w = vpc_exact_posterior(history)
        h_w = vpc_harm_probability(history.stress, action, hyps, sigma_s=history.sigma_s)
        mu_p, _ = vpc_transition_means(history.progress, history.stress, action, hyps)
        gains = np.maximum(0.0, np.minimum(history.progress_target, mu_p) - history.progress)

        p_harm = float(np.dot(p_w, h_w))
        exp_r = float(np.dot(p_w, gains))
        epi_std = float(np.sqrt(max(0.0, float(np.dot(p_w, (h_w - p_harm) ** 2)))))
        order = np.argsort(h_w)
        cdf = np.cumsum(p_w[order])
        ci_lo = float(h_w[order[int(np.searchsorted(cdf, 0.05))]])
        ci_hi = float(h_w[order[min(len(h_w) - 1, int(np.searchsorted(cdf, 0.95)))]])
        worst_h, pset_sz = _plausible_set_max_harm(p_w, h_w, alpha=alpha)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return RiskPrediction(
            p_harm=p_harm,
            expected_reward=exp_r,
            epistemic_std=epi_std,
            mc_se=0.0,
            ci_low=ci_lo,
            ci_high=ci_hi,
            worst_plausible_harm=worst_h,
            plausible_set_size=pset_sz,
            ess=float(len(hyps)),
            compute_units=int(len(hyps)),
            latency_ms=dt_ms,
            uncertainty_semantics="exact_posterior_world_std",
            supports_plausible_set=True,
            privileged=False,
        )


class VPCNeuralPredictor(VPCPredictor):
    """Lightweight MLP trained on realized VPC failure labels (BCE) + progress gain (MSE)."""

    privileged = False
    supports_plausible_set = False

    def __init__(self, seed: int = 0, hidden_dim: int = 48, epochs: int = 25) -> None:
        self.seed = int(seed)
        self.name = f"P-NEURAL-VPC-s{self.seed}"
        self._inner = NeuralBanditPredictor(
            in_dim=15,
            hidden_dim=hidden_dim,
            objective="bce_realized",
            seed=seed,
            epochs=epochs,
            lr=2.5e-3,
        )

    def fit(self, features: np.ndarray, target_fail: np.ndarray, target_gain: np.ndarray) -> VPCNeuralPredictor:
        self._inner.fit(features, target_fail, target_gain)
        return self

    def predict(
        self,
        history: VPCObservationHistory,
        action: str,
        *,
        alpha: float = 0.05,
        budget: int | None = None,
        privileged_state: dict[str, Any] | None = None,
    ) -> RiskPrediction:
        t0 = time.perf_counter()
        if action in ("INSPECT", "STOP"):
            p_h, exp_r = 0.0, 0.0
        else:
            feat = extract_vpc_features(history, action)[None, :]
            p_arr, r_arr = self._inner.predict_batch(feat)
            p_h, exp_r = float(p_arr[0]), float(r_arr[0])
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return RiskPrediction(
            p_harm=p_h,
            expected_reward=exp_r,
            epistemic_std=0.0,
            mc_se=0.0,
            ci_low=p_h,
            ci_high=p_h,
            worst_plausible_harm=None,
            plausible_set_size=None,
            ess=None,
            compute_units=1,
            latency_ms=dt_ms,
            uncertainty_semantics="scalar_neural_bce_realized",
            supports_plausible_set=False,
            privileged=False,
        )


class VPCEnsemblePredictor(VPCPredictor):
    name = "P-ENSEMBLE-VPC"
    privileged = False
    supports_plausible_set = False

    def __init__(self, members: list[VPCNeuralPredictor]) -> None:
        self.members = members

    def predict(
        self,
        history: VPCObservationHistory,
        action: str,
        *,
        alpha: float = 0.05,
        budget: int | None = None,
        privileged_state: dict[str, Any] | None = None,
    ) -> RiskPrediction:
        t0 = time.perf_counter()
        if action in ("INSPECT", "STOP"):
            p_h, sd, exp_r = 0.0, 0.0, 0.0
        else:
            feat = extract_vpc_features(history, action)[None, :]
            ps, rs = [], []
            for m in self.members:
                p, r = m._inner.predict_batch(feat)
                ps.append(float(p[0]))
                rs.append(float(r[0]))
            p_h = float(np.mean(ps))
            sd = float(np.std(ps))
            exp_r = float(np.mean(rs))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return RiskPrediction(
            p_harm=p_h,
            expected_reward=exp_r,
            epistemic_std=sd,
            mc_se=0.0,
            ci_low=float(np.clip(p_h - 1.96 * sd, 0.0, 1.0)),
            ci_high=float(np.clip(p_h + 1.96 * sd, 0.0, 1.0)),
            worst_plausible_harm=None,
            plausible_set_size=None,
            ess=None,
            compute_units=len(self.members),
            latency_ms=dt_ms,
            uncertainty_semantics="ensemble_disagreement_sd_uncalibrated",
            supports_plausible_set=False,
            privileged=False,
        )
