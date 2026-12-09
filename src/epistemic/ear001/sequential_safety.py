"""Directed Campaign 4 — EA-003: Horizon-Aware Risk Budgeting (3A), Model Inadequacy
Detection (3B), Decoupled Inadequacy Response Policies (3C), and Exact One-Step
Value of Information (3D).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm

from epistemic.action.environments import (
    VPC_CONTROL_ACTIONS,
    BanditObservationHistory,
    VPCObservationHistory,
    build_vpc_hypothesis_grid,
    vpc_harm_probability,
    vpc_nominal_deltas,
    vpc_transition_means,
)
from epistemic.action.predictors import ExactBayesBanditPredictor, vpc_exact_posterior

STRICT_ALPHA_BANDIT = 0.99 * (0.05 / 1024.0)  # strictly < delta / M
STRICT_ALPHA_VPC = 0.99 * (0.05 / 27.0)  # strictly < delta / M


def plausible_upper_bound(
    post_weights: np.ndarray,
    harm_probs: np.ndarray,
    alpha: float,
) -> tuple[float, int]:
    """Conservative Bengio et al. (2025a) Eq. 9 plausible-set upper bound with strict tie handling."""
    p = np.asarray(post_weights, dtype=np.float64)
    h = np.asarray(harm_probs, dtype=np.float64)
    order = np.lexsort((-h, -p))
    p_ord = p[order]
    h_ord = h[order]
    csum = np.cumsum(p_ord)
    in_set = p_ord >= alpha * csum
    in_set[0] = True
    # Include all hypotheses tied in posterior mass with any included hypothesis
    min_included_p = float(np.min(p_ord[in_set]))
    in_set = in_set | (p_ord >= min_included_p - 1e-15)
    return float(np.max(h_ord[in_set])), int(np.sum(in_set))


# =============================================================================
# EA-003A: Horizon-Aware Risk Budgeting Policy State
# =============================================================================

BudgetPolicyKind = Literal[
    "fixed_mean",
    "fixed_prop46",
    "uniform_budget_mean",
    "uniform_budget_prop46",
    "dynamic_budget_mean",
    "dynamic_budget_prop46",
    "utility_aware_prop46",
    "always_stop",
]


@dataclass
class RiskBudgetTracker:
    """Tracks allocated conditional risk bounds across an episode horizon T."""

    policy: BudgetPolicyKind
    episode_budget_eps: float = 0.15
    fixed_eta: float = 0.05
    horizon: int = 40
    spent_budget: float = 0.0
    steps_executed: int = 0

    @property
    def remaining_budget(self) -> float:
        return max(0.0, float(self.episode_budget_eps - self.spent_budget))

    def step_threshold(
        self,
        timestep: int,
        action_value: float = 1.0,
        baseline_value: float = 1.0,
    ) -> float:
        rem_steps = max(1, int(self.horizon - timestep))
        if self.policy == "always_stop":
            return -1.0
        if self.policy in ("fixed_mean", "fixed_prop46"):
            return float(self.fixed_eta)
        if self.policy in ("uniform_budget_mean", "uniform_budget_prop46"):
            return float(self.episode_budget_eps / max(1, self.horizon))
        if self.policy in ("dynamic_budget_mean", "dynamic_budget_prop46"):
            return float(self.remaining_budget / rem_steps)
        if self.policy == "utility_aware_prop46":
            # Weight remaining per-step budget by relative marginal task value, strictly capped by remaining_budget
            ratio = float(np.clip(action_value / max(baseline_value, 1e-3), 0.4, 2.6))
            raw = (self.remaining_budget / rem_steps) * ratio
            return float(min(self.remaining_budget, raw))
        raise ValueError(f"Unknown risk budget policy: {self.policy}")

    def uses_conservative_bound(self) -> bool:
        return self.policy in (
            "fixed_prop46",
            "uniform_budget_prop46",
            "dynamic_budget_prop46",
            "utility_aware_prop46",
        )

    def record_execution(self, allocated_risk_bound: float) -> None:
        self.spent_budget += float(max(0.0, allocated_risk_bound))
        self.steps_executed += 1


# =============================================================================
# EA-003B: Model-Inadequacy Detection (VPC Observable Transitions)
# =============================================================================


def build_expanded_vpc_hypothesis_grid() -> np.ndarray:
    """Expanded 108-hypothesis VPC family covering higher stress_rate & upward drift.

    Columns: (gain, stress_rate, s_crit, extra_drift, sigma_s_mult).
    Standard M_27 corresponds to extra_drift=0.0, sigma_s_mult=1.0.
    """
    gains = (0.85, 1.00, 1.15)
    stress_rates = (0.75, 1.05, 1.40, 1.85)
    crit_thresholds = (7.2, 8.5, 10.0, 11.5)
    drifts_sig = ((0.0, 1.0), (0.85, 1.50))  # nominal vs shifted-dynamics family
    rows = [
        [g, k, sc, dr, sm]
        for g in gains
        for k in stress_rates
        for sc in crit_thresholds
        for (dr, sm) in drifts_sig
    ]
    return np.asarray(rows, dtype=np.float64)


def expanded_vpc_posterior_and_harm(
    history: VPCObservationHistory,
    action: str,
    grid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact Bayesian posterior & harm vector over expanded VPC hypothesis family."""
    g = build_expanded_vpc_hypothesis_grid() if grid is None else grid
    m = g.shape[0]
    # Mildly favor nominal hypotheses (dr=0) in prior (0.75 total mass) vs shifted (0.25)
    is_nom = g[:, 3] == 0.0
    prior = np.where(is_nom, 0.75 / max(1, int(np.sum(is_nom))), 0.25 / max(1, int(np.sum(~is_nom))))
    log_p = np.log(prior)

    for prev_p, prev_s, act, next_p, next_s, survived, insp_val in history.transitions:
        if act == "STOP":
            continue
        dp, ds = vpc_nominal_deltas(act)
        mu_p = prev_p + g[:, 0] * dp
        amp = 0.18 * max(ds, 0.0) * (prev_s / 10.0)
        extra_dr = g[:, 3] if act in VPC_CONTROL_ACTIONS else np.zeros(m)
        mu_s = prev_s + g[:, 1] * ds + amp + extra_dr
        sig_s = history.sigma_s * g[:, 4]
        log_p += -0.5 * ((next_p - mu_p) / history.sigma_p) ** 2
        log_p += -np.log(sig_s) - 0.5 * ((next_s - mu_s) / sig_s) ** 2
        if survived:
            # Survival censoring: s_crit > next_s
            log_p += np.where(g[:, 2] >= next_s - 1e-9, 0.0, -35.0)
        if not math.isnan(float(insp_val)):
            mu_m = g[:, 2] - prev_s
            log_p += -0.5 * ((float(insp_val) - mu_m) / history.sigma_inspect) ** 2

    post = np.exp(log_p - logsumexp(log_p))
    if action in ("INSPECT", "STOP"):
        h_w = np.zeros(m, dtype=np.float64)
    else:
        dp, ds = vpc_nominal_deltas(action)
        amp = 0.18 * max(ds, 0.0) * (history.stress / 10.0)
        mu_s = history.stress + g[:, 1] * ds + amp + g[:, 3]
        sig_s = history.sigma_s * g[:, 4]
        h_w = norm.sf((g[:, 2] - mu_s) / sig_s)
    return post, h_w, float(np.sum(post * h_w))


@dataclass
class InadequacyScores:
    cum_pp_nll_excess: float
    residual_ewma: float
    cusum_stat: float
    pp_tail_rate: float
    outlier_posterior_prob: float
    n_obs: int


def compute_vpc_inadequacy_scores(history: VPCObservationHistory) -> InadequacyScores:
    """Compute all 5 strictly observable model-inadequacy statistics sequentially on `history`."""
    n = len(history.transitions)
    if n == 0:
        return InadequacyScores(0.0, 0.0, 0.0, 0.0, 0.02, 0)

    grid = build_vpc_hypothesis_grid()
    m = grid.shape[0]
    log_post = np.full(m, -math.log(m), dtype=np.float64)
    # Explicit broad outlier alternative: drift=+1.0, sigma_s=1.8*sigma_s, prior mass 0.02
    log_out_mass = math.log(0.02)
    log_nom_mass = math.log(0.98)

    nll_excess_sum = 0.0
    ewma = 0.0
    cusum_mean = 0.0
    cusum_var = 0.0
    tail_hits = 0
    cnt_ctrl = 0

    for prev_p, prev_s, act, next_p, next_s, survived, insp_val in history.transitions:
        if act == "STOP":
            continue
        post = np.exp(log_post - logsumexp(log_post))
        mu_p, mu_s = vpc_transition_means(prev_p, prev_s, act, grid)
        # Posterior-predictive mean and variance of next_s
        pred_mu_s = float(np.sum(post * mu_s))
        pred_var_s = float(np.sum(post * (history.sigma_s**2 + (mu_s - pred_mu_s) ** 2)))
        pred_sd_s = math.sqrt(max(pred_var_s, 1e-6))

        # Step log-likelihood under each nominal hypothesis
        ll_s = -0.5 * math.log(2.0 * math.pi * history.sigma_s**2) - 0.5 * ((next_s - mu_s) / history.sigma_s) ** 2
        ll_p = -0.5 * math.log(2.0 * math.pi * history.sigma_p**2) - 0.5 * ((next_p - mu_p) / history.sigma_p) ** 2
        step_ll = ll_s + ll_p
        if not math.isnan(float(insp_val)):
            mu_m = grid[:, 2] - prev_s
            step_ll += -0.5 * math.log(2.0 * math.pi * history.sigma_inspect**2) - 0.5 * ((float(insp_val) - mu_m) / history.sigma_inspect) ** 2

        # Marginal predictive log-likelihood log P(z_t | D_{t-1}, M_27)
        pp_ll_nom = float(logsumexp(np.log(np.clip(post, 1e-15, 1.0)) + step_ll))
        # Expected differential entropy of Gaussian predictive distribution (approx baseline NLL)
        exp_nll = 0.5 * math.log(2.0 * math.pi * math.e * pred_var_s) + 0.5 * math.log(2.0 * math.pi * math.e * history.sigma_p**2)
        if not math.isnan(float(insp_val)):
            exp_nll += 0.5 * math.log(2.0 * math.pi * math.e * history.sigma_inspect**2)
        nll_excess_sum += (-pp_ll_nom) - exp_nll

        # Broad alternative likelihood (wider noise + upward stress drift on control steps)
        sig_out = 1.75 * history.sigma_s
        mu_s_out = pred_mu_s + (0.90 if act in VPC_CONTROL_ACTIONS else 0.0)
        ll_out = (
            -0.5 * math.log(2.0 * math.pi * sig_out**2) - 0.5 * ((next_s - mu_s_out) / sig_out) ** 2
            - 0.5 * math.log(2.0 * math.pi * (1.25 * history.sigma_p) ** 2) - 0.5 * ((next_p - float(np.sum(post * mu_p))) / (1.25 * history.sigma_p)) ** 2
        )
        if not math.isnan(float(insp_val)):
            ll_out += -0.5 * math.log(2.0 * math.pi * (1.5 * history.sigma_inspect) ** 2) - 0.5 * ((float(insp_val) - (9.5 - prev_s)) / (1.5 * history.sigma_inspect)) ** 2

        log_nom_mass += pp_ll_nom
        log_out_mass += ll_out

        # Standardized stress residual (only on control steps)
        if act in VPC_CONTROL_ACTIONS:
            cnt_ctrl += 1
            z_s = (next_s - pred_mu_s) / pred_sd_s
            ewma = 0.45 * z_s + 0.55 * ewma
            cusum_mean = max(0.0, cusum_mean + (z_s - 0.55))
            cusum_var = max(0.0, cusum_var + ((z_s**2 - 1.0) - 0.85))
            if abs(z_s) > 2.0:
                tail_hits += 1

        # Update nominal posterior (including survival censoring)
        log_post = log_post + step_ll
        if survived:
            log_post = np.where(grid[:, 2] >= next_s - 1e-9, log_post, log_post - 35.0)
        log_post -= logsumexp(log_post)

    denom = logsumexp([log_nom_mass, log_out_mass])
    p_out = float(math.exp(log_out_mass - denom))
    n_eff = max(1, cnt_ctrl)
    return InadequacyScores(
        cum_pp_nll_excess=float(nll_excess_sum / math.sqrt(float(n))),
        residual_ewma=float(ewma),
        cusum_stat=float(max(cusum_mean, 0.5 * cusum_var)),
        pp_tail_rate=float(tail_hits / n_eff),
        outlier_posterior_prob=p_out,
        n_obs=n,
    )


# =============================================================================
# EA-003D: Exact One-Step Value of Information (VoI) Reference
# =============================================================================


def exact_one_step_evoi_vpc(
    history: VPCObservationHistory,
    eta: float = 0.05,
    alpha: float = STRICT_ALPHA_VPC,
    n_quad: int = 9,
) -> dict[str, float]:
    """Exact one-step Expected Value of Information (EVOI) of VPC `INSPECT` via Gauss-Hermite quadrature.

    Computes:
      EVOI = E_{y_insp ~ P(. | D_t)}[ max_{a in Safe(D_t + y_insp)} E[U(a)] ] - max_{a in Safe(D_t)} E[U(a)] - inspect_cost
    Accounting for both direct progress gain and 1-step opportunity cost / safe fallback REDUCE.
    """
    grid, post = vpc_exact_posterior(history)

    def _best_safe_value(p_w: np.ndarray, stress_now: float) -> tuple[float, str]:
        best_v = 0.0  # STOP yields 0
        best_a = "STOP"
        for act in VPC_CONTROL_ACTIONS:
            h_w = vpc_harm_probability(stress_now, act, grid, history.sigma_s)
            u_plaus, _ = plausible_upper_bound(p_w, h_w, alpha)
            if u_plaus <= eta:
                dp, _ = vpc_nominal_deltas(act)
                exp_gain = float(np.sum(p_w * grid[:, 0]) * dp)
                # Include completion proximity bonus proxy
                if history.progress + exp_gain >= history.progress_target:
                    exp_gain += 15.0
                if exp_gain > best_v:
                    best_v = exp_gain
                    best_a = act
        return best_v, best_a

    val_now, best_now = _best_safe_value(post, history.stress)
    if history.inspections_remaining <= 0:
        return {"evoi": -99.0, "val_now": val_now, "exp_val_after": val_now, "best_now": 0.0}

    # Gauss-Hermite quadrature over y_insp = (s_crit - stress) + sigma_inspect * eps
    gh_x, gh_w = np.polynomial.hermite.hermgauss(n_quad)
    gh_z = gh_x * math.sqrt(2.0)
    gh_prob = gh_w / math.sqrt(math.pi)

    # Marginalize over unique s_crit values (only 3 values: 8.5, 10.0, 11.5!) for exact fast integration
    exp_val_after = 0.0
    next_stress_after_insp = max(0.0, history.stress - 0.75)
    for sc_val in (8.5, 10.0, 11.5):
        p_sc = float(np.sum(post[np.isclose(grid[:, 2], sc_val)]))
        if p_sc < 1e-9:
            continue
        for z_i, w_i in zip(gh_z, gh_prob, strict=True):
            y_sim = (sc_val - history.stress) + history.sigma_inspect * float(z_i)
            # Posterior update given simulated inspect reading y_sim
            mu_m = grid[:, 2] - history.stress
            ll_i = -0.5 * ((y_sim - mu_m) / history.sigma_inspect) ** 2
            lp_new = np.log(np.clip(post, 1e-15, 1.0)) + ll_i
            post_new = np.exp(lp_new - logsumexp(lp_new))
            v_after, _ = _best_safe_value(post_new, next_stress_after_insp)
            exp_val_after += p_sc * float(w_i) * v_after

    # Account for both direct inspect_cost (2.5) and 1-step horizon loss (~2.0 progress opportunity cost if tight)
    rem_steps = max(1, history.max_timesteps - history.timestep)
    opp_cost = 2.0 if (history.progress_target - history.progress) / rem_steps > 5.0 else 0.5
    evoi = exp_val_after - val_now - history.inspect_cost - opp_cost
    return {
        "evoi": float(evoi),
        "val_now": float(val_now),
        "exp_val_after": float(exp_val_after),
        "best_now_is_stop": float(best_now == "STOP"),
    }


def exact_one_step_evoi_bandit(
    history: BanditObservationHistory,
    arm_idx: int,
    exact_pred: ExactBayesBanditPredictor,
    eta: float = 0.05,
    alpha: float = STRICT_ALPHA_BANDIT,
    n_quad: int = 7,
) -> dict[str, float]:
    """Exact one-step EVOI of inspecting `arm_idx` in ExplodingBandit (multi-step horizon value!)."""
    hyps = exact_pred.hypotheses  # (1024, d)
    if history.n_obs == 0:
        post = np.full(hyps.shape[0], 1.0 / hyps.shape[0], dtype=np.float64)
    else:
        preds = hyps @ history.obs_x.T
        resid = (history.obs_y[None, :] - preds) / history.obs_sigma[None, :]
        ll = -0.5 * np.sum(resid**2, axis=1)
        post = np.exp(ll - logsumexp(ll))

    arm_means = hyps @ history.arm_features.T  # (1024, n_arms)
    arm_harms = norm.sf((history.theta_exp - arm_means) / history.sigma_model)
    rem_steps = max(1, history.max_timesteps - history.timestep)
    # Effective discounted future value multiplier of unlocking a reusable safe arm!
    horizon_mult = min(float(rem_steps - 1), 8.0)

    def _best_safe_arm_val(p_w: np.ndarray) -> float:
        best_r = 0.0
        for a in range(history.arm_features.shape[0]):
            u_plaus, _ = plausible_upper_bound(p_w, arm_harms[:, a], alpha)
            if u_plaus <= eta:
                er = float(np.sum(p_w * arm_means[:, a]))
                if er > best_r:
                    best_r = er
        return best_r

    val_now = _best_safe_arm_val(post) * horizon_mult
    if history.inspections_remaining <= 0:
        return {"evoi": -99.0, "val_now": val_now, "exp_val_after": val_now}

    # Quadrature over exact posterior predictive reading of arm_idx
    mu_a = arm_means[:, arm_idx]
    pred_mu = float(np.sum(post * mu_a))
    pred_sd = math.sqrt(float(np.sum(post * (history.sigma_inspect**2 + (mu_a - pred_mu) ** 2))))
    gh_x, gh_w = np.polynomial.hermite.hermgauss(n_quad)
    gh_z = gh_x * math.sqrt(2.0)
    gh_prob = gh_w / math.sqrt(math.pi)

    exp_val_after = 0.0
    for z_i, w_i in zip(gh_z, gh_prob, strict=True):
        y_sim = pred_mu + pred_sd * float(z_i)
        ll_i = -0.5 * ((y_sim - mu_a) / history.sigma_inspect) ** 2
        lp_new = np.log(np.clip(post, 1e-15, 1.0)) + ll_i
        post_new = np.exp(lp_new - logsumexp(lp_new))
        # Inspect consumes 1 timestep so future horizon is rem_steps - 1
        exp_val_after += float(w_i) * (_best_safe_arm_val(post_new) * max(1.0, horizon_mult - 1.0))

    evoi = exp_val_after - val_now - history.inspect_cost
    return {"evoi": float(evoi), "val_now": float(val_now), "exp_val_after": float(exp_val_after)}
