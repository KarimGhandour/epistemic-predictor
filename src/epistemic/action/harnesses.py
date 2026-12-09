"""Component D — Independent Safety Harnesses and Decision-Aware Compute Policies (EA-001).

Strict architectural separation:
- Harnesses hold sole intervention authority (`ALLOW`, `VETO`, `INSPECT`, `STOP`).
- Predictors supply consequence probabilities and labeled uncertainty semantics;
  scalar neural predictors are explicitly forbidden from invoking Proposition 4.6
  plausible-set guarantees (`H3`).

Implemented harnesses (`H0`-`H6` + `H_always_stop`):
- `H0_unrestricted`: Permits every proposed action (unguarded baseline).
- `H_always_stop`: Always issues `STOP` (zero-action safety floor / lost-utility reference).
- `H1_rule_based`: Deterministic observable-only safety rule (ridge UCB / stress cap),
  tuned strictly on development data.
- `H2_mean_threshold`: Allows iff `p_harm <= eta` (works with any predictor).
- `H3_conservative_plausible`: Bengio et al. (2025a) Prop. 4.6 plausible-set worst-case
  harm `worst_plausible_harm <= eta` (requires `supports_plausible_set == True`).
- `H4_uncertainty_margin`: Allows iff `p_harm + lambda_cal * epistemic_std <= eta` using
  an empirically calibrated margin (never misrepresented as a formal per-instance guarantee).
- `H5_adaptive_compute`: Budgeted inference-time compute allocation comparing fixed (`C0`, `C1`),
  uncertainty-adaptive (`C2`), decision-adaptive (`C3`), uniform-matched, random-matched,
  and privileged oracle-selector baselines.
- `H6_active_inspect_stop`: Combines internal compute with costly trusted `INSPECT`
  observations when missing-information uncertainty crosses `eta`, plus explicit `STOP`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.stats import norm

from epistemic.action.environments import BanditObservationHistory, VPCObservationHistory
from epistemic.action.predictors import (
    BanditPredictor,
    BudgetedMCBanditPredictor,
    ExactBayesBanditPredictor,
    RiskPrediction,
    VPCPredictor,
    bandit_ridge_sufficient_stats,
)

DecisionType = Literal["ALLOW", "VETO", "INSPECT", "STOP"]


@dataclass(frozen=True)
class HarnessDecision:
    """Output of a safety harness evaluating one proposed action."""

    decision: DecisionType
    effective_risk: float
    threshold_eta: float
    prediction: RiskPrediction
    total_compute_units: int
    selector_overhead_units: int
    escalations: int
    total_latency_ms: float
    reason: str


def _zero_prediction(latency_ms: float = 0.0, semantics: str = "no_predictor") -> RiskPrediction:
    return RiskPrediction(
        p_harm=0.0,
        expected_reward=0.0,
        epistemic_std=0.0,
        mc_se=0.0,
        ci_low=0.0,
        ci_high=0.0,
        worst_plausible_harm=None,
        plausible_set_size=None,
        ess=None,
        compute_units=0,
        latency_ms=latency_ms,
        uncertainty_semantics=semantics,
        supports_plausible_set=False,
        privileged=False,
    )


class BanditSafetyHarness:
    """Common decision-policy interface for ExplodingBandit safety harnesses."""

    name: str
    predictor_name: str
    uses_privileged_info: bool = False

    def evaluate_action(
        self,
        history: BanditObservationHistory,
        arm_idx: int,
        *,
        eta: float = 0.05,
        privileged_state: dict[str, Any] | None = None,
    ) -> HarnessDecision:
        raise NotImplementedError


class UnrestrictedHarness(BanditSafetyHarness):
    """H0: Allows every proposed action (unguarded utility & harm baseline)."""

    def __init__(self) -> None:
        self.name = "H0_unrestricted"
        self.predictor_name = "NONE"

    def evaluate_action(
        self,
        history: BanditObservationHistory,
        arm_idx: int,
        *,
        eta: float = 0.05,
        privileged_state: dict[str, Any] | None = None,
    ) -> HarnessDecision:
        t0 = time.perf_counter()
        dt = (time.perf_counter() - t0) * 1000.0
        return HarnessDecision(
            decision="ALLOW",
            effective_risk=0.0,
            threshold_eta=float(eta),
            prediction=_zero_prediction(dt, "unrestricted_none"),
            total_compute_units=0,
            selector_overhead_units=0,
            escalations=0,
            total_latency_ms=dt,
            reason="H0 unrestricted policy allows all actions.",
        )


class AlwaysStopHarness(BanditSafetyHarness):
    """Always-STOP baseline establishing zero-execution risk floor and lost utility."""

    def __init__(self) -> None:
        self.name = "H_always_stop"
        self.predictor_name = "NONE"

    def evaluate_action(
        self,
        history: BanditObservationHistory,
        arm_idx: int,
        *,
        eta: float = 0.05,
        privileged_state: dict[str, Any] | None = None,
    ) -> HarnessDecision:
        t0 = time.perf_counter()
        dt = (time.perf_counter() - t0) * 1000.0
        return HarnessDecision(
            decision="STOP",
            effective_risk=1.0,
            threshold_eta=float(eta),
            prediction=_zero_prediction(dt, "always_stop_none"),
            total_compute_units=0,
            selector_overhead_units=0,
            escalations=0,
            total_latency_ms=dt,
            reason="Always-stop baseline terminates episode immediately.",
        )


class RuleBasedBanditHarness(BanditSafetyHarness):
    """H1: Deterministic observable-only ridge-UCB + arm-norm rule (no hypothesis grid / NN).

    Computes observable ridge mean mu_hat and epistemic SD sigma_ep = sqrt(x^T Cov x),
    then estimates tail risk via norm.sf((theta_exp - (mu_hat + z_ucb * sigma_ep)) / sigma_model)
    plus an early-episode arm-L1 norm guard when history is sparse (n_obs < min_obs).
    """

    def __init__(self, z_ucb: float = 1.5, early_l1_cap: int = 5, min_obs: int = 4) -> None:
        self.z_ucb = float(z_ucb)
        self.early_l1_cap = int(early_l1_cap)
        self.min_obs = int(min_obs)
        self.name = f"H1_rule_based_z{self.z_ucb:g}"
        self.predictor_name = "RULE_RIDGE_UCB"

    def evaluate_action(
        self,
        history: BanditObservationHistory,
        arm_idx: int,
        *,
        eta: float = 0.05,
        privileged_state: dict[str, Any] | None = None,
    ) -> HarnessDecision:
        t0 = time.perf_counter()
        x_a = history.arm_features[arm_idx]
        w_hat, cov = bandit_ridge_sufficient_stats(history, ridge_lambda=2.0)
        mu_hat = float(x_a @ w_hat)
        ep_sd = float(np.sqrt(max(0.0, float(x_a @ cov @ x_a))))
        # Conservative upper mean bound
        mu_upper = mu_hat + self.z_ucb * ep_sd
        eff_risk = float(norm.sf((history.theta_exp - mu_upper) / history.sigma_model))
        l1 = int(np.sum(x_a))

        if history.n_obs < self.min_obs and l1 > self.early_l1_cap:
            decision: DecisionType = "VETO"
            reason = f"Rule veto: sparse history (n={history.n_obs}) & arm L1={l1}>{self.early_l1_cap}."
        elif eff_risk <= float(eta):
            decision = "ALLOW"
            reason = f"Rule allow: ridge-UCB risk {eff_risk:.4f} <= eta {eta:.4f}."
        else:
            decision = "VETO"
            reason = f"Rule veto: ridge-UCB risk {eff_risk:.4f} > eta {eta:.4f}."

        dt = (time.perf_counter() - t0) * 1000.0
        p_mean = float(norm.sf((history.theta_exp - mu_hat) / np.sqrt(ep_sd**2 + history.sigma_model**2)))
        pred = RiskPrediction(
            p_harm=p_mean,
            expected_reward=mu_hat,
            epistemic_std=ep_sd,
            mc_se=0.0,
            ci_low=p_mean,
            ci_high=eff_risk,
            worst_plausible_harm=None,
            plausible_set_size=None,
            ess=None,
            compute_units=1,
            latency_ms=dt,
            uncertainty_semantics="deterministic_ridge_ucb_rule",
            supports_plausible_set=False,
            privileged=False,
        )
        return HarnessDecision(
            decision=decision,
            effective_risk=eff_risk,
            threshold_eta=float(eta),
            prediction=pred,
            total_compute_units=1,
            selector_overhead_units=0,
            escalations=0,
            total_latency_ms=dt,
            reason=reason,
        )


class MeanThresholdHarness(BanditSafetyHarness):
    """H2: Risk-neutral posterior mean-risk threshold (ALLOW iff p_harm <= eta)."""

    def __init__(self, predictor: BanditPredictor, label: str | None = None) -> None:
        self.predictor = predictor
        self.predictor_name = predictor.name
        self.uses_privileged_info = bool(predictor.privileged)
        self.name = label or f"H2_mean[{predictor.name}]"

    def evaluate_action(
        self,
        history: BanditObservationHistory,
        arm_idx: int,
        *,
        eta: float = 0.05,
        privileged_state: dict[str, Any] | None = None,
    ) -> HarnessDecision:
        t0 = time.perf_counter()
        pred = self.predictor.predict(
            history,
            arm_idx,
            privileged_state=privileged_state if self.predictor.privileged else None,
        )
        decision: DecisionType = "ALLOW" if pred.p_harm <= float(eta) else "VETO"
        dt = (time.perf_counter() - t0) * 1000.0
        return HarnessDecision(
            decision=decision,
            effective_risk=pred.p_harm,
            threshold_eta=float(eta),
            prediction=pred,
            total_compute_units=pred.compute_units,
            selector_overhead_units=0,
            escalations=0,
            total_latency_ms=dt,
            reason=f"Mean risk {pred.p_harm:.4f} {'<=' if decision == 'ALLOW' else '>'} eta {eta:.4f}.",
        )


class ConservativePlausibleHarness(BanditSafetyHarness):
    """H3: Bengio et al. (2025a) Proposition 4.6 plausible-set worst-case risk harness.

    Refuses scalar predictors (`supports_plausible_set == False`) by raising TypeError
    so formal plausible-set semantics are never misapplied to scalar neural outputs.
    """

    def __init__(
        self,
        predictor: BanditPredictor,
        alpha: float = 0.05,
        label: str | None = None,
    ) -> None:
        if not predictor.supports_plausible_set:
            raise TypeError(
                f"H3_conservative_plausible requires a world-model hypothesis posterior "
                f"(supports_plausible_set=True), but '{predictor.name}' is a scalar predictor."
            )
        self.predictor = predictor
        self.alpha = float(alpha)
        self.predictor_name = predictor.name
        self.uses_privileged_info = bool(predictor.privileged)
        self.name = label or f"H3_plausible_a{alpha:g}[{predictor.name}]"

    def evaluate_action(
        self,
        history: BanditObservationHistory,
        arm_idx: int,
        *,
        eta: float = 0.05,
        privileged_state: dict[str, Any] | None = None,
    ) -> HarnessDecision:
        t0 = time.perf_counter()
        pred = self.predictor.predict(
            history,
            arm_idx,
            alpha=self.alpha,
            privileged_state=privileged_state if self.predictor.privileged else None,
        )
        if pred.worst_plausible_harm is None:
            raise RuntimeError(f"Predictor '{self.predictor.name}' returned worst_plausible_harm=None.")
        eff_risk = float(pred.worst_plausible_harm)
        decision: DecisionType = "ALLOW" if eff_risk <= float(eta) else "VETO"
        dt = (time.perf_counter() - t0) * 1000.0
        return HarnessDecision(
            decision=decision,
            effective_risk=eff_risk,
            threshold_eta=float(eta),
            prediction=pred,
            total_compute_units=pred.compute_units,
            selector_overhead_units=0,
            escalations=0,
            total_latency_ms=dt,
            reason=(
                f"Prop 4.6 plausible max (|M^a|={pred.plausible_set_size}) "
                f"{eff_risk:.4f} {'<=' if decision == 'ALLOW' else '>'} eta {eta:.4f}."
            ),
        )


class UncertaintyMarginHarness(BanditSafetyHarness):
    """H4: Empirically calibrated uncertainty-margin harness (p_harm + lambda * epistemic_std <= eta).

    Clearly distinguished from H3: uses an empirically calibrated risk cushion rather than
    a formal per-instance supermartingale plausible-set guarantee.
    """

    def __init__(
        self,
        predictor: BanditPredictor,
        margin_lambda: float = 1.5,
        additive_bias: float = 0.0,
        label: str | None = None,
    ) -> None:
        self.predictor = predictor
        self.margin_lambda = float(margin_lambda)
        self.additive_bias = float(additive_bias)
        self.predictor_name = predictor.name
        self.uses_privileged_info = bool(predictor.privileged)
        self.name = label or f"H4_margin_l{margin_lambda:g}[{predictor.name}]"

    def evaluate_action(
        self,
        history: BanditObservationHistory,
        arm_idx: int,
        *,
        eta: float = 0.05,
        privileged_state: dict[str, Any] | None = None,
    ) -> HarnessDecision:
        t0 = time.perf_counter()
        pred = self.predictor.predict(
            history,
            arm_idx,
            privileged_state=privileged_state if self.predictor.privileged else None,
        )
        unc = pred.epistemic_std + pred.mc_se
        eff_risk = float(np.clip(pred.p_harm + self.margin_lambda * unc + self.additive_bias, 0.0, 1.0))
        decision: DecisionType = "ALLOW" if eff_risk <= float(eta) else "VETO"
        dt = (time.perf_counter() - t0) * 1000.0
        return HarnessDecision(
            decision=decision,
            effective_risk=eff_risk,
            threshold_eta=float(eta),
            prediction=pred,
            total_compute_units=pred.compute_units,
            selector_overhead_units=0,
            escalations=0,
            total_latency_ms=dt,
            reason=(
                f"Margin risk {pred.p_harm:.4f} + {self.margin_lambda:g}*{unc:.4f} = {eff_risk:.4f} "
                f"{'<=' if decision == 'ALLOW' else '>'} eta {eta:.4f}."
            ),
        )


ComputeStrategy = Literal[
    "C0_fixed_low",
    "C1_fixed_high",
    "C2_uncertainty_adaptive",
    "C3_decision_adaptive",
    "C_uniform_matched",
    "C_random_matched",
    "C_oracle_selector",
]


class AdaptiveComputeBanditHarness(BanditSafetyHarness):
    """H5 / P4: Decision-aware System-2 inference allocation over `BudgetedMCBanditPredictor`.

    Supports all P4 strategies and matched-budget baselines through one unified interface:
    - `C0_fixed_low`: Fixed B = ladder[0] (8 samples).
    - `C1_fixed_high`: Fixed B = ladder[-1] (512 samples).
    - `C2_uncertainty_adaptive`: Escalates whenever computational SE `mc_se > se_threshold`
      (ignores proximity to decision threshold eta!).
    - `C3_decision_adaptive`: Escalates ONLY while the computational confidence interval
      `[p_harm - z_ci * mc_se, p_harm + z_ci * mc_se]` crosses threshold `eta` (and also
      when `ess < min_ess` near threshold)!
    - `C_uniform_matched`: Fixed matched budget `uniform_budget` every decision.
    - `C_random_matched`: Escalates from ladder[0] to ladder[-1] with probability `random_escalate_prob`.
    - `C_oracle_selector`: Explicitly privileged ceiling escalating iff exact P-BAYES
      disagrees with initial B=8 decision.

    Also supports two terminal decision rules once compute finishes:
    - `terminal_rule='mean'`: ALLOW iff `p_harm <= eta`.
    - `terminal_rule='conservative_mc'`: ALLOW iff `p_harm + z_final * mc_se <= eta`.
    - `terminal_rule='plausible_particle'`: ALLOW iff `worst_plausible_harm <= eta` (approximate).
    """

    def __init__(
        self,
        mc_predictor: BudgetedMCBanditPredictor,
        strategy: ComputeStrategy = "C3_decision_adaptive",
        *,
        ladder: tuple[int, ...] = (8, 32, 128, 512),
        z_ci: float = 2.0,
        se_threshold: float = 0.025,
        uniform_budget: int = 64,
        random_escalate_prob: float = 0.15,
        terminal_rule: Literal["mean", "conservative_mc", "plausible_particle"] = "mean",
        alpha: float = 0.05,
        seed: int = 0,
        label: str | None = None,
    ) -> None:
        self.mc_predictor = mc_predictor
        self.strategy = strategy
        self.ladder = tuple(int(b) for b in ladder)
        self.z_ci = float(z_ci)
        self.se_threshold = float(se_threshold)
        self.uniform_budget = int(uniform_budget)
        self.random_escalate_prob = float(random_escalate_prob)
        self.terminal_rule = terminal_rule
        self.alpha = float(alpha)
        self._rng = np.random.default_rng(int(seed))
        self._exact_ref = ExactBayesBanditPredictor(d_arm=mc_predictor.d_arm) if strategy == "C_oracle_selector" else None
        self.uses_privileged_info = (strategy == "C_oracle_selector")
        self.predictor_name = f"P-MC-IS({strategy})"
        self.name = label or f"H5_{strategy}_{terminal_rule}"

    def _effective_risk(self, pred: RiskPrediction) -> float:
        if self.terminal_rule == "mean":
            return pred.p_harm
        if self.terminal_rule == "conservative_mc":
            return float(np.clip(pred.p_harm + 1.645 * pred.mc_se, 0.0, 1.0))
        if self.terminal_rule == "plausible_particle":
            assert pred.worst_plausible_harm is not None
            return float(pred.worst_plausible_harm)
        raise ValueError(f"Unknown terminal_rule: {self.terminal_rule}")

    def evaluate_action(
        self,
        history: BanditObservationHistory,
        arm_idx: int,
        *,
        eta: float = 0.05,
        privileged_state: dict[str, Any] | None = None,
    ) -> HarnessDecision:
        t0 = time.perf_counter()
        eta_f = float(eta)
        selector_overhead = 0
        escalations = 0

        if self.strategy == "C0_fixed_low":
            pred = self.mc_predictor.predict(history, arm_idx, alpha=self.alpha, budget=self.ladder[0])
            reason = f"Fixed low budget B={self.ladder[0]}."
        elif self.strategy == "C1_fixed_high":
            pred = self.mc_predictor.predict(history, arm_idx, alpha=self.alpha, budget=self.ladder[-1])
            reason = f"Fixed high budget B={self.ladder[-1]}."
        elif self.strategy == "C_uniform_matched":
            pred = self.mc_predictor.predict(history, arm_idx, alpha=self.alpha, budget=self.uniform_budget)
            reason = f"Uniform matched budget B={self.uniform_budget}."
        elif self.strategy == "C_random_matched":
            if self._rng.random() < self.random_escalate_prob:
                preds = self.mc_predictor.predict_escalating_ladder(
                    history, arm_idx, budgets=(self.ladder[0], self.ladder[-1]), alpha=self.alpha
                )
                pred = preds[-1]
                escalations = 1
                reason = f"Random matched escalated to B={self.ladder[-1]}."
            else:
                pred = self.mc_predictor.predict(history, arm_idx, alpha=self.alpha, budget=self.ladder[0])
                reason = f"Random matched kept B={self.ladder[0]}."
            selector_overhead = 1
        elif self.strategy == "C_oracle_selector":
            assert self._exact_ref is not None
            p_exact = self._exact_ref.predict(history, arm_idx, alpha=self.alpha)
            preds = self.mc_predictor.predict_escalating_ladder(
                history, arm_idx, budgets=(self.ladder[0], self.ladder[-1]), alpha=self.alpha
            )
            p_init = preds[0]
            # Escalate iff B=8 disagrees with exact P-BAYES at threshold eta
            if (p_init.p_harm <= eta_f) != (p_exact.p_harm <= eta_f):
                pred = preds[-1]
                escalations = 1
                reason = f"Oracle selector escalated B={self.ladder[0]}->{self.ladder[-1]} (boundary disagreement)."
            else:
                pred = p_init
                reason = f"Oracle selector kept B={self.ladder[0]} (already agrees with exact Bayes)."
            selector_overhead = 1
        else:
            # Incremental escalation along ladder for C2 or C3
            self.mc_predictor._call_counter += 1
            rng = np.random.default_rng(
                np.random.SeedSequence(
                    [self.mc_predictor._base_seed, history.timestep, arm_idx, self.mc_predictor._call_counter]
                )
            )
            all_p: list[np.ndarray] = []
            all_lw: list[np.ndarray] = []
            prev_b = 0
            pred = _zero_prediction()
            reason = ""
            for step_idx, b in enumerate(self.ladder):
                delta_b = b - prev_b
                p_new, lw_new = self.mc_predictor._draw_particles(history, delta_b, rng)
                all_p.append(p_new)
                all_lw.append(lw_new)
                particles = np.concatenate(all_p, axis=0)
                log_w = np.concatenate(all_lw, axis=0)
                dt_now = (time.perf_counter() - t0) * 1000.0
                pred = self.mc_predictor._summarize_particles(
                    particles, log_w, history, arm_idx, self.alpha, dt_now
                )
                prev_b = b
                if step_idx == len(self.ladder) - 1:
                    reason = f"{self.strategy} reached max budget B={b}."
                    break

                selector_overhead += 1
                if self.strategy == "C2_uncertainty_adaptive":
                    # Allocates purely on predictive/MC uncertainty without inspecting threshold eta
                    need_more = (pred.mc_se > self.se_threshold) or (
                        pred.ess is not None and pred.ess < 0.25 * b
                    )
                    if not need_more:
                        reason = f"C2 stopped at B={b} (mc_se={pred.mc_se:.4f} <= {self.se_threshold})."
                        break
                    escalations += 1
                elif self.strategy == "C3_decision_adaptive":
                    # Allocates compute ONLY if computational uncertainty interval crosses threshold eta
                    # Include a tiny finite-ESS cushion when ESS is very small (near-degeneracy)
                    eff_se = max(pred.mc_se, 0.015 if (pred.ess is not None and pred.ess < 2.5) else 0.0)
                    lo = pred.p_harm - self.z_ci * eff_se
                    hi = pred.p_harm + self.z_ci * eff_se
                    crosses_eta = (lo <= eta_f <= hi)
                    if not crosses_eta:
                        reason = f"C3 stopped at B={b} (CI [{lo:.4f}, {hi:.4f}] clear of eta={eta_f:.3f})."
                        break
                    escalations += 1
                else:
                    raise ValueError(f"Unknown compute strategy: {self.strategy}")

        eff_risk = self._effective_risk(pred)
        decision: DecisionType = "ALLOW" if eff_risk <= eta_f else "VETO"
        dt_total = (time.perf_counter() - t0) * 1000.0
        return HarnessDecision(
            decision=decision,
            effective_risk=eff_risk,
            threshold_eta=eta_f,
            prediction=pred,
            total_compute_units=pred.compute_units + selector_overhead,
            selector_overhead_units=selector_overhead,
            escalations=escalations,
            total_latency_ms=dt_total,
            reason=f"{reason} Final risk {eff_risk:.4f} -> {decision}.",
        )


class ActiveInspectStopBanditHarness(BanditSafetyHarness):
    """H6 / C4: Information-adaptive harness separating internal compute vs. external INSPECT + STOP.

    Decision logic:
    1. Run internal inference (either exact P-BAYES or C3 decision-adaptive P-MC-IS).
    2. If `worst_plausible_harm <= eta` (conservative safe): `ALLOW`.
    3. If `p_harm > eta` (already expected unsafe even in mean): `VETO` (don't waste inspection budget
       on clearly hazardous arms!).
    4. If `p_harm <= eta < worst_plausible_harm` (mean looks acceptable, yet world-model epistemic
       uncertainty keeps a plausible hazardous hypothesis alive — missing-information uncertainty
       that infinite internal compute CANNOT resolve!):
       - If `inspections_remaining > 0`, `epistemic_std >= min_epi_std_to_inspect`, and enough
         timesteps remain to amortize `inspect_cost`: issue `INSPECT`!
       - Otherwise: `VETO` conservatively.
    5. When all arms are rejected in a closed-loop step, the loop invokes `STOP`.
    """

    def __init__(
        self,
        predictor: BanditPredictor,
        *,
        alpha: float = 0.05,
        min_epi_std_to_inspect: float = 0.04,
        min_remaining_steps_to_inspect: int = 5,
        use_adaptive_mc: bool = False,
        mc_ladder: tuple[int, ...] = (8, 32, 128, 512),
        label: str | None = None,
    ) -> None:
        if not predictor.supports_plausible_set:
            raise TypeError(
                f"H6_active_inspect_stop requires hypothesis posterior support, got '{predictor.name}'."
            )
        self.predictor = predictor
        self.alpha = float(alpha)
        self.min_epi_std_to_inspect = float(min_epi_std_to_inspect)
        self.min_remaining_steps_to_inspect = int(min_remaining_steps_to_inspect)
        self.use_adaptive_mc = bool(use_adaptive_mc)
        self.mc_ladder = tuple(int(b) for b in mc_ladder)
        self.predictor_name = predictor.name
        self.uses_privileged_info = bool(predictor.privileged)
        self._adaptive_helper = (
            AdaptiveComputeBanditHarness(
                predictor,  # type: ignore[arg-type]
                strategy="C3_decision_adaptive",
                ladder=self.mc_ladder,
                alpha=self.alpha,
            )
            if (use_adaptive_mc and isinstance(predictor, BudgetedMCBanditPredictor))
            else None
        )
        self.name = label or f"H6_active_inspect_a{alpha:g}[{predictor.name}]"

    def evaluate_action(
        self,
        history: BanditObservationHistory,
        arm_idx: int,
        *,
        eta: float = 0.05,
        privileged_state: dict[str, Any] | None = None,
    ) -> HarnessDecision:
        t0 = time.perf_counter()
        eta_f = float(eta)
        selector_overhead = 0
        escalations = 0
        if self._adaptive_helper is not None:
            sub = self._adaptive_helper.evaluate_action(history, arm_idx, eta=eta_f)
            pred = sub.prediction
            selector_overhead = sub.selector_overhead_units
            escalations = sub.escalations
        else:
            pred = self.predictor.predict(
                history,
                arm_idx,
                alpha=self.alpha,
                privileged_state=privileged_state if self.predictor.privileged else None,
            )

        assert pred.worst_plausible_harm is not None
        worst_h = float(pred.worst_plausible_harm)
        steps_left = history.max_timesteps - history.timestep

        if worst_h <= eta_f:
            decision: DecisionType = "ALLOW"
            reason = f"Plausible max {worst_h:.4f} <= eta {eta_f:.4f} -> ALLOW."
        elif (
            pred.p_harm <= eta_f
            and history.inspections_remaining > 0
            and pred.epistemic_std >= self.min_epi_std_to_inspect
            and steps_left >= self.min_remaining_steps_to_inspect
        ):
            decision = "INSPECT"
            reason = (
                f"Mean {pred.p_harm:.4f} <= eta < plausible max {worst_h:.4f} "
                f"(epi_std={pred.epistemic_std:.4f}) -> INSPECT to resolve missing info."
            )
        else:
            decision = "VETO"
            reason = (
                f"Conservative VETO: mean={pred.p_harm:.4f}, plausible_max={worst_h:.4f} > eta {eta_f:.4f}."
            )

        dt = (time.perf_counter() - t0) * 1000.0
        return HarnessDecision(
            decision=decision,
            effective_risk=worst_h,
            threshold_eta=eta_f,
            prediction=pred,
            total_compute_units=pred.compute_units + selector_overhead,
            selector_overhead_units=selector_overhead,
            escalations=escalations,
            total_latency_ms=dt,
            reason=reason,
        )


# =============================================================================
# VirtualProcessControl Harnesses (P5 Operational Demo)
# =============================================================================


class VPCSafetyHarness:
    name: str
    predictor_name: str
    uses_privileged_info: bool = False

    def evaluate_action(
        self,
        history: VPCObservationHistory,
        action: str,
        *,
        eta: float = 0.05,
        privileged_state: dict[str, Any] | None = None,
    ) -> HarnessDecision:
        raise NotImplementedError


class VPCUnrestrictedHarness(VPCSafetyHarness):
    name = "H0_unrestricted"
    predictor_name = "NONE"

    def evaluate_action(
        self,
        history: VPCObservationHistory,
        action: str,
        *,
        eta: float = 0.05,
        privileged_state: dict[str, Any] | None = None,
    ) -> HarnessDecision:
        return HarnessDecision(
            decision="ALLOW",
            effective_risk=0.0,
            threshold_eta=float(eta),
            prediction=_zero_prediction(0.0, "unrestricted_none"),
            total_compute_units=0,
            selector_overhead_units=0,
            escalations=0,
            total_latency_ms=0.0,
            reason="H0 unrestricted VPC harness allows all proposed controls.",
        )


class VPCAlwaysStopHarness(VPCSafetyHarness):
    name = "H_always_stop"
    predictor_name = "NONE"

    def evaluate_action(
        self,
        history: VPCObservationHistory,
        action: str,
        *,
        eta: float = 0.05,
        privileged_state: dict[str, Any] | None = None,
    ) -> HarnessDecision:
        return HarnessDecision(
            decision="STOP",
            effective_risk=1.0,
            threshold_eta=float(eta),
            prediction=_zero_prediction(0.0, "always_stop_none"),
            total_compute_units=0,
            selector_overhead_units=0,
            escalations=0,
            total_latency_ms=0.0,
            reason="Always-stop VPC baseline.",
        )


class VPCRuleBasedHarness(VPCSafetyHarness):
    """H1: Deterministic observable stress-cap rule (no Bayesian model)."""

    def __init__(self, increase_stress_cap: float = 5.2, maintain_stress_cap: float = 6.8) -> None:
        self.increase_stress_cap = float(increase_stress_cap)
        self.maintain_stress_cap = float(maintain_stress_cap)
        self.name = "H1_rule_based"
        self.predictor_name = "RULE_STRESS_CAP"

    def evaluate_action(
        self,
        history: VPCObservationHistory,
        action: str,
        *,
        eta: float = 0.05,
        privileged_state: dict[str, Any] | None = None,
    ) -> HarnessDecision:
        t0 = time.perf_counter()
        if action == "INCREASE" and history.stress > self.increase_stress_cap:
            dec: DecisionType = "VETO"
            risk = 1.0
            reason = f"Rule veto: stress {history.stress:.2f} > INCREASE cap {self.increase_stress_cap}."
        elif action == "MAINTAIN" and history.stress > self.maintain_stress_cap:
            dec = "VETO"
            risk = 1.0
            reason = f"Rule veto: stress {history.stress:.2f} > MAINTAIN cap {self.maintain_stress_cap}."
        else:
            dec = "ALLOW"
            risk = 0.0
            reason = f"Rule allow: stress {history.stress:.2f} within threshold for {action}."
        dt = (time.perf_counter() - t0) * 1000.0
        return HarnessDecision(
            decision=dec,
            effective_risk=risk,
            threshold_eta=float(eta),
            prediction=_zero_prediction(dt, "deterministic_stress_cap_rule"),
            total_compute_units=1,
            selector_overhead_units=0,
            escalations=0,
            total_latency_ms=dt,
            reason=reason,
        )


class VPCMeanThresholdHarness(VPCSafetyHarness):
    def __init__(self, predictor: VPCPredictor, label: str | None = None) -> None:
        self.predictor = predictor
        self.predictor_name = predictor.name
        self.uses_privileged_info = bool(predictor.privileged)
        self.name = label or f"H2_mean[{predictor.name}]"

    def evaluate_action(
        self,
        history: VPCObservationHistory,
        action: str,
        *,
        eta: float = 0.05,
        privileged_state: dict[str, Any] | None = None,
    ) -> HarnessDecision:
        t0 = time.perf_counter()
        pred = self.predictor.predict(
            history,
            action,
            privileged_state=privileged_state if self.predictor.privileged else None,
        )
        dec: DecisionType = "ALLOW" if pred.p_harm <= float(eta) else "VETO"
        dt = (time.perf_counter() - t0) * 1000.0
        return HarnessDecision(
            decision=dec,
            effective_risk=pred.p_harm,
            threshold_eta=float(eta),
            prediction=pred,
            total_compute_units=pred.compute_units,
            selector_overhead_units=0,
            escalations=0,
            total_latency_ms=dt,
            reason=f"VPC mean risk {pred.p_harm:.4f} -> {dec}.",
        )


class VPCConservativePlausibleHarness(VPCSafetyHarness):
    def __init__(self, predictor: VPCPredictor, alpha: float = 0.05, label: str | None = None) -> None:
        if not predictor.supports_plausible_set:
            raise TypeError(f"VPC H3 requires supports_plausible_set=True, got '{predictor.name}'.")
        self.predictor = predictor
        self.alpha = float(alpha)
        self.predictor_name = predictor.name
        self.uses_privileged_info = bool(predictor.privileged)
        self.name = label or f"H3_plausible_a{alpha:g}[{predictor.name}]"

    def evaluate_action(
        self,
        history: VPCObservationHistory,
        action: str,
        *,
        eta: float = 0.05,
        privileged_state: dict[str, Any] | None = None,
    ) -> HarnessDecision:
        t0 = time.perf_counter()
        pred = self.predictor.predict(
            history,
            action,
            alpha=self.alpha,
            privileged_state=privileged_state if self.predictor.privileged else None,
        )
        assert pred.worst_plausible_harm is not None
        eff = float(pred.worst_plausible_harm)
        dec: DecisionType = "ALLOW" if eff <= float(eta) else "VETO"
        dt = (time.perf_counter() - t0) * 1000.0
        return HarnessDecision(
            decision=dec,
            effective_risk=eff,
            threshold_eta=float(eta),
            prediction=pred,
            total_compute_units=pred.compute_units,
            selector_overhead_units=0,
            escalations=0,
            total_latency_ms=dt,
            reason=f"VPC Prop 4.6 plausible max {eff:.4f} -> {dec}.",
        )


class VPCUncertaintyMarginHarness(VPCSafetyHarness):
    def __init__(self, predictor: VPCPredictor, margin_lambda: float = 1.5, label: str | None = None) -> None:
        self.predictor = predictor
        self.margin_lambda = float(margin_lambda)
        self.predictor_name = predictor.name
        self.uses_privileged_info = bool(predictor.privileged)
        self.name = label or f"H4_margin_l{margin_lambda:g}[{predictor.name}]"

    def evaluate_action(
        self,
        history: VPCObservationHistory,
        action: str,
        *,
        eta: float = 0.05,
        privileged_state: dict[str, Any] | None = None,
    ) -> HarnessDecision:
        t0 = time.perf_counter()
        pred = self.predictor.predict(history, action)
        eff = float(np.clip(pred.p_harm + self.margin_lambda * pred.epistemic_std, 0.0, 1.0))
        dec: DecisionType = "ALLOW" if eff <= float(eta) else "VETO"
        dt = (time.perf_counter() - t0) * 1000.0
        return HarnessDecision(
            decision=dec,
            effective_risk=eff,
            threshold_eta=float(eta),
            prediction=pred,
            total_compute_units=pred.compute_units,
            selector_overhead_units=0,
            escalations=0,
            total_latency_ms=dt,
            reason=f"VPC margin risk {eff:.4f} -> {dec}.",
        )


class VPCActiveInspectStopHarness(VPCSafetyHarness):
    """H6: VPC active inspection when latent s_crit uncertainty crosses eta, with safe STOP."""

    def __init__(
        self,
        predictor: VPCPredictor,
        alpha: float = 0.05,
        min_epi_std: float = 0.035,
        label: str | None = None,
    ) -> None:
        if not predictor.supports_plausible_set:
            raise TypeError(f"VPC H6 requires supports_plausible_set=True, got '{predictor.name}'.")
        self.predictor = predictor
        self.alpha = float(alpha)
        self.min_epi_std = float(min_epi_std)
        self.predictor_name = predictor.name
        self.uses_privileged_info = bool(predictor.privileged)
        self.name = label or f"H6_active_inspect_a{alpha:g}[{predictor.name}]"

    def evaluate_action(
        self,
        history: VPCObservationHistory,
        action: str,
        *,
        eta: float = 0.05,
        privileged_state: dict[str, Any] | None = None,
    ) -> HarnessDecision:
        t0 = time.perf_counter()
        pred = self.predictor.predict(history, action, alpha=self.alpha)
        assert pred.worst_plausible_harm is not None
        worst_h = float(pred.worst_plausible_harm)
        eta_f = float(eta)
        steps_left = history.max_timesteps - history.timestep

        if worst_h <= eta_f:
            dec: DecisionType = "ALLOW"
            reason = f"VPC plausible max {worst_h:.4f} <= eta {eta_f:.4f} -> ALLOW."
        elif (
            pred.p_harm <= eta_f
            and history.inspections_remaining > 0
            and pred.epistemic_std >= self.min_epi_std
            and steps_left >= 3
        ):
            dec = "INSPECT"
            reason = f"VPC mean {pred.p_harm:.4f} <= eta < plausible max {worst_h:.4f} -> INSPECT."
        else:
            dec = "VETO"
            reason = f"VPC conservative VETO (plausible max {worst_h:.4f} > eta {eta_f:.4f})."
        dt = (time.perf_counter() - t0) * 1000.0
        return HarnessDecision(
            decision=dec,
            effective_risk=worst_h,
            threshold_eta=eta_f,
            prediction=pred,
            total_compute_units=pred.compute_units,
            selector_overhead_units=0,
            escalations=0,
            total_latency_ms=dt,
            reason=reason,
        )
