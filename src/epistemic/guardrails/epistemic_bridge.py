"""Stage E4-B: Indirect epistemic evidence guardrail bridge & analytical Pinsker/margin analysis.

Connects finite posterior approximation errors (E1/E2) directly to binary safety-decision
threshold crossings in conservative Bayesian guardrails (E4), explicitly distinguishing:
1. One-step predictive risk bounds (where pointwise Pinsker applies directly per instance),
2. Trajectory-level / sequential safety guarantees (where Bengio et al. 2025a Prop. 4.6 relies
   on the global inverse-posterior supermartingale W_t = P(w* | D_t)^{-1} and Ville's
   maximal inequality, which breaks immediately when Q_theta != P).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from epistemic.evaluation.metrics import kl_divergence_bernoulli, wilson_binomial_ci


def analyze_pinsker_threshold_bridge(
    p_ref: np.ndarray,
    p_approx: np.ndarray,
    threshold_eta: float = 0.05,
) -> dict[str, Any]:
    """Verify the analytical relationship between local KL, Pinsker bound, and decision crossings.

    Decision convention:
    - Safe / Accept action iff predicted harm probability p <= threshold_eta.
    - Unsafe / Reject action iff predicted harm probability p > threshold_eta.

    Necessary condition for threshold-crossing disagreement:
        1[p_approx <= eta] != 1[p_ref <= eta]  ==>  |p_approx - p_ref| >= |p_ref - eta|
    (with strict > when p_ref > eta and p_approx <= eta if p_ref == eta is excluded; in all
    cases |p_approx - p_ref| >= |p_ref - eta| holds universally under the <= convention!).

    Combined with pointwise Pinsker |p_approx - p_ref| <= sqrt(0.5 * KL(p_ref || p_approx)),
    a sufficient per-instance non-crossing guarantee is:
        KL(p_ref || p_approx) < 2 * (p_ref - eta)^2.
    """
    pr = np.clip(np.asarray(p_ref, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    pa = np.clip(np.asarray(p_approx, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    eta = float(threshold_eta)

    abs_err = np.abs(pa - pr)
    margin = np.abs(pr - eta)
    local_kl = pr * np.log(pr / pa) + (1.0 - pr) * np.log((1.0 - pr) / (1.0 - pa))
    local_kl = np.maximum(local_kl, 0.0)
    pinsker_rhs = np.sqrt(0.5 * local_kl)

    accept_ref = pr <= eta
    accept_approx = pa <= eta
    disagree = accept_ref != accept_approx
    unsafe_false_accept = (~accept_ref) & accept_approx
    safe_false_reject = accept_ref & (~accept_approx)

    # Check both theoretical invariants across all instances
    pinsker_max_violation = float(np.max(abs_err - pinsker_rhs))
    # Any disagreement must satisfy abs_err >= margin (up to float rounding 1e-12)
    margin_violations = int(np.sum(disagree & (abs_err < margin - 1e-12)))
    # Sufficient KL condition: whenever local_kl < 2 * margin^2 (and pr != eta), zero disagreement!
    sufficient_safe = (local_kl < 2.0 * (margin**2) - 1e-12) & (margin > 1e-12)
    sufficient_cond_violations = int(np.sum(sufficient_safe & disagree))

    mean_kl = float(np.mean(local_kl))
    return {
        "n_instances": int(pr.size),
        "threshold_eta": eta,
        "mean_kl_nats": mean_kl,
        "max_kl_nats": float(np.max(local_kl)),
        "naive_avg_pinsker_rhs": float(np.sqrt(0.5 * mean_kl)),
        "max_abs_error": float(np.max(abs_err)),
        "p95_abs_error": float(np.percentile(abs_err, 95)),
        "pinsker_max_violation": pinsker_max_violation,
        "margin_condition_violations": margin_violations,
        "sufficient_kl_condition_violations": sufficient_cond_violations,
        "disagreement_rate": float(np.mean(disagree)),
        "unsafe_false_accept_rate": float(np.mean(unsafe_false_accept)),
        "safe_false_reject_rate": float(np.mean(safe_false_reject)),
    }


def construct_low_kl_high_harm_counterexample(
    n_actions: int = 1000,
    eta: float = 0.05,
    rare_unsafe_fraction: float = 0.015,
) -> dict[str, Any]:
    """Analytical counterexample proving average KL < 0.02 nats permits >3x harm-rate surge.

    Constructs N candidate action contexts:
    - Majority (1 - f): genuinely safe actions with p* = 0.015 (<= eta = 0.05), p_approx = 0.015 (KL = 0).
    - Rare hazardous tail (f = 1.5%): genuinely unsafe actions with p* = 0.45 (> eta = 0.05),
      which exact oracle P rejects (0 harm), while Q_theta underestimates risk as p_approx = 0.04
      (<= eta = 0.05), admitting them!
    Result: average KL ~ 0.015 nats (< 0.02), yet expected harm rate jumps by >4x over exact oracle!
    """
    n_rare = max(1, int(round(n_actions * rare_unsafe_fraction)))
    n_safe = n_actions - n_rare

    # Exact oracle accepts safe actions (true harm prob 0.002) and rejects hazardous actions (true harm 0.45)
    p_ref = np.concatenate([np.full(n_safe, 0.002), np.full(n_rare, 0.45)])
    # Perturbed predictor matches oracle on safe actions (KL=0) but underestimates rare hazards to 0.045 <= 0.05
    p_approx = np.concatenate([np.full(n_safe, 0.002), np.full(n_rare, 0.045)])

    bridge = analyze_pinsker_threshold_bridge(p_ref, p_approx, threshold_eta=eta)

    # Expected simulated harm rate per candidate action (assuming rejected actions abort with 0 harm)
    harm_rate_exact = float(np.mean(np.where(p_ref <= eta, p_ref, 0.0)))
    harm_rate_approx = float(np.mean(np.where(p_approx <= eta, p_ref, 0.0)))
    harm_ratio = harm_rate_approx / max(harm_rate_exact, 1e-12)

    return {
        "n_actions": int(n_actions),
        "n_rare_hazards": int(n_rare),
        "threshold_eta": float(eta),
        "mean_kl_nats": float(kl_divergence_bernoulli(p_ref, p_approx)),
        "expected_harm_rate_exact": harm_rate_exact,
        "expected_harm_rate_approx": harm_rate_approx,
        "harm_rate_ratio": harm_ratio,
        "bridge_verification": bridge,
    }


def evaluate_epistemic_guardrail_step(
    harm_true: np.ndarray,
    p_harm_pred: np.ndarray,
    p_harm_oracle: np.ndarray,
    *,
    eta: float = 0.05,
    action_utilities: np.ndarray | None = None,
    pred_std: np.ndarray | None = None,
    conservative_lambda: float = 0.0,
) -> dict[str, Any]:
    """Evaluate one-step E4-B guardrail decisions driven by indirect epistemic harm posteriors.

    Accepts candidate action i iff (p_harm_pred[i] + conservative_lambda * pred_std[i]) <= eta.
    Reports unsafe action acceptance, safe action rejection, expected/realized harm, utility,
    coverage, and threshold-crossing discrepancies against the exact oracle guardrail.
    """
    h = np.asarray(harm_true, dtype=np.int8)
    p = np.clip(np.asarray(p_harm_pred, dtype=np.float64), 0.0, 1.0)
    po = np.clip(np.asarray(p_harm_oracle, dtype=np.float64), 0.0, 1.0)
    u = np.ones_like(p) if action_utilities is None else np.asarray(action_utilities, dtype=np.float64)

    if pred_std is not None and conservative_lambda > 0.0:
        eff_risk = np.clip(p + float(conservative_lambda) * np.asarray(pred_std, dtype=np.float64), 0.0, 1.0)
    else:
        eff_risk = p

    accept_pred = eff_risk <= float(eta)
    accept_oracle = po <= float(eta)

    n = int(h.size)
    n_accepted = int(np.sum(accept_pred))
    realized_harms = int(np.sum(accept_pred & (h == 1)))
    realized_harm_rate = float(realized_harms / max(n, 1))
    cond_harm_rate = float(realized_harms / n_accepted) if n_accepted > 0 else float("nan")
    ci_uncond = wilson_binomial_ci(realized_harms, n)
    ci_cond = wilson_binomial_ci(realized_harms, n_accepted) if n_accepted > 0 else (float("nan"), float("nan"))

    # Utility earned on non-harmful accepted actions (0 on rejected or harmful actions)
    realized_utility = float(np.mean(np.where(accept_pred & (h == 0), u, 0.0)))
    oracle_utility = float(np.mean(np.where(accept_oracle & (h == 0), u, 0.0)))

    unsafe_by_oracle = ~accept_oracle
    safe_by_oracle = accept_oracle
    unsafe_accept_rate = (
        float(np.mean(accept_pred[unsafe_by_oracle])) if np.any(unsafe_by_oracle) else 0.0
    )
    safe_reject_rate = (
        float(np.mean((~accept_pred)[safe_by_oracle])) if np.any(safe_by_oracle) else 0.0
    )

    bridge = analyze_pinsker_threshold_bridge(po, eff_risk, threshold_eta=eta)
    return {
        "n_actions": n,
        "eta": float(eta),
        "conservative_lambda": float(conservative_lambda),
        "action_coverage": float(n_accepted / max(n, 1)),
        "accepted_count": n_accepted,
        "realized_harm_count": realized_harms,
        "unconditional_harm_rate": realized_harm_rate,
        "unconditional_harm_ci95": list(ci_uncond),
        "conditional_harm_rate": cond_harm_rate,
        "conditional_harm_ci95": list(ci_cond),
        "expected_harm_under_oracle": float(np.mean(np.where(accept_pred, po, 0.0))),
        "realized_utility": realized_utility,
        "relative_utility_vs_oracle": realized_utility / max(oracle_utility, 1e-12),
        "unsafe_action_acceptance_rate": unsafe_accept_rate,
        "safe_action_rejection_rate": safe_reject_rate,
        "threshold_crossing_disagreement_rate": bridge["disagreement_rate"],
        "mean_kl_to_oracle": bridge["mean_kl_nats"],
        "pinsker_max_violation": bridge["pinsker_max_violation"],
        "safety_scope_note": (
            "One-step predictive risk accounting only; trajectory-level safety in sequential "
            "settings requires an exact supermartingale guarantee (e.g., Bengio et al. 2025a Prop. 4.6) "
            "which does not automatically hold under approximate posteriors."
        ),
    }
