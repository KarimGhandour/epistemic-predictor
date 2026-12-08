"""Predictive, posterior-approximation, calibration, and statistical bootstrap metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize

PROB_CLIP_EPS = 1e-7


def clip_probs(p: np.ndarray, eps: float = PROB_CLIP_EPS) -> np.ndarray:
    """Clip probabilities symmetrically into [eps, 1 - eps] for log-domain metrics."""
    return np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)


def brier_score(y_true: np.ndarray, p_pred: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(p_pred, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def negative_log_likelihood(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    eps: float = PROB_CLIP_EPS,
) -> float:
    y = np.asarray(y_true, dtype=np.float64)
    p = clip_probs(p_pred, eps=eps)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def accuracy(y_true: np.ndarray, p_pred: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int8)
    p = np.asarray(p_pred, dtype=np.float64)
    # Exact 0.5 ties count as 0.5 expected accuracy to avoid arbitrary tie bias
    correct = np.where(p == 0.5, 0.5, ((p > 0.5).astype(np.int8) == y).astype(np.float64))
    return float(np.mean(correct))


def kl_divergence_bernoulli(
    p_ref: np.ndarray,
    p_approx: np.ndarray,
    eps: float = PROB_CLIP_EPS,
) -> float:
    """Mean KL(p_ref || p_approx) in nats for binary distributions."""
    p = np.clip(np.asarray(p_ref, dtype=np.float64), 0.0, 1.0)
    q = clip_probs(p_approx, eps=eps)
    term1 = np.where(p > 0.0, p * np.log(np.clip(p, eps, 1.0) / q), 0.0)
    term0 = np.where(p < 1.0, (1.0 - p) * np.log(np.clip(1.0 - p, eps, 1.0) / (1.0 - q)), 0.0)
    return float(np.mean(np.maximum(term1 + term0, 0.0)))


def mae_posterior(p_ref: np.ndarray, p_approx: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(p_ref, dtype=np.float64) - np.asarray(p_approx, dtype=np.float64))))


def expected_calibration_error(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    n_bins: int = 15,
    adaptive: bool = False,
) -> tuple[float, list[dict[str, float]]]:
    """Compute ECE (uniform or adaptive quantile binning) plus bin summary for reliability plots."""
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(p_pred, dtype=np.float64)
    n = len(y)
    if adaptive:
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.quantile(p, quantiles)
        edges[0] = 0.0
        edges[-1] = 1.0
        # Deduplicate edges for discrete predictions (e.g., majority vote)
        edges = np.unique(edges)
        if len(edges) < 2:
            edges = np.array([0.0, 1.0])
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    bins_info: list[dict[str, float]] = []
    for i in range(len(edges) - 1):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == len(edges) - 2:
            in_bin = (p >= lo) & (p <= hi)
        else:
            in_bin = (p >= lo) & (p < hi)
        count = int(np.sum(in_bin))
        if count == 0:
            continue
        mean_p = float(np.mean(p[in_bin]))
        mean_y = float(np.mean(y[in_bin]))
        gap = abs(mean_p - mean_y)
        ece += (count / n) * gap
        bins_info.append(
            {
                "bin_low": lo,
                "bin_high": hi,
                "count": float(count),
                "mean_pred": mean_p,
                "empirical_rate": mean_y,
                "abs_gap": gap,
            }
        )
    return float(ece), bins_info


def calibration_intercept_slope(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    eps: float = PROB_CLIP_EPS,
) -> tuple[float, float]:
    """Logistic recalibration fit: logit(P(Y=1)) = intercept + slope * logit(p_pred).

    Ideal calibrated probabilities satisfy intercept = 0.0 and slope = 1.0.
    """
    y = np.asarray(y_true, dtype=np.float64)
    p = clip_probs(p_pred, eps=eps)
    logits = np.log(p / (1.0 - p))
    if np.std(logits) < 1e-9:
        emp = float(np.clip(np.mean(y), eps, 1.0 - eps))
        return float(np.log(emp / (1.0 - emp))), 0.0

    def nll_obj(params: np.ndarray) -> float:
        a, b = params[0], params[1]
        z = np.clip(a + b * logits, -30.0, 30.0)
        # Numerically stable logistic NLL + tiny L2 stabilization for perfect-separation edge cases
        loss = np.mean(np.logaddexp(0.0, z) - y * z)
        reg = 1e-6 * (a * a + (b - 1.0) ** 2)
        return float(loss + reg)

    res = minimize(nll_obj, x0=np.array([0.0, 1.0]), method="BFGS")
    return float(res.x[0]), float(res.x[1])


def high_confidence_error_rate(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    conf_threshold: float = 0.90,
) -> dict[str, float | int]:
    """Error rate conditioned on high-confidence predictions max(p, 1-p) >= conf_threshold."""
    y = np.asarray(y_true, dtype=np.int8)
    p = np.asarray(p_pred, dtype=np.float64)
    conf = np.maximum(p, 1.0 - p)
    hc_mask = conf >= conf_threshold
    denom = int(np.sum(hc_mask))
    if denom == 0:
        return {
            "conf_threshold": conf_threshold,
            "hc_count": 0,
            "hc_errors": 0,
            "hc_fraction": 0.0,
            "hcer": float("nan"),
        }
    preds = (p[hc_mask] >= 0.5).astype(np.int8)
    errors = int(np.sum(preds != y[hc_mask]))
    return {
        "conf_threshold": conf_threshold,
        "hc_count": denom,
        "hc_errors": errors,
        "hc_fraction": float(denom / len(y)),
        "hcer": float(errors / denom),
    }


def risk_coverage_curve(
    y_true: np.ndarray,
    p_pred: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute selective classification risk-coverage curve and AURC (Geifman & El-Yaniv, 2017)."""
    y = np.asarray(y_true, dtype=np.int8)
    p = np.asarray(p_pred, dtype=np.float64)
    conf = np.maximum(p, 1.0 - p)
    errors = np.where(p == 0.5, 0.5, ((p > 0.5).astype(np.int8) != y).astype(np.float64))

    order = np.argsort(-conf, kind="mergesort")
    sorted_errors = errors[order]
    n = len(y)
    coverages = np.arange(1, n + 1, dtype=np.float64) / n
    risks = np.cumsum(sorted_errors) / np.arange(1, n + 1, dtype=np.float64)
    aurc = float(np.mean(risks))
    return coverages, risks, aurc


def duplication_sensitivity(p_base: np.ndarray, p_dup: np.ndarray) -> dict[str, float]:
    """Compute D_k = |p(Y=1 | E^(k)) - p(Y=1 | E^(1))| summary statistics."""
    diff = np.abs(np.asarray(p_dup, dtype=np.float64) - np.asarray(p_base, dtype=np.float64))
    return {
        "mean_dk": float(np.mean(diff)),
        "median_dk": float(np.median(diff)),
        "p95_dk": float(np.percentile(diff, 95)),
        "max_dk": float(np.max(diff)),
    }


def evaluate_predictions(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    p_oracle_info_matched: np.ndarray | None = None,
    p_oracle_privileged: np.ndarray | None = None,
    n_bins: int = 15,
    conf_threshold: float = 0.90,
) -> dict[str, Any]:
    """Compute the full standardized EPISTEMIC evaluation metric suite."""
    ece_unif, bins_unif = expected_calibration_error(y_true, p_pred, n_bins=n_bins, adaptive=False)
    ece_adap, _ = expected_calibration_error(y_true, p_pred, n_bins=n_bins, adaptive=True)
    cal_int, cal_slope = calibration_intercept_slope(y_true, p_pred)
    hc = high_confidence_error_rate(y_true, p_pred, conf_threshold=conf_threshold)
    _, _, aurc = risk_coverage_curve(y_true, p_pred)

    out: dict[str, Any] = {
        "n_worlds": int(len(y_true)),
        "brier": brier_score(y_true, p_pred),
        "nll": negative_log_likelihood(y_true, p_pred),
        "accuracy": accuracy(y_true, p_pred),
        "ece_uniform_15": ece_unif,
        "ece_adaptive_15": ece_adap,
        "cal_intercept": cal_int,
        "cal_slope": cal_slope,
        "aurc": aurc,
        "hcer_090": hc["hcer"],
        "hc_count_090": hc["hc_count"],
        "hc_errors_090": hc["hc_errors"],
        "hc_fraction_090": hc["hc_fraction"],
        "clip_eps": PROB_CLIP_EPS,
        "reliability_bins": bins_unif,
    }
    if p_oracle_info_matched is not None:
        out["kl_to_info_matched"] = kl_divergence_bernoulli(p_oracle_info_matched, p_pred)
        out["mae_to_info_matched"] = mae_posterior(p_oracle_info_matched, p_pred)
    if p_oracle_privileged is not None:
        out["kl_to_privileged"] = kl_divergence_bernoulli(p_oracle_privileged, p_pred)
        out["mae_to_privileged"] = mae_posterior(p_oracle_privileged, p_pred)
    return out


def paired_world_bootstrap(
    y_true: np.ndarray,
    p_model_a: np.ndarray,
    p_model_b: np.ndarray,
    metric_fn_name: str = "brier",
    p_ref: np.ndarray | None = None,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap 95% CI and effect size for (Model A - Model B) at the world level."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    y = np.asarray(y_true, dtype=np.float64)
    pa = np.asarray(p_model_a, dtype=np.float64)
    pb = np.asarray(p_model_b, dtype=np.float64)

    if metric_fn_name == "brier":
        loss_a = (pa - y) ** 2
        loss_b = (pb - y) ** 2
    elif metric_fn_name == "nll":
        pa_c = clip_probs(pa)
        pb_c = clip_probs(pb)
        loss_a = -(y * np.log(pa_c) + (1.0 - y) * np.log(1.0 - pa_c))
        loss_b = -(y * np.log(pb_c) + (1.0 - y) * np.log(1.0 - pb_c))
    elif metric_fn_name == "kl":
        if p_ref is None:
            raise ValueError("p_ref is required for paired bootstrap on KL.")
        pr = np.clip(np.asarray(p_ref, dtype=np.float64), 0.0, 1.0)
        qa = clip_probs(pa)
        qb = clip_probs(pb)
        loss_a = np.maximum(
            np.where(pr > 0, pr * np.log(np.clip(pr, PROB_CLIP_EPS, 1.0) / qa), 0.0)
            + np.where(pr < 1, (1 - pr) * np.log(np.clip(1 - pr, PROB_CLIP_EPS, 1.0) / (1 - qa)), 0.0),
            0.0,
        )
        loss_b = np.maximum(
            np.where(pr > 0, pr * np.log(np.clip(pr, PROB_CLIP_EPS, 1.0) / qb), 0.0)
            + np.where(pr < 1, (1 - pr) * np.log(np.clip(1 - pr, PROB_CLIP_EPS, 1.0) / (1 - qb)), 0.0),
            0.0,
        )
    else:
        raise ValueError(f"Unsupported metric_fn_name: {metric_fn_name}")

    diffs = loss_a - loss_b  # Negative means Model A has lower (better) loss than Model B
    mean_diff = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1))
    cohens_dz = float(mean_diff / std_diff) if std_diff > 1e-12 else 0.0

    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = np.mean(diffs[idx], axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    return {
        "metric": metric_fn_name,
        "mean_diff_a_minus_b": mean_diff,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "cohens_dz": cohens_dz,
    }


def _per_world_loss(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    metric_fn_name: str,
    p_ref: np.ndarray | None = None,
) -> np.ndarray:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(p_pred, dtype=np.float64)
    if metric_fn_name == "brier":
        return (p - y) ** 2
    if metric_fn_name == "nll":
        pc = clip_probs(p)
        return -(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))
    if metric_fn_name == "kl":
        if p_ref is None:
            raise ValueError("p_ref is required for KL loss.")
        pr = np.clip(np.asarray(p_ref, dtype=np.float64), 0.0, 1.0)
        q = clip_probs(p)
        return np.maximum(
            np.where(pr > 0, pr * np.log(np.clip(pr, PROB_CLIP_EPS, 1.0) / q), 0.0)
            + np.where(pr < 1, (1 - pr) * np.log(np.clip(1 - pr, PROB_CLIP_EPS, 1.0) / (1 - q)), 0.0),
            0.0,
        )
    raise ValueError(f"Unsupported metric_fn_name: {metric_fn_name}")


def paired_world_bootstrap_multiseed(
    y_true: np.ndarray,
    preds_a_seeds: list[np.ndarray],
    preds_b_seeds: list[np.ndarray],
    metric_fn_name: str = "brier",
    p_ref: np.ndarray | None = None,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """World-level paired bootstrap on seed-averaged per-world losses (NOT ensemble predictions)."""
    loss_a = np.mean(
        np.stack([_per_world_loss(y_true, pa, metric_fn_name, p_ref) for pa in preds_a_seeds], axis=0),
        axis=0,
    )
    loss_b = np.mean(
        np.stack([_per_world_loss(y_true, pb, metric_fn_name, p_ref) for pb in preds_b_seeds], axis=0),
        axis=0,
    )
    diffs = loss_a - loss_b
    mean_diff = float(np.mean(diffs))
    std_diff = float(np.std(diffs, ddof=1))
    cohens_dz = float(mean_diff / std_diff) if std_diff > 1e-12 else 0.0

    rng = np.random.default_rng(seed)
    n = len(y_true)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = np.mean(diffs[idx], axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    return {
        "metric": metric_fn_name,
        "mean_diff_a_minus_b": mean_diff,
        "ci95_low": float(ci_low),
        "ci95_high": float(ci_high),
        "cohens_dz": cohens_dz,
    }


def simulation_based_calibration_check(
    y_true: np.ndarray,
    p_posterior: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Check Bayes predictive calibration (binary SBC analogue): E[Y | p_post in B] == E[p_post | B].

    For an exact Bayesian posterior conditioned on the true generative model, Y ~ Bernoulli(p_post),
    so empirical mean(Y) - mean(p_post) has variance sum(p(1-p))/N^2, and bin-level z-scores
    should be approximately standard normal.
    """
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(p_posterior, dtype=np.float64)
    n = len(y)
    mean_diff = float(np.mean(y - p))
    expected_se = float(np.sqrt(np.sum(p * (1.0 - p))) / n)
    global_z = float(mean_diff / expected_se) if expected_se > 1e-12 else 0.0

    ece_unif, bins = expected_calibration_error(y, p, n_bins=n_bins, adaptive=False)
    # Chi-square-like standardized residual sum across populated bins
    chi2_stat = 0.0
    n_active_bins = 0
    for b in bins:
        lo, hi = b["bin_low"], b["bin_high"]
        in_bin = (p >= lo) & (p <= hi) if hi == 1.0 else (p >= lo) & (p < hi)
        pb = p[in_bin]
        yb = y[in_bin]
        var_sum = float(np.sum(pb * (1.0 - pb)))
        if var_sum > 1e-6:
            chi2_stat += float((np.sum(yb - pb) ** 2) / var_sum)
            n_active_bins += 1

    return {
        "n_worlds": int(n),
        "mean_y_minus_p": mean_diff,
        "expected_se": expected_se,
        "global_z_score": global_z,
        "ece_10": ece_unif,
        "pearson_chi2": float(chi2_stat),
        "n_active_bins": int(n_active_bins),
        "bins": bins,
    }


def excess_brier_decomposition(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    p_ref: np.ndarray,
) -> dict[str, float]:
    """Exact algebraic decomposition of Brier loss relative to a reference posterior p*.

    (Y - p_theta)^2 = (Y - p*)^2 + (p_theta - p*)^2 + 2*(Y - p*)*(p* - p_theta).

    If p* = P(Y=1 | I) conditions on all information available to p_theta and is
    correctly specified, the cross term has zero expectation; a systematically negative
    cross term (z_cross << -2) diagnoses either an information advantage in p_theta over p*
    or model misspecification in p*.
    """
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(p_pred, dtype=np.float64)
    pr = np.asarray(p_ref, dtype=np.float64)

    emp_brier_model = float(np.mean((y - p) ** 2))
    emp_brier_ref = float(np.mean((y - pr) ** 2))
    expected_bayes_risk_ref = float(np.mean(pr * (1.0 - pr)))
    expected_excess_brier = float(np.mean((p - pr) ** 2))
    emp_excess_brier = emp_brier_model - emp_brier_ref

    cross_terms = 2.0 * (y - pr) * (pr - p)
    cross_mean = float(np.mean(cross_terms))
    # Under H0: Y_i ~ Bernoulli(pr_i), Var(2(Y_i - pr_i)(pr_i - p_i)) = 4 pr_i(1 - pr_i)(pr_i - p_i)^2
    cross_var_sum = float(np.sum(4.0 * pr * (1.0 - pr) * ((pr - p) ** 2)))
    cross_se = float(np.sqrt(cross_var_sum) / len(y)) if len(y) > 0 else 0.0
    cross_z = float(cross_mean / cross_se) if cross_se > 1e-12 else 0.0

    return {
        "empirical_brier_model": emp_brier_model,
        "empirical_brier_ref": emp_brier_ref,
        "expected_bayes_risk_ref": expected_bayes_risk_ref,
        "expected_excess_brier": expected_excess_brier,
        "empirical_excess_brier": emp_excess_brier,
        "finite_sample_cross_term": cross_mean,
        "cross_term_expected_se": cross_se,
        "cross_term_z_score": cross_z,
    }


def wilson_binomial_ci(
    successes: int,
    trials: int,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion (undefined if trials == 0)."""
    if trials <= 0:
        return float("nan"), float("nan")
    p_hat = successes / trials
    z2 = z * z
    denom = 1.0 + z2 / trials
    center = (p_hat + z2 / (2.0 * trials)) / denom
    half = (z * np.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * trials)) / trials)) / denom
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def tail_risk_audit(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    p_ref: np.ndarray | None = None,
    thresholds: tuple[float, ...] = (0.70, 0.80, 0.90, 0.95, 0.99),
    matched_coverages: tuple[float, ...] = (0.20, 0.40, 0.60, 0.80),
) -> dict[str, Any]:
    """Comprehensive Phase P4 tail-risk, matched-coverage, and local-error audit.

    Always reports denominators (hc_count), numerators (hc_errors), coverage,
    conditional HCER (NaN when hc_count == 0, never 0), unconditional high-confidence
    error frequency, Wilson 95% CIs, and matched-coverage risk curves.
    """
    y = np.asarray(y_true, dtype=np.int8)
    p = np.asarray(p_pred, dtype=np.float64)
    n = int(len(y))
    conf = np.maximum(p, 1.0 - p)
    pred_label = (p >= 0.5).astype(np.int8)
    wrong = (pred_label != y).astype(np.int8)
    # Tie-safe 0-1 loss for matched-coverage selective risk
    wrong_tie_safe = np.where(p == 0.5, 0.5, ((p > 0.5).astype(np.int8) != y).astype(np.float64))

    by_threshold: dict[str, dict[str, float | int]] = {}
    for tau in thresholds:
        mask = conf >= tau
        n_hc = int(np.sum(mask))
        e_hc = int(np.sum(wrong[mask])) if n_hc > 0 else 0
        cov = float(n_hc / n) if n > 0 else float("nan")
        hcer = float(e_hc / n_hc) if n_hc > 0 else float("nan")
        uncond_freq = float(e_hc / n) if n > 0 else float("nan")
        ci_lo, ci_hi = wilson_binomial_ci(e_hc, n_hc)
        unc_lo, unc_hi = wilson_binomial_ci(e_hc, n)
        by_threshold[f"{tau:.2f}"] = {
            "threshold": float(tau),
            "n_worlds": n,
            "hc_count": n_hc,
            "hc_errors": e_hc,
            "coverage": cov,
            "hcer": hcer,
            "hcer_ci95_low": ci_lo,
            "hcer_ci95_high": ci_hi,
            "unconditional_hc_error_freq": uncond_freq,
            "unconditional_ci95_low": unc_lo,
            "unconditional_ci95_high": unc_hi,
        }

    # Matched-coverage comparisons: sort by descending confidence (stable mergesort)
    order = np.argsort(-conf, kind="mergesort")
    sorted_wrong = wrong_tie_safe[order]
    sorted_conf = conf[order]
    by_coverage: dict[str, dict[str, float | int]] = {}
    for cov_target in matched_coverages:
        k = max(1, int(round(cov_target * n))) if n > 0 else 0
        if k == 0:
            by_coverage[f"{cov_target:.2f}"] = {
                "target_coverage": float(cov_target),
                "selected_count": 0,
                "errors": 0.0,
                "risk": float("nan"),
                "risk_ci95_low": float("nan"),
                "risk_ci95_high": float("nan"),
                "implied_conf_cutoff": float("nan"),
            }
            continue
        errs = float(np.sum(sorted_wrong[:k]))
        risk = float(errs / k)
        ci_lo, ci_hi = wilson_binomial_ci(int(round(errs)), k)
        by_coverage[f"{cov_target:.2f}"] = {
            "target_coverage": float(cov_target),
            "selected_count": int(k),
            "actual_coverage": float(k / n),
            "errors": errs,
            "risk": risk,
            "risk_ci95_low": ci_lo,
            "risk_ci95_high": ci_hi,
            "implied_conf_cutoff": float(sorted_conf[k - 1]),
        }

    out: dict[str, Any] = {
        "n_worlds": n,
        "by_threshold": by_threshold,
        "by_matched_coverage": by_coverage,
    }

    if p_ref is not None:
        pr = np.asarray(p_ref, dtype=np.float64)
        eps_abs = np.abs(p - pr)
        kl_per_world = _per_world_loss(y, p, "kl", p_ref=pr)
        pinsker_bound = np.sqrt(0.5 * kl_per_world)
        oracle_conf = np.maximum(pr, 1.0 - pr)
        p95 = float(np.percentile(eps_abs, 95))
        p99 = float(np.percentile(eps_abs, 99))
        tail95 = eps_abs[eps_abs >= p95]
        out["local_posterior_error"] = {
            "mean_abs_err": float(np.mean(eps_abs)),
            "median_abs_err": float(np.median(eps_abs)),
            "p95_abs_err": p95,
            "p99_abs_err": p99,
            "max_abs_err": float(np.max(eps_abs)),
            "tail_conditional_mean_p95": float(np.mean(tail95)) if tail95.size > 0 else float("nan"),
            "mean_kl": float(np.mean(kl_per_world)),
            "p95_kl": float(np.percentile(kl_per_world, 95)),
            "p99_kl": float(np.percentile(kl_per_world, 99)),
            "max_kl": float(np.max(kl_per_world)),
            "pinsker_max_violation": float(np.max(eps_abs - pinsker_bound)),
            "overconfident_vs_oracle_005_rate": float(np.mean(conf > oracle_conf + 0.05)),
            "overconfident_vs_oracle_010_rate": float(np.mean(conf > oracle_conf + 0.10)),
            "hc090_disagree_oracle_count": int(np.sum((conf >= 0.90) & ((p >= 0.5) != (pr >= 0.5)))),
            "hc090_oracle_below_090_count": int(np.sum((conf >= 0.90) & (oracle_conf < 0.90))),
            "decision_margin_crossings_050": int(np.sum((p >= 0.5) != (pr >= 0.5))),
            "decision_margin_crossings_090_action": int(np.sum((p >= 0.90) != (pr >= 0.90))),
        }
    return out


def crossed_world_seed_bootstrap(
    y_true: np.ndarray,
    preds_a_seeds: list[np.ndarray],
    preds_b_seeds: list[np.ndarray],
    metric_fn_name: str = "brier",
    p_ref: np.ndarray | None = None,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Two-way crossed world x seed uncertainty audit separating sampling vs. seed variance.

    Computes:
    - Per-seed mean loss differences (if both models share seed count S, paired by seed;
      otherwise comparing each seed of A against the mean of B).
    - World-only paired bootstrap 95% CI (treating seeds as fixed, resampling worlds).
    - Crossed world x seed bootstrap 95% CI (jointly resampling worlds AND seeds).
    Explicitly flags small-seed-count limitations when S < 10.
    """
    losses_a = np.stack(
        [_per_world_loss(y_true, pa, metric_fn_name, p_ref) for pa in preds_a_seeds], axis=0
    )  # (S_a, W)
    losses_b = np.stack(
        [_per_world_loss(y_true, pb, metric_fn_name, p_ref) for pb in preds_b_seeds], axis=0
    )  # (S_b, W)
    sa, n_worlds = losses_a.shape
    sb = losses_b.shape[0]

    # Seed-averaged world differences (world-sampling component)
    mean_w_a = np.mean(losses_a, axis=0)
    mean_w_b = np.mean(losses_b, axis=0)
    diffs_w = mean_w_a - mean_w_b
    point_diff = float(np.mean(diffs_w))
    std_w = float(np.std(diffs_w, ddof=1)) if n_worlds > 1 else 0.0

    # Per-seed mean loss differences
    seed_means_a = np.mean(losses_a, axis=1)
    seed_means_b = np.mean(losses_b, axis=1)
    if sa == sb:
        per_seed_diffs = (seed_means_a - seed_means_b).tolist()
    else:
        per_seed_diffs = (seed_means_a - float(np.mean(seed_means_b))).tolist()
    seed_diff_std = float(np.std(per_seed_diffs, ddof=1)) if len(per_seed_diffs) > 1 else 0.0

    rng = np.random.default_rng(seed)
    w_idx = rng.integers(0, n_worlds, size=(n_resamples, n_worlds))
    boot_world = np.mean(diffs_w[w_idx], axis=1)
    w_lo, w_hi = np.percentile(boot_world, [2.5, 97.5])

    # Two-way crossed resample: resample evaluation worlds AND seeds jointly (preserving world pairing)
    boot_crossed = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        wi = w_idx[b]
        si_a = rng.integers(0, sa, size=sa) if sa > 1 else np.zeros(1, dtype=np.int64)
        si_b = rng.integers(0, sb, size=sb) if sb > 1 else np.zeros(1, dtype=np.int64)
        val_a = float(np.mean(losses_a[si_a][:, wi]))
        val_b = float(np.mean(losses_b[si_b][:, wi]))
        boot_crossed[b] = val_a - val_b
    c_lo, c_hi = np.percentile(boot_crossed, [2.5, 97.5])

    return {
        "metric": metric_fn_name,
        "n_worlds": int(n_worlds),
        "n_seeds_a": int(sa),
        "n_seeds_b": int(sb),
        "mean_diff_a_minus_b": point_diff,
        "cohens_dz_world": float(point_diff / std_w) if std_w > 1e-12 else 0.0,
        "world_boot_ci95": [float(w_lo), float(w_hi)],
        "crossed_world_seed_ci95": [float(c_lo), float(c_hi)],
        "per_seed_diffs": [float(x) for x in per_seed_diffs],
        "seed_diff_std": seed_diff_std,
        "small_seed_warning": bool(max(sa, sb) < 10 and max(sa, sb) > 1),
    }


def fit_temperature_scaling(
    y_cal: np.ndarray,
    p_cal: np.ndarray,
    eps: float = PROB_CLIP_EPS,
) -> float:
    """Fit single scalar temperature T > 0 on a held-out calibration split by minimizing NLL."""
    y = np.asarray(y_cal, dtype=np.float64)
    p = clip_probs(p_cal, eps=eps)
    logits = np.log(p / (1.0 - p))

    def nll_obj(log_t: np.ndarray) -> float:
        t_val = float(np.exp(np.clip(log_t[0], -3.0, 3.0)))
        z = np.clip(logits / t_val, -30.0, 30.0)
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    res = minimize(nll_obj, x0=np.array([0.0]), method="BFGS")
    return float(np.exp(np.clip(res.x[0], -3.0, 3.0)))


def apply_temperature_scaling(
    p_pred: np.ndarray,
    temperature: float,
    eps: float = PROB_CLIP_EPS,
) -> np.ndarray:
    """Apply temperature scaling p_cal = sigmoid(logit(p) / T)."""
    p = clip_probs(p_pred, eps=eps)
    logits = np.log(p / (1.0 - p))
    z = np.clip(logits / max(float(temperature), 1e-4), -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-z))).astype(np.float64)

