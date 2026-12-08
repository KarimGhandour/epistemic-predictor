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
