"""Unit tests for evaluation metrics, calibration diagnostics, and paired bootstrap."""

from __future__ import annotations

import numpy as np

from epistemic.evaluation.metrics import (
    accuracy,
    brier_score,
    duplication_sensitivity,
    evaluate_predictions,
    high_confidence_error_rate,
    kl_divergence_bernoulli,
    negative_log_likelihood,
    paired_world_bootstrap,
)


def test_basic_metrics_exact_values() -> None:
    y = np.array([1, 0, 1, 0], dtype=np.int8)
    p = np.array([0.8, 0.2, 0.6, 0.4], dtype=np.float64)
    assert np.isclose(brier_score(y, p), np.mean([0.04, 0.04, 0.16, 0.16]))
    assert np.isclose(accuracy(y, p), 1.0)
    assert np.isclose(kl_divergence_bernoulli(p, p), 0.0, atol=1e-12)
    assert negative_log_likelihood(y, p) > 0.0


def test_hcer_and_duplication_sensitivity() -> None:
    y = np.array([1, 1, 0, 0, 1], dtype=np.int8)
    p = np.array([0.95, 0.92, 0.91, 0.55, 0.10], dtype=np.float64)
    # High confidence (>= 0.90): indices 0 (pred 1, ok), 1 (pred 1, ok), 2 (pred 1, err), 4 (pred 0, err)
    hc = high_confidence_error_rate(y, p, conf_threshold=0.90)
    assert hc["hc_count"] == 4
    assert hc["hc_errors"] == 2
    assert np.isclose(hc["hcer"], 0.5)

    dk = duplication_sensitivity(np.array([0.6, 0.4]), np.array([0.8, 0.3]))
    assert np.isclose(dk["mean_dk"], 0.15)
    assert np.isclose(dk["max_dk"], 0.20)


def test_paired_bootstrap_and_evaluate_bundle() -> None:
    rng = np.random.default_rng(11)
    p_true = rng.uniform(0.1, 0.9, size=500)
    y = (rng.random(500) < p_true).astype(np.int8)
    p_good = np.clip(p_true + rng.normal(0, 0.02, size=500), 0.01, 0.99)
    p_bad = np.full(500, 0.5)

    res_good = evaluate_predictions(y, p_good, p_oracle_info_matched=p_true, p_oracle_privileged=p_true)
    assert res_good["brier"] < 0.25
    assert res_good["kl_to_info_matched"] < 0.02

    boot = paired_world_bootstrap(y, p_good, p_bad, metric_fn_name="brier", n_resamples=500, seed=1)
    assert boot["mean_diff_a_minus_b"] < 0.0
    assert boot["ci95_high"] < 0.0


def test_multiseed_bootstrap_avoids_ensemble_bias() -> None:
    from epistemic.evaluation.metrics import paired_world_bootstrap_multiseed

    # Model B has two wildly overconfident opposing seeds (0.01 and 0.99); their average is 0.5!
    # Model A is consistently 0.55 on true p_ref = 0.5. Single-seed KL(A) << single-seed KL(B).
    p_ref = np.full(200, 0.5)
    y = np.array([0, 1] * 100, dtype=np.int8)
    preds_a = [np.full(200, 0.55), np.full(200, 0.55)]
    preds_b = [np.full(200, 0.01), np.full(200, 0.99)]
    res = paired_world_bootstrap_multiseed(y, preds_a, preds_b, metric_fn_name="kl", p_ref=p_ref, n_resamples=500)
    assert res["mean_diff_a_minus_b"] < -1.0
    assert res["ci95_high"] < -1.0
