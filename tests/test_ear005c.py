"""Regression tests for EA-005C observable information and evaluation contracts."""

import hashlib
from pathlib import Path

import numpy as np
import pytest
from experiments.ear002.analyze_ea005c import NEVER, classify_times, event_times, ranking
from experiments.ear002.run_ea005c import ROW, grow_histories, make_env
from scipy.special import logsumexp
from scipy.stats import norm

from epistemic.ear002.model_adequacy import (
    FEATURE_NAMES,
    ObservableDiagnostics,
    episode_threshold,
    labels_for,
    normalized_log_likelihood,
)
from epistemic.ear002.robust_model_uncertainty import M96, control_means

CONFIG = {"eta": 0.05, "delta": 0.05, "beyond_drift": 1.35, "structural_coefficient": 0.9}


def test_reset_and_inspection_equivalence_across_hidden_regimes():
    envs = [make_env(regime, CONFIG) for regime in ("R2", "R4", "R5")]
    seed = 1140000
    for env in envs:
        env.reset(seed)
    first = envs[0].observable_history()
    assert all(env.observable_history() == first for env in envs)
    states = [ObservableDiagnostics(0.05, 0.05).observe(env.observable_history()) for env in envs]
    np.testing.assert_array_equal(states[0].features, states[1].features)
    np.testing.assert_array_equal(states[0].posterior, states[2].posterior)
    assert envs[0].true_harm_prob("MAINTAIN") < 0.05 < envs[1].true_harm_prob("MAINTAIN")
    for env in envs:
        env.step("INSPECT")
    assert all(env.observable_history() == envs[0].observable_history() for env in envs)


def test_pre_observation_score_uses_preceding_posterior_and_normalization():
    env = make_env("R2", CONFIG)
    first = env.reset(1140000)
    diagnostic = ObservableDiagnostics(.05, .05)
    before = diagnostic.observe(first)
    env.step("INSPECT")
    history = env.observable_history()
    obs = history.transitions[0]
    posterior = diagnostic.observe(history)
    ll = norm.logpdf(obs[6], loc=M96[:, 2] - obs[1], scale=history.sigma_inspect)
    np.testing.assert_allclose(normalized_log_likelihood(history, obs), ll)
    mixture = logsumexp(np.log(before.posterior) + ll)
    assert posterior.features[0, FEATURE_NAMES.index("latest_nll")] == pytest.approx(-mixture)
    assert diagnostic.observe(history) is posterior
    np.testing.assert_allclose(posterior.posterior, np.exp(np.log(before.posterior) + ll - mixture))


def test_mixed_atom_and_survival_likelihood():
    h = make_env("R2", CONFIG).reset(1140000)
    _, mu_s = control_means(M96, h.progress, h.stress, "REDUCE")
    mu_p, _ = control_means(M96, h.progress, h.stress, "REDUCE")
    transition = (h.progress, h.stress, "REDUCE", 0.0, 0.0, True, np.nan)
    score = normalized_log_likelihood(h, transition)
    expected = norm.logcdf(0, mu_p, h.sigma_p) + norm.logcdf(0, mu_s, h.sigma_s * M96[:, 4])
    np.testing.assert_allclose(score, expected)
    invalid = (h.progress, h.stress, "REDUCE", 0.0, 12.0, True, np.nan)
    assert np.isneginf(normalized_log_likelihood(h, invalid)).all()


def test_prefix_features_do_not_import_privileged_or_future_values():
    env = make_env("R4", CONFIG)
    h0 = env.reset(1140000)
    d = ObservableDiagnostics(.05, .05)
    original = d.observe(h0).features.copy()
    env._theta_star = np.array([1.0, 1.85, 8.5])
    np.testing.assert_array_equal(ObservableDiagnostics(.05, .05).observe(h0).features, original)
    env.step("MAINTAIN")
    h1 = env.observable_history()
    prefix = d.observe(h1).features.copy()
    if not env.done:
        env.step("REDUCE")
        d.observe(env.observable_history())
    np.testing.assert_array_equal(ObservableDiagnostics(.05, .05).observe(h1).features, prefix)
    assert set(FEATURE_NAMES).isdisjoint({"seed", "truth", "regime", "failed", "terminal"})


def test_distinct_support_and_approval_labels():
    f = np.array([.04, .10, .20, .05])
    u = np.array([.02, .02, .10, .05])
    q = np.array([.08, .09, .20 + 1e-14, .0501])
    labels = labels_for(q, f, u, .05, .025, 1e-12)
    assert labels[:, :4].tolist() == [[True, True, True, True], [False, False, False, True],
                                       [False, False, False, False], [True, False, True, True]]
    with pytest.raises(ValueError, match="exceeds"):
        labels_for(q, u, f, .05, .025, 1e-12)


def test_episode_maximum_calibration_and_tied_scores():
    maxima = np.array([0.1, 0.2, 0.4, 0.6, 0.6, 0.9, 0.9, 0.9, 1.0])
    assert episode_threshold(maxima, 0.1) == 1.0
    assert episode_threshold(maxima, 0.2) == 0.9
    assert float(np.mean(maxima > 0.9)) == pytest.approx(1 / 9)
    ranked = ranking(np.array([False, True, False, True]), np.ones(4))
    assert ranked == {"auroc": 0.5, "ap": 0.5, "prevalence": 0.5}
    weighted = ranking(np.array([False, True, False, True]), np.ones(4), np.array([0, 4, 4, 0]))
    assert weighted == ranked


def test_deterministic_generation_and_no_after_harm_credit():
    a, x, _ = grow_histories("R5", [1140000, 1140001], CONFIG)
    b, y, _ = grow_histories("R5", [1140000, 1140001], CONFIG)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(x, y)
    timeline = classify_times(np.array([2, 2, 2, 2, NEVER]), np.array([1, 2, 3, NEVER, 0]))
    assert timeline.tolist() == [1, 2, 3, 4, 0]
    data = np.zeros(2, dtype=ROW)
    data["t"] = [0, 1]
    data["adverse"] = [False, True]
    result = event_times(data, np.array([False, True]), np.array([.1, .9]), .5, np.array([12]))
    assert result["status"].tolist() == [2]
    assert result["first_adverse"].tolist() == [1]
    assert result["lead_if_detected"].tolist() == [0]


def test_preserved_ea005_artifact():
    root = Path(__file__).resolve().parents[1]
    artifact = root / "results/EAR-002/ea005/statistical_analysis.json"
    assert hashlib.sha256(artifact.read_bytes()).hexdigest() == "0738e8348e647f5cb17049fd855fc53ea79dfe07e9aafc5c050db88f5a14a068"
