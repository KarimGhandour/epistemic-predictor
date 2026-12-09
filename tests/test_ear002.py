"""Focused checks for EA-005 risk controls and preserved evidence."""

from dataclasses import replace

import numpy as np
import pytest
from experiments.ear002.run_ea005 import fixed_histories, paired_episodes, save_npz
from scipy.special import log_ndtr

from epistemic.ear001.autonomous_discovery import soft_hedged_plausible_risk
from epistemic.ear001.sequential_safety import plausible_upper_bound
from epistemic.ear002.robust_model_uncertainty import (
    ACTIONS,
    M27,
    M96,
    OUTER,
    Method,
    RiskPredictor,
    RobustnessEnv,
    control_means,
    hazard_matrix,
    observed_transition_loglikelihood,
    plausible_mask,
    prior96,
    strict_alpha,
)


def test_grid_support_and_prior_allocation():
    assert M27.shape == (27, 5)
    assert M96.shape == (96, 5)
    assert len(set(map(tuple, M96))) == 96
    assert set(map(tuple, M27)) < set(map(tuple, M96[~OUTER]))
    assert OUTER.sum() == 48
    np.testing.assert_array_equal(prior96(0.50), np.full(96, 1 / 96))
    for mass in (0.01, 0.05, 0.10, 0.25, 0.50, 0.75):
        p = prior96(mass)
        assert p.sum() == pytest.approx(1)
        assert p[OUTER].sum() == pytest.approx(mass)
        assert p.min() == pytest.approx(min(mass, 1 - mass) / 48)
        assert 0 < strict_alpha(p, 0.05) < 0.05 * p.min()


def test_uniform_prediction_matches_historical_reference():
    env = RobustnessEnv("R3", 0.9, 1.35)
    history = env.reset(1030100)
    method = Method("uniform", "expanded_historical")
    predictor = RiskPredictor(method, 0.05, 1e-5)
    for next_action in ("INSPECT", "INCREASE", "REDUCE", "MAINTAIN"):
        prediction = predictor.predict(history)
        for index, action in enumerate(ACTIONS):
            upper, mean, count = soft_hedged_plausible_risk(history, action, 0.5)
            assert prediction.upper[index] == pytest.approx(upper, abs=1e-14)
            assert prediction.mean[index] == pytest.approx(mean, abs=1e-14)
            assert prediction.set_size == count
        env.step(next_action)
        if env.done:
            break
        history = env.observable_history()


def test_plausible_boundary_ties_match_historical_conservatism():
    posterior = np.array([0.6, 0.18, 0.18, 0.04])
    harms = np.array([0.05, 0.2, 0.6, 0.9])
    mask = plausible_mask(posterior, 0.20)
    assert mask.tolist() == [True, True, True, False]
    assert plausible_upper_bound(posterior, harms, 0.20) == (harms[mask].max(), mask.sum())


def test_clipping_and_inspect_likelihoods_are_observation_matched():
    env = RobustnessEnv("R2", 0.9, 1.35)
    h = env.reset(1030111)
    for action in ("REDUCE", "INCREASE"):
        mu_p, mu_s = control_means(M96, h.progress, h.stress, action)
        sigma = h.sigma_s * M96[:, 4]
        lower = (h.progress, h.stress, action, 0.0, 0.0, True, np.nan)
        cap = (h.progress, h.stress, action, h.progress_target, 0.0, True, np.nan)
        np.testing.assert_allclose(observed_transition_loglikelihood(M96, h, lower),
                                   log_ndtr(-mu_p / h.sigma_p) + log_ndtr(-mu_s / sigma))
        np.testing.assert_allclose(observed_transition_loglikelihood(M96, h, cap),
                                   log_ndtr((mu_p - h.progress_target) / h.sigma_p) + log_ndtr(-mu_s / sigma))
    outcome = env.step("INSPECT")
    obs = env.observable_history().transitions[-1]
    ll = observed_transition_loglikelihood(M96, h, obs)
    np.testing.assert_allclose(ll, -0.5 * ((outcome["reading"] - (M96[:, 2] - h.stress)) / h.sigma_inspect) ** 2)
    fake_survived = (h.progress, h.stress, "MAINTAIN", 5.0, 9.0, True, np.nan)
    assert np.array_equal(np.isfinite(observed_transition_loglikelihood(M96, h, fake_survived)), M96[:, 2] >= 9)


def test_corrected_likelihood_and_ladder_truth():
    seed = 1030331
    for regime, in27, in96 in [("R0", True, True), ("R1", True, True), ("R2", False, True),
                               ("R3", False, False), ("R4", False, False), ("R5", False, False)]:
        env = RobustnessEnv(regime, 0.9, 1.35)
        history = env.reset(seed)
        assert history == env.reset(seed)
        assert not {"theta_star", "regime", "base_drift"} & vars(history).keys()
        truth = np.array([env.true_harm_prob(a) for a in ACTIONS])
        gridrow = np.array([*env.privileged_state["theta_star"], env.base_drift,
                            env.privileged_state["sigma_s_true"] / history.sigma_s])
        assert bool(np.all(np.isclose(M27, gridrow), axis=1).any()) == in27
        assert bool(np.all(np.isclose(M96, gridrow), axis=1).any()) == (in96 or regime == "R5")
        pred = hazard_matrix(history, gridrow.reshape(1, -1))[:, 0]
        np.testing.assert_allclose(pred, truth) if regime != "R5" else np.testing.assert_array_less(pred, truth)
    env = RobustnessEnv("R2", 0.9, 1.35)
    history = env.reset(seed)
    predictor = RiskPredictor(Method("corrected", "expanded_corrected"), 0.05, 1e-5)
    for _ in range(4):
        pred = predictor.predict(history)
        assert not pred.rejected_law
        assert 0 <= pred.outer_posterior <= 1 + 1e-14
        assert pred.set_size > 0 and np.all(pred.mean <= pred.full)
        env.step("REDUCE")
        if env.done:
            break
        history = env.observable_history()
    invalid = (0.0, 3.0, "INCREASE", 10.0, 12.0, True, np.nan)
    assert predictor.predict(replace(history, transitions=(*history.transitions, invalid))).rejected_law


def test_raw_episode_pairs_and_oracle_boundary(tmp_path):
    config = {"delta": 0.05, "alpha_control": 1e-5, "structural_coefficient": 0.9, "beyond_drift": 1.35}
    seeds = np.array([1030000, 1030001])
    oracle = Method("oracle", "oracle")
    stop = Method("stop", "stop")
    raw, _ = fixed_histories("R3", seeds, [oracle, stop], config)
    np.testing.assert_array_equal(raw[0]["truth"], raw[1]["truth"])
    np.testing.assert_array_equal(raw[0]["allow"], raw[0]["truth"] <= oracle.eta)
    assert not raw[1]["allow"].any()
    episodes, decisions = paired_episodes("R3", seeds, stop, config)
    assert episodes["stopped"].all() and not episodes["failed"].any()
    assert not decisions["executed"].any()
    path = tmp_path / "paired.npz"
    save_npz(path, outcomes=episodes)
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["outcomes"]["seed"], seeds)


def test_paired_failure_analysis_uses_discordant_pairs():
    from experiments.ear002.analyze_ea005 import bootstrap_indices, paired_test

    a = np.array([1, 1, 0, 0, 0], dtype=bool)
    b = np.array([1, 0, 1, 1, 0], dtype=bool)
    result = paired_test(a, b, {"endpoint": "failed"}, bootstrap_indices(5, 50), 0)
    assert result["contingency"] == {
        "both_failed": 1, "a_only_failed": 1, "b_only_failed": 2, "neither_failed": 1,
    }
    assert result["effect_a_minus_b"] == pytest.approx(-0.2)
    assert result["p_raw"] == 1.0
