"""EA-005D numerical budgets, acquisition controls, and archived evidence."""

import hashlib
from pathlib import Path

import numpy as np
import pytest
from experiments.ear002.run_ea005d import EPISODE, STEP, Policy, make_env, simulate

from epistemic.ear002.robust_model_uncertainty import M96
from epistemic.ear002.sequential_control import BayesFilter, Budget, Reading, binary_world_reference

CONFIG = {"eta": 0.05, "delta": 0.05, "beyond_drift": 1.35, "structural_coefficient": 0.9,
          "margin": 0.025, "max_study_observations": 2, "observation_opportunity_cost": .35}


def test_budget_accepts_exact_balance_and_rejects_excess():
    budget = Budget("spend", .15, .05, 25)
    with pytest.raises(ValueError):
        budget.charge(.051, budget.limit(0, 100))
    for _ in range(3):
        limit = budget.limit(0, 100)
        budget.charge(limit, limit)
    assert budget.spent == pytest.approx(.15)
    assert budget.remaining >= 0
    with pytest.raises(ValueError):
        budget.charge(.0001, budget.limit(5, 50))
    assert budget.spent == pytest.approx(.15)
    assert Budget("dynamic", .10, .05, 25).limit(20, 2) == pytest.approx(.02)
    assert Budget("linear", .10, .05, 25).limit(20, 2) == pytest.approx(.004)


def test_blind_and_existing_measurement_laws_match_paired_regimes():
    envs = [make_env(r, CONFIG) for r in ("R2", "R4", "R5")]
    for channel in ("inspect", "blind"):
        for env in envs:
            env.reset(1230000)
        values = [env.acquisition(channel, .12) for env in envs]
        assert values[0] == values[1] == values[2]
        assert all(env.observable_history() == envs[0].observable_history() for env in envs)
        assert all(v[1]["true_harm_prob"] == 0 and v[1]["net_utility"] == -2.5 for v in values)
    distinct = 0
    for seed in range(1230000, 1230040):
        for env in envs:
            env.reset(seed)
        y = [env.acquisition("dynamics", .12)[0] for env in envs]
        distinct += len(set(y)) > 1
    assert distinct > 10


def test_blind_preserves_prior_and_positive_dynamics_updates_direction():
    env = make_env("R4", CONFIG)
    obs = env.reset(1230000)
    assert not {"regime", "theta_star", "true_harm_prob"} & vars(obs).keys()
    filt = BayesFilter(.05, expanded=True)
    prior = filt.posterior.copy()
    env.acquisition("blind", .12)
    filt.update(env.observable_history(), Reading("blind", 1, .12))
    np.testing.assert_array_equal(filt.posterior, prior)
    under = BayesFilter(.05, expanded=True)
    over = BayesFilter(.05, expanded=True)
    for bayes, result in [(over, 1), (under, 0)]:
        bayes.update(env.observable_history(), Reading("dynamics", result, .12))
        assert bayes.posterior.sum() == pytest.approx(1)
    high = filt.grid[:, 3] > 1
    assert over.posterior[high].sum() > prior[high].sum() > under.posterior[high].sum()
    assert not np.any(np.isclose(filt.grid[:, 3], 1.35))


def test_m96_risks_and_predictive_update_respect_observable_prefix():
    a, b = [make_env(r, CONFIG) for r in ("R2", "R5")]
    pre = a.reset(1230000)
    assert pre == b.reset(1230000)
    fa, fb = BayesFilter(.05), BayesFilter(.05)
    assert fa.grid.shape == M96.shape
    np.testing.assert_array_equal(fa.risks(pre), fb.risks(b.observable_history()))
    for f, e in ((fa, a), (fb, b)):
        e.step("MAINTAIN")
        f.update(e.observable_history())
    assert not np.allclose(fa.posterior, fb.posterior)


def test_numerical_charges_and_episode_trace_reproduce_on_execution():
    method = Policy("probe", "margin", "spend", .25, "dynamics", True)
    row1, trace1 = simulate(1230000, "R4", method, CONFIG)
    row2, trace2 = simulate(1230000, "R4", method, CONFIG)
    a, b = np.array(row1, dtype=EPISODE), np.array(row2, dtype=EPISODE)
    assert a.dtype.names[-1] == "cpu_seconds"
    for col in a.dtype.names[:-1]:
        assert a[col] == b[col]
    x, y = [np.array([(0, *row) for row in trace], dtype=STEP) for trace in (trace1, trace2)]
    for col in x.dtype.names:
        np.testing.assert_array_equal(x[col], y[col])
    running = np.r_[0, np.cumsum(x["charge"][:-1])]
    np.testing.assert_allclose(x["remaining"], .25 - running, atol=1e-14)
    assert np.all(x["charge"] <= x["limit"])
    assert np.all(x["charge"][x["action"] >= 3] == 0)
    assert np.all(x["remaining"] >= 0)
    assert a["spent"] <= .25
    if a["failed"]:
        assert x["harm"].sum() == 1 and x["harm"][-1]


def test_value_of_information_depends_on_the_action():
    example = binary_world_reference()
    m = example["measurements"]
    assert m["dynamics"]["net_evsi"] > 0 > m["nuisance_bit"]["net_evsi"]
    assert m["nuisance_bit"]["joint_world_information_bits"] > m["dynamics"]["joint_world_information_bits"]
    assert [o["decision"] for o in m["dynamics"]["rows"]] == ["execute", "veto"]


def test_ear005c_statistical_artifact_preserved():
    root = Path(__file__).resolve().parents[1]
    source = root / "results/EAR-002/ea005c/statistics.json"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == "1be8f6e67068c07da3c8efe7e4e746fe500e1a6200ea97a71aea33ffc44ed5f0"
