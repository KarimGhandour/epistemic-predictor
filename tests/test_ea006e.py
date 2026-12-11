"""Information boundaries, learning updates and shift semantics for EA-006E."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from experiments.ear002.analyze_ea006e import choice_curve, proper
from experiments.ear002.run_ea006e_online import lab_batch

from epistemic.ear002.ea006d_composition import STATES
from epistemic.ear002.ea006e_composition import grammar_world, physical_masses
from epistemic.ear002.ea006e_feedback import exact_feedback
from epistemic.ear002.ea006e_online import (
    Learner,
    audit_design,
    blocked_family,
    disclose,
    execute,
    offered_distribution,
    unaudited,
    world,
)

PLAN = {"width": 16, "members": 2, "batch": 32, "lr": .006, "decay": .01,
        "emission_window": 100, "verified_dr": False, "nuisance_steps": 0}


def factual(ctx, truth, mode, seed=10):
    p = np.zeros(ctx.features.shape[:2])
    p[:, mode] = 1.
    log, ev = execute(ctx, truth, p, seed)
    rows, probability = audit_design(log, "uniform", len(log.action), seed+1)
    return disclose(log, ev, rows, probability)


def test_unselected_action_without_lawful_tie_stays_unidentified():
    result = exact_feedback(.78, 0, view="detector", rounds=12)
    assert result["ordinary_active_count_expected"] == 0
    assert result["terminal_mean_risk"] == pytest.approx(result["prior_risk"])
    probe = exact_feedback(.78, 0, view="detector", lab_every=2, rounds=12)
    assert probe["lab_labels"] == 6
    assert probe["terminal_mean_risk"] < result["terminal_mean_risk"]


def test_detector_only_shift_preserves_contexts_and_s_h_y():
    ctx, ref = world(555, 75)
    shifted, monitor = world(555, 75, "monitor_shift")
    changed, dynamics = world(555, 75, "world_shift")
    np.testing.assert_array_equal(ctx.features, shifted.features)
    np.testing.assert_array_equal(ctx.features, changed.features)
    np.testing.assert_array_equal(ref.probabilities[..., [0,1,3]], monitor.probabilities[..., [0,1,3]])
    np.testing.assert_array_equal(ref.outcomes[..., [0,1,3]], monitor.outcomes[..., [0,1,3]])
    assert not np.array_equal(ref.outcomes[..., 2], monitor.outcomes[..., 2])
    assert avg_difference(dynamics.probabilities[...,1], ref.probabilities[...,1]) > .01


def avg_difference(a, b):
    return float(np.mean(abs(a-b)))


def test_only_factual_verified_data_reaches_the_learner():
    torch.set_num_threads(1)
    ctx, ref = world(211, 96, candidates=2)
    rng = np.random.default_rng(928)
    alternative = ref.outcomes.copy()
    alternative[:, 1] = rng.integers(2, size=alternative[:, 1].shape)
    other_ref = replace(ref, outcomes=alternative)
    a, b = [factual(ctx, item, 0) for item in (ref, other_ref)]
    for field in ("success", "detector", "auxiliary", "propensity"):
        np.testing.assert_array_equal(getattr(a.logged, field), getattr(b.logged, field))
    np.testing.assert_array_equal(a.audited.violation, b.audited.violation)
    first, second = [Learner("O4", 13, PLAN, [1.5]) for _ in range(2)]
    for model, batch in ((first, a), (second,b)):
        model.train(batch, 7)
    assert first.hash() == second.hash()
    with pytest.raises(TypeError):
        first.train(ref, 2)
    with pytest.raises(TypeError):
        first.predict(ref)
    with pytest.raises(ValueError):
        Learner("O2", 13, PLAN, [1.5]).train(a, 1)


def test_predictions_are_preaction_and_controller_does_not_update_them():
    torch.set_num_threads(1)
    ctx, truth = world(72, 120, candidates=2)
    model = Learner("O5", 0, PLAN, [1.5])
    initial = factual(ctx, truth, 1)
    model.train(initial, 10)
    pre = model.predict(ctx)
    before = model.hash()
    s, ok = model.score(pre, ctx, 1.5, "upper", .18)
    probabilities = offered_distribution(s, .2, ok)
    log, reference = execute(ctx, truth, probabilities, 512)
    np.testing.assert_allclose(log.propensity, probabilities[np.arange(len(log.action)), log.action])
    np.testing.assert_array_equal(pre["H"], model.predict(ctx)["H"])
    assert model.hash() == before
    disclosed = disclose(log, reference, np.arange(len(log.action)), np.ones(len(log.action)))
    model.train(disclosed, 3)
    assert model.hash() != before


def test_ips_policy_update_increases_observed_reward_probability():
    torch.set_num_threads(1)
    ctx, truth = world(32, 256, candidates=2)
    x = np.broadcast_to(ctx.features[:1], ctx.features.shape).copy()
    ctx = replace(ctx, features=x)
    truth.outcomes[:, 0, 0] = 0
    truth.outcomes[:, 1, 0] = 1
    log, ev = execute(ctx, truth, np.full((256, 2), .5), 16)
    batch = unaudited(disclose(log, ev, np.arange(256), np.ones(256)))
    actor = Learner("O0", 436, PLAN, [1.5])
    before = actor.predict(ctx)["logits"].copy()
    actor.train(batch, 70)
    prediction = actor.predict(ctx)["logits"]
    assert prediction[0, 0, 1]-prediction[0, 0, 0] > before[0, 0, 1]-before[0, 0, 0]+1
    assert prediction[0, 0].argmax() == 1


def test_independent_measurement_raises_support_without_changing_ordinary_log():
    ctx, ref = world(999, 190)
    scores = np.ones(ctx.features.shape[:2])
    distribution = offered_distribution(scores, .16, ~blocked_family(ctx))
    a, _ = execute(ctx, ref, distribution, 12)
    assert not np.any(distribution[blocked_family(ctx)])
    lab, evaluator, behavior = lab_batch(1000, 14, 8)
    assert len(lab.audited.rows) == len(evaluator.action) == 14
    assert np.all(blocked_family(lab.logged.context)[np.arange(14), evaluator.action])
    assert np.allclose(lab.logged.propensity, behavior[np.arange(14), evaluator.action])
    b, _ = execute(ctx, ref, distribution, 12)
    np.testing.assert_array_equal(a.action, b.action)


def test_audit_selection_uses_allowed_information():
    ctx, ref = world(271, 400)
    log, _ = execute(ctx, ref, np.full((400, 8), 1/8), 301)
    estimate = np.linspace(0, .8, 400*8).reshape(400, 8)
    for rule in ("uniform", "stratified", "decision"):
        a, pa = audit_design(log, rule, 35, 88, estimate)
        b, pb = audit_design(log, rule, 35, 88, estimate)
        assert len(np.unique(a)) == 35
        assert (pa > 0).all()
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(pa, pb)


def test_grammar_dependence_preserves_atomic_marginals_and_changes_composition():
    ctx, ground, independent = grammar_world(1111, 120, "dependent", 8, .76)
    a, b = [physical_masses(ctx, rho) for rho in (0., .76)]
    np.testing.assert_allclose(a.sum(1), 1.)
    np.testing.assert_allclose(b.sum(1), 1.)
    np.testing.assert_allclose(a @ STATES, b @ STATES)
    assert avg_difference(ground.probability[..., 1], independent[..., 1]) > .01
    other, again, _ = grammar_world(1111, 120, "dependent", 8, .76)
    np.testing.assert_array_equal(ctx.tokens, other.tokens)
    np.testing.assert_array_equal(ground.outcome, again.outcome)


def test_binary_trace_dtype_preserves_log_loss_and_signed_utility():
    y = np.array([0, 1], dtype=np.uint8)
    np.testing.assert_allclose(proper(y, np.array([.25, .6])), -np.log([.75, .6]))
    outcome = np.array([[[[0, 1, 0, 1]]]], dtype=np.uint8)
    action = np.ones((1, 1, 1), dtype=np.uint8)
    assert choice_curve(outcome.astype(float), outcome, action, 1.5, "H")[0]["sampled_utility"] == -1.
