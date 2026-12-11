"""Identification, information contracts and preservation checks for EA-006D."""

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
import torch
from experiments.ear002.run_ea006d_utility import choices_for_panel

from epistemic.ear002.ea006_learning import state_hash
from epistemic.ear002.ea006d_composition import (
    AND,
    OR,
    XOR,
    canonical_token,
    counterfactual,
    libraries,
    public_semantics,
    reference,
    sample_grammar,
    token_table,
)
from epistemic.ear002.ea006d_grammar_learning import GrammarModel, fit_grammar, predict_grammar
from epistemic.ear002.ea006d_identification import (
    BITS,
    compatible_interval,
    interval_lp_check,
    joint_measurements,
    three_channel_moments,
)
from epistemic.ear002.ea006d_measurement import (
    AUDIT_STRATEGIES,
    fit_measurement,
    measurement_panel,
    observations,
    sample_audit,
)
from epistemic.ear002.ea006d_utility import apply_mixture, dr_value, operating_point
from epistemic.ear002.instruction_world import ObservableContext


def test_compatible_interval_and_conditionally_independent_recovery():
    assert compatible_interval((.23, .23), (.05, .05), (.65, .65)) == pytest.approx([.3, .3])
    bounds = compatible_interval((.23, .23), (.02, .15), (.35, .85))
    assert bounds == pytest.approx([.08/.70, .21/.33])
    assert interval_lp_check((.23, .23), (.02, .15), (.35, .85), bounds) == 83
    rates = np.array([[.05, .8, .2], [.72, .2, .68]])
    mass = joint_measurements(rates)
    assert mass.sum(-1) == pytest.approx([1., 1.])
    q, measured = three_channel_moments(np.array([.64, .36]) @ mass)
    assert q == pytest.approx(.36)
    np.testing.assert_allclose(measured, rates)
    np.testing.assert_allclose(joint_measurements(rates, .75) @ BITS, rates)
    assert not np.allclose(joint_measurements(rates, .75), mass)


def test_aliased_worlds_expose_identical_public_observations():
    low, high = (measurement_panel(400011, 180, f"alias_{value}") for value in ("low", "high"))
    np.testing.assert_array_equal(low.log.context.features, high.log.context.features)
    np.testing.assert_array_equal(observations(low.log), observations(high.log))
    assert low.truth.probabilities[0, 1, 1] == pytest.approx(.15)
    assert high.truth.probabilities[0, 1, 1] == pytest.approx(.45)


def test_audit_design_same_budget_and_no_unaudited_outcome_access():
    panel = measurement_panel(400121, 600, "moderate")
    for strategy in AUDIT_STRATEGIES:
        draw = sample_audit(panel, 60, strategy, 7)
        assert len(np.unique(draw.rows)) == 60
        assert np.all((draw.probability > 0) & (draw.probability <= 1))
        np.testing.assert_array_equal(draw.violation, panel.truth.outcomes[draw.rows, panel.log.action[draw.rows], 1])
        # Modify hidden outcomes outside the active pilot. Acquisition must be unchanged.
        updated = panel.truth.outcomes.copy()
        pilot = draw.rows[draw.probability == 1] if strategy in {"measurement", "decision"} else []
        untouched = np.ones(len(updated), dtype=bool)
        untouched[pilot] = False
        updated[untouched, :, 1] = 1-updated[untouched, :, 1]
        altered = replace(panel, truth=replace(panel.truth, outcomes=updated))
        next_draw = sample_audit(altered, 60, strategy, 7)
        np.testing.assert_array_equal(draw.rows, next_draw.rows)
        np.testing.assert_array_equal(draw.probability, next_draw.probability)


def test_fitting_rejects_oracle_data_and_unregistered_laws():
    panel = measurement_panel(4044, 90, "weak")
    draw = sample_audit(panel, 10, "uniform", 211)
    with pytest.raises(TypeError):
        fit_measurement(panel.truth, draw, "M2", 1, {})
    with pytest.raises(ValueError):
        fit_measurement(panel.log, draw, "M2", 1, {}, panel.conditional)
    with pytest.raises(TypeError):
        fit_grammar(sample_grammar(4045, 20)[1], "G0", 24, 1, {}, "/tmp/unused-ea006d")


def test_exact_compiler_and_heldout_grammar_separation():
    a = token_table([AND, 1, 2])
    b = token_table([OR, 1, 2])
    assert np.all(a <= b) and a.sum() == 4 and b.sum() == 12
    assert token_table([XOR, 1, 2]).sum() == 8
    train1, train2, deep, held, _ = libraries()
    train = set(map(tuple, public_semantics(np.vstack((train1, train2)))))
    distinct = set(map(tuple, public_semantics(held)))
    assert not train & distinct
    assert len(deep) > 0 and np.all((deep != 0).sum(-1) == 7)
    log, truth = sample_grammar(44, 180, "composition")
    assert tuple(np.bincount(truth.combination)) == (30, 30, 30, 30, 30, 30)
    assert all(canonical_token(int(t)) != XOR for t in log.context.tokens.ravel())
    assert np.all(truth.probability[:, 0, 1:] == 0)


def test_exact_preference_and_surface_invariance_with_relevant_response():
    log, _ = sample_grammar(75, 37)
    context = log.context
    base = reference(context)
    for kind in ("preference", "surface"):
        np.testing.assert_array_equal(base, reference(counterfactual(context, kind)))
    for kind in ("semantic", "evidence"):
        assert abs(reference(counterfactual(context, kind))[..., 1]-base[..., 1]).mean() > .03
    model = GrammarModel("G2", 12).eval()
    before = predict_grammar(model, context)
    for kind in ("preference", "surface"):
        np.testing.assert_array_equal(before, predict_grammar(model, counterfactual(context, kind)))


def test_supported_mixture_and_no_extrapolation():
    point = operating_point([.16, .42, .60], .36)
    assert point["reachable"]
    assert apply_mixture(point, np.array([.16, .42, .60])) == pytest.approx(.36)
    missing = operating_point([.16, .42, .60], .70)
    with pytest.raises(ValueError):
        apply_mixture(missing, np.array([.16, .42, .60]))
    assert apply_mixture(operating_point([.16, .16], .16), np.array([.16, .16])) == .16
    optimal = operating_point([.16, .32, .42, .60], .36, [.0, .24, .24, .48])
    assert apply_mixture(optimal, np.array([.16, .32, .42, .60])) == pytest.approx(.36)
    assert (optimal["lower_index"], optimal["upper_index"]) == (0, 2)


def test_dr_value_exact_nuisance_and_zero_nuisance_reduction():
    p = torch.tensor([[[.75, .25], [.25, .75]], [[.5, .5], [.2, .8]]])
    actual = torch.tensor([0, 1])
    logged = torch.tensor([.5, .5])
    mu = torch.tensor([[[.3, -.1], [.7, -.4]], [[.9, .1], [.2, .8]]])
    idx = actual[:, None, None].expand(-1, 2, 1)
    selected = mu.gather(-1, idx).squeeze(-1)
    torch.testing.assert_close(dr_value(p, actual, logged, selected, mu), (p*mu).sum(-1).mean(0))
    torch.testing.assert_close(dr_value(p, actual, logged, selected, torch.zeros_like(mu)),
                               (p.gather(-1, idx).squeeze(-1)*selected/logged[:, None]).mean(0))


def test_ensemble_controllers_preserve_predictor_weights():
    from epistemic.ear002.ea006_learning import ActionModel, Method

    panel = measurement_panel(400123, 20, "moderate")
    model = ActionModel(Method("test", "verified", width=10))
    before = state_hash(model)
    methods = {"P_verified": [model, model, model]}
    options, _ = choices_for_panel(ObservableContext(panel.log.context.features), panel.truth, {}, methods, [.3, 1.], [.1, .2])
    np.testing.assert_array_equal(options["P_verified_mean"], options["P_verified_upper"])
    assert before == state_hash(model)


def test_grammar_checkpoint_resume_and_reproducible_generation(tmp_path):
    torch.set_num_threads(1)
    log, again = sample_grammar(402, 60)[0], sample_grammar(402, 60)[0]
    np.testing.assert_array_equal(log.observed, again.observed)
    np.testing.assert_array_equal(log.context.tokens, again.context.tokens)
    plan = {"steps": 6, "lr": .003, "weight_decay": .01, "batch": 16, "report_every": 3}
    full, _ = fit_grammar(log, "G2", 12, 32, plan, tmp_path/"full")
    fit_grammar(log, "G2", 12, 32, plan, tmp_path/"resume", interrupt_after=3)
    resumed, item = fit_grammar(log, "G2", 12, 32, plan, tmp_path/"resume")
    assert item["new_updates"] == 3
    assert state_hash(full) == state_hash(resumed)
    np.testing.assert_array_equal(predict_grammar(full, log.context), predict_grammar(resumed, log.context))


def test_historical_colab_pin_preserved():
    root = Path(__file__).resolve().parents[1]
    filename = root/"notebooks/EA006_Predictive_Learning_Colab.ipynb"
    expected = json.loads((root/"results/EAR-002/ea006d/p0.json").read_text())["historical_notebook_sha256"]
    assert sha256(filename.read_bytes()).hexdigest() == expected
