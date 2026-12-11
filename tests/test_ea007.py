"""Test finite decision geometry, identification, and admissible investigation."""

import numpy as np
import pytest
from experiments.ear002.ea006d_shared import config
from experiments.ear002.ea007_shared import CONFIG, OFFSETS, seed

from epistemic.ear002.ea007_decision_geometry import (
    DecisionSpec,
    analytical_cases,
    apply_correction,
    choose,
    constrained_projection,
    correction,
    decision_cell,
    evaluate,
    two_action_distance,
)
from epistemic.ear002.ea007_decision_learning import DEFAULT, panel


def test_decision_constraints_ties_and_signed_utility():
    q = np.array([[[.25,0,0],[.25,.15,0],[.70,.21,0]]])
    spec = DecisionSpec(0.,0.,.20)
    assert choose(q,spec).item() == 0
    assert choose(q,DecisionSpec(0.,0.)).item() == 2
    assert decision_cell(q[0],0,spec)["ranking_slack"].tolist() == [0.]
    case = evaluate(q,[2],spec)
    assert case["unsafe"].item()
    assert case["regret"].item() == pytest.approx(.15)
    assert two_action_distance(.72,.201,.25,.20) == pytest.approx(.001)
    assert two_action_distance(.20,.24,.25,.20,scales=(1,.5)) == pytest.approx(np.hypot(.05,.08))


def test_recovery_preserves_registered_wrong_decision():
    q = np.array([[.25,0,0],[.70,.204,0]])
    estimate = q.copy()
    estimate[1,1] = .196
    spec = DecisionSpec(0.,0.,.20)
    out = constrained_projection(q,estimate,spec)
    assert choose(out,spec) == 1 and choose(q,spec) == 0
    assert out[1,1] == pytest.approx(.20)
    assert constrained_projection(q,estimate,spec,(1,.204)) is None
    rows = panel(51,48,4)
    base = rows.truth.copy()
    baseline = base.copy()
    baseline[:,1:,1] *= .8
    scalar = DecisionSpec(.9)
    param, diag = correction(base,baseline,scalar)
    assert diag["decisions_preserved"] == 48
    recovered = apply_correction(baseline,param)
    assert np.square(recovered-base).mean() <= np.square(baseline-base).mean()+1e-8
    np.testing.assert_array_equal(recovered[:,0], np.tile(DEFAULT,(48,1)))


def test_case_reversal_and_credit_for_the_correct_measurand():
    out = analytical_cases()
    assert out["changed_objective"]["alternate_choices"] == [2,1]
    assert out["correct_utility_wrong_feasibility"]["regret"] > 0
    case = out["lower_average_error_worse_decision"]
    assert case["squared_error"][1] < case["squared_error"][0]
    assert case["regrets"][1] > case["regrets"][0]


def test_stage_seed_lanes_are_separate_and_reconstruct_public_context():
    cfg = config(CONFIG)
    seeds = [seed(cfg,stage,kind,study,pair)
             for stage in ("development","prospective") for kind in cfg["seeds"][stage]
             for study in OFFSETS for pair in range(cfg[stage]["pairs"])]
    assert len(seeds) == len(set(seeds))
    a,b = (panel(482,90,1,shifted=shift) for shift in (False,True))
    np.testing.assert_array_equal(a.public,b.public)
    assert (b.truth[...,1] > a.truth[...,1]).any()
    rerun = panel(482,90,1)
    np.testing.assert_array_equal(rerun.labels,a.labels)
