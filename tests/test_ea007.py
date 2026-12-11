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


def test_equivalence_and_elementary_tail_bounds():
    from epistemic.ear002.ea007_identification import (
        analytical,
        binary_cvar,
        missing_bounds,
        severity_cvar,
    )

    exact = analytical()
    blind = exact["equivalence"]["same_under_every_admissible_probe"]
    informative = exact["equivalence"]["specifically_measurable"]
    assert blind["after_acquisition"]["minimum_binary_error"] == pytest.approx(.5)
    assert informative["after_acquisition"]["minimum_binary_error"] < .5
    assert informative["after_acquisition"]["minimum_binary_error"] == pytest.approx(
        informative["after_acquisition"]["enum_binary_error"])
    np.testing.assert_allclose(missing_bounds(10,2,5),[.2,.5])
    np.testing.assert_allclose(binary_cvar([.05,.27],.8),[.25,1.])
    assert severity_cvar([0,1,4],[.70,.20,.10],.80) == pytest.approx(2.5)
    assert exact["detector_law"]["classification"] == "ambiguous"
    assert exact["distinct_measurands"]["H_decision_disagreement_using_exact_Y"] > 0.


def test_positivity_and_measurement_have_distinct_information():
    from epistemic.ear002.ea007_identification import population_targets, positivity_estimates

    group = np.array([[0,1,0,1,2,2]])
    h = np.array([[0,1,1,0,0,1]])
    visible = group != 1
    info = positivity_estimates(group,h,visible,np.array([1.,0.,1.]))
    assert "ipw" not in info and "dr" not in info
    hidden_flipped = h.copy()
    hidden_flipped[~visible] = 1-h[~visible]
    for key in info:
        np.testing.assert_array_equal(info[key],positivity_estimates(group,hidden_flipped,visible,np.array([1.,0.,1.]))[key])
    values = population_targets()
    assert values["deployed_including_zero_risk_defaults"] < values["executed_conditional"] < values["reference_proposal"]


def test_monitor_pushforward_is_equal_for_the_entire_blind_process():
    from experiments.ear002.run_ea007b import monitor_scores

    z = np.random.default_rng(10).standard_normal((30,9,3))
    shift = z.copy()
    shift[...,1] *= 1.9
    original, changed = monitor_scores(z),monitor_scores(shift)
    np.testing.assert_array_equal(original[...,0],changed[...,0])
    np.testing.assert_array_equal(original[...,3],changed[...,3])
    assert not np.array_equal(original[...,1],changed[...,1])


def test_investigation_exact_recurrence_and_stop():
    from epistemic.ear002.ea007_investigation import references

    opts = config(CONFIG)["investigation"]
    out = references(opts)
    route = out["recurrent_needed"]
    assert max(route["one_step"].values()) < 0.
    assert route["best_adaptive"][0] == pytest.approx(.2224999725)
    assert route["best_adaptive"][1] == "hint" and route["best_fixed"] == ()
    assert out["adequate"]["best_adaptive"][1] == "STOP"
    assert out["uninformative"]["best_adaptive"][1] == "STOP"
    assert out["uninformative"]["full_information_gain"]["nuisance"] > .6
    for result in out.values():
        var = result["variance"]
        assert var["predictive_variance"] == pytest.approx(
            var["aleatoric"]+var["within_model_parameter"]+var["between_model"])


def test_investigation_preserves_timing_and_spends_correctly():
    from epistemic.ear002.ea007_investigation import Investigator, law_pair

    opts = config(CONFIG)["investigation"]
    compute = Investigator(law_pair("incomplete_compute")[0],opts)
    initial = compute.start()
    with pytest.raises(ValueError,match="cannot produce factual evidence"):
        compute.next(initial,"think",1)
    thought = compute.next(initial,"think")
    assert initial.history == thought.history
    np.testing.assert_array_equal(compute.posterior(initial),compute.posterior(thought))
    assert compute.forecast(initial) != compute.forecast(thought)
    assert "think" not in compute.feasible(compute.start(exact=True))
    assert thought.remaining[-1] == initial.remaining[-1]-1
    calibration = Investigator(law_pair("calibration")[0],opts)
    first = calibration.start()
    second = calibration.next(first,"calibrate",0)
    assert second.remaining[3] == first.remaining[3]-1
    assert second.history == (("calibrate",0),)
    third = calibration.next(second,"detector",0)
    assert calibration.feasible(third) == ()
    expansion = Investigator(law_pair("expandable")[0],opts)
    a = expansion.start()
    b = expansion.next(a,"expand")
    assert a.history == b.history
    np.testing.assert_array_equal(expansion.posterior(a),expansion.posterior(b))
    assert (expansion.selected_model_weights(b)>0).sum() > (expansion.selected_model_weights(a)>0).sum()


def test_investigation_policy_cannot_distinguish_retained_hidden_regimes():
    from experiments.ear002.run_ea007c import trajectory

    from epistemic.ear002.ea007_investigation import PROCEDURES, Investigator, law_pair

    opts = config(CONFIG)["investigation"]
    declared,actual = law_pair("recurrent_needed")
    other,wrong = law_pair("wrong_dependence")
    x,y = Investigator(declared,opts),Investigator(other,opts)
    assert x.describe(x.start()) == y.describe(y.start())
    assert x.plan(x.start()) == y.plan(y.start())
    u = dict.fromkeys((*PROCEDURES,"S","H","Y"),.5)
    _,a = trajectory(x,"recurrent",actual,0,u,np.random.default_rng(1),True)
    _,b = trajectory(y,"recurrent",wrong,0,u,np.random.default_rng(1),True)
    assert a["initial"] == b["initial"]
    assert a["observations"][0] == b["observations"][0]
    assert a["observations"][1]["procedure"] == b["observations"][1]["procedure"]
    assert a["decision"] != b["decision"]
    for log in (a,b):
        assert log["terminal_procedure"] == "STOP"
        assert all("true_active_H" not in step["before"] for step in log["observations"])


def test_transfer_never_uses_an_unrequested_measurement():
    from experiments.ear002.run_ea007_transfer import disclose, panel, probe_posterior

    q = np.array([.18,.39])
    rates = np.broadcast_to([[.25,.35],[.75,.80]],(2,2,2))
    p, result = probe_posterior(q,rates)
    np.testing.assert_allclose((p*result[...,1]+(1-p)*result[...,0]),np.broadcast_to(q[:,None],(2,2)))
    a = np.array([[0,1],[1,0]])
    b = np.array([[0,0],[0,1]])
    for x, y in zip(disclose(q,np.array([0,-1]),result,a),disclose(q,np.array([0,-1]),result,b),strict=True):
        np.testing.assert_array_equal(x,y)
    main = panel(96,200,"main")
    drift = panel(96,200,"sensor_reliability")
    np.testing.assert_array_equal(main[0].context.features,drift[0].context.features)
    np.testing.assert_array_equal(main[1].outcomes,drift[1].outcomes)
    assert not np.array_equal(main[2],drift[2])
