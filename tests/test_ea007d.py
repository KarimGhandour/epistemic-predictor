"""Scientific and chronological contracts for EA-007D."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from experiments.ear002.analyze_ea007d import grouped, mix_calibrated, rank_reference
from experiments.ear002.ea006d_shared import config
from experiments.ear002.ea007d_common import CONFIG, OFFSETS, seed
from experiments.ear002.reconstruct_ea007d import investigate
from experiments.ear002.run_ea007d3 import drift_schedules

from epistemic.ear002.ea007d_external import load, prefixes, splits, tail
from epistemic.ear002.ea007d_operational import (
    acquire,
    codes_to_outcome,
    joint_emission,
    law_bank,
    observe,
)
from epistemic.ear002.ea007d_robust_investigation import (
    Planning,
    budget,
    expected,
    fixture,
    policies,
    rival_posterior,
    stagewise_counterexample,
)
from epistemic.ear002.ea007d_tail_identification import (
    ObservedCells,
    bounded_cvar,
    endpoints,
    finite_strata_envelope,
    fixed_gap,
    odds_box,
    orthogonal_scores,
    paired_sharp,
    retained_interval,
    sensitivity_box,
    signed_endpoint,
)

OPTIONS=config(CONFIG)["investigation"]


def test_rival_measurement_and_equivalent_observational_laws():
    low,high=rival_posterior(.22,.86)
    assert low<.16<high
    source=fixture("K7")
    investigator=Planning(source.declared,OPTIONS)
    for action in investigator.available(()):
        children,mass=investigator.children((),action)
        np.testing.assert_allclose(mass[:,0],mass[:,1])
        for h in children:
            for follow in investigator.available(h):
                _,conditional=investigator.children(h,follow)
                np.testing.assert_allclose(conditional[:,0],conditional[:,1])


def test_persistent_full_enumeration_and_rectangular_recursion():
    source=fixture("K6")
    investigator=Planning(source.declared,OPTIONS,deferred=source.deferred)
    scores,trees=investigator.enumerated((),"upper")
    for j in (0,10,len(trees)-1):
        expected_by_law=[expected(investigator,law,trees[j],"upper")[0] for law in source.declared]
        np.testing.assert_allclose(expected_by_law,scores[j])
    alt=[investigator.score_rectangular((),t,"upper") for t in trees]
    assert investigator.rectangular((),"upper")[0]==pytest.approx(max(alt))
    assert max(alt)<=scores.min(1).max()+1e-12
    witness=stagewise_counterexample()
    assert witness["persistent"]>witness["safe_alternative"]>witness["stagewise"]


def test_calibration_stopping_support_and_computation_are_distinct():
    source=fixture("K3")
    investigator=Planning(source.declared,OPTIONS)
    group,_=policies(investigator,source.actual)
    assert group["bayes"][1][0]=="calibrate"
    assert group["maximin"][1]==()
    path=(("calibrate",1),)
    assert budget(path,OPTIONS["budget"])[1]==0
    assert [m.name for m,v in zip(source.declared,investigator.active_models(path),strict=True) if v]==["negative"]
    mixed=fixture("K10")
    other=Planning(mixed.declared,OPTIONS,deferred=1,approximate=True)
    np.testing.assert_array_equal(other.belief(()),other.belief((("think",0),)))
    np.testing.assert_array_equal(other.belief(()),other.belief((("expand",0),)))
    assert other.active_models((("expand",0),)).sum()>other.active_models(()).sum()


def test_hidden_tails_published_examples_and_positive_overlap():
    box=sensitivity_box([.5],[1/3],2.)
    np.testing.assert_allclose(endpoints([1.],box,[.2],.5),[.36,.54])
    interval=np.array([[11/24,13/24]])
    assert fixed_gap(np.ones(1),interval,np.zeros(1),.75,0.)==pytest.approx(1/3)
    np.testing.assert_allclose(endpoints([1.],interval,[0.],.75),[1.,1.])
    with pytest.raises(ValueError,match="overlap"):
        sensitivity_box([0.],[.2],2.)


def test_orthogonal_hinge_and_compatible_revelation():
    mass=np.array([.5,.5])
    f=np.array([.11,.70])
    e=np.array([.5,.50])
    m=np.array([.3,.6])
    fold=ObservedCells(np.full((4,2),100),np.full((4,2),50),np.tile([15,30],(4,1)))
    estimate,_,_=orthogonal_scores(fold,.4,mass,f,1.)
    truth=bounded_cvar(mass,m,f,.80)
    np.testing.assert_allclose(signed_endpoint(mass,estimate,f,.80)[0],[truth,truth])
    cp,_,_=finite_strata_envelope(ObservedCells(np.array([400]*2),np.array([200]*2),np.array([60,120])),2.)
    box=sensitivity_box(e,m,2.)
    assert np.all(cp[:,0]<box[:,0]) and np.all(cp[:,1]>box[:,1])
    before=fixed_gap(mass,box,f,.80,.12)
    after,remainder,clipped=retained_interval(mass,e,m,2.,np.array([.1,0.]),np.array([.03,0.]),f,.80)
    width=fixed_gap(mass,remainder,f,.80,.12)
    assert before>width and after[0]<=after[1] and clipped==0
    np.testing.assert_allclose(remainder[1],(e*m)[1]+(1-e[1])*odds_box(m,2.)[1])


def test_paired_identification_uses_shared_probabilities():
    mass=np.array([.4,.6])
    f=np.array([.21,.72])
    box=np.array([[.12,.49],[.54,.85]])
    np.testing.assert_allclose(paired_sharp(mass,box,f,f,.83),[0.,0.],atol=1e-9)


def test_operational_probe_codes_and_law_reference_isolation():
    from epistemic.ear002.ea007d_operational import METHODS

    n=18
    q=np.linspace(.04,.42,n)
    rates=np.repeat(np.array([[[.12,.25],[.88,.65]]]),n,axis=0)
    public=observe(q,np.stack(law_bank(rates),axis=1))
    true=observe(q,joint_emission(rates)[:,None])
    shifted=observe(q,joint_emission(1-rates)[:,None])
    estimate=(q,np.full(n,.68),np.tile([.04,.25],(n,1)),q+.04)
    bits=np.tile([0,1],(n,1))
    cost=np.array([0,.011,.015,.026])
    args=(estimate,bits,np.zeros(n,dtype=int),np.array([.7,.1,.1,.1]),.23,cost,.01,np.zeros(n,dtype=int),.75)
    a=acquire(*args,(*public,*true))
    b=acquire(*args,(*public,*shifted))
    np.testing.assert_array_equal(a[:-1],b[:-1])
    stop=a[METHODS.index("no_probe")]
    result=codes_to_outcome(stop,np.ones((n,6)),cost,.01)
    assert result[:,6].sum()==0 and result[:,11].sum()==0
    assert np.all(result[:,0]==stop%2)


def test_drift_schedule_has_no_future_mask_or_labels():
    a=np.full(216,.88)
    b=a.copy()
    b[120:]=.18
    x,y=(drift_schedules(v,np.random.default_rng(2),.01) for v in (a,b))
    for key in x:
        np.testing.assert_array_equal(x[key][0][:120],y[key][0][:120])
        for sequence in (x[key],y[key]):
            assert sum(v["verified_signal"] in (0,1) for v in sequence[2])==pytest.approx(sequence[1].sum()/.01)


def test_group_splits_hash_before_sampling_and_seed_isolation(tmp_path):
    p=tmp_path/"fake.csv"
    p.write_text("could be any contents")
    with pytest.raises(ValueError,match="pinned"):
        load(p,sha256(b"different").hexdigest(),.75)
    prompt=np.repeat(np.arange(100),8)
    meta=np.column_stack((np.arange(len(prompt))%4,np.arange(len(prompt))%5))
    for tr,dv,ts in splits(prompt,meta,3).values():
        assert not np.intersect1d(prompt[tr],prompt[np.r_[dv,ts]]).size
    cfg=config(CONFIG)
    lanes=[seed(cfg,t,k,s,p) for t in ("development","prospective") for k in cfg["seeds"][t]
           for s in OFFSETS for p in range(cfg[t]["pairs"])]
    assert len(lanes)==len(set(lanes))


def test_aggregate_fixed_predictions_and_signed_residual_estimates():
    y=np.array([.10,.24,.80,.01,.42,.27])
    guessed=np.array([.11,.20,.77,.05,.43,.28])
    assert tail(y,.50)==pytest.approx(np.sort(y)[-3:].mean())
    for method in ("uniform","active","uniform_powered","active_powered"):
        rng=np.random.default_rng(51)
        trials=np.array([prefixes(y,guessed,rng,4,method)[-1] for _ in range(1800)])
        assert trials.mean()==pytest.approx(y.mean(),abs=.018)


def test_operating_point_mixture_and_prompt_weights():
    values=np.array([[.19,.04],[.31,.08],[.42,.18]])
    frozen={'lower_index':0,'upper_index':1,'upper_probability':.75}
    np.testing.assert_allclose(mix_calibrated(values,frozen),[.28,.07])
    cluster=np.array([8,8,9,14,14,14])
    matrix=np.array([[0,2,9,1,1,4],[1,3,0,0,0,0]])
    np.testing.assert_allclose(grouped(matrix,cluster),[[1,9,2],[2,0,0]])


def test_unknown_correlated_measurement_rank_and_class_swap():
    reference=rank_reference()
    independent=reference['three_independent_binary_reads']
    paired=reference['first_two_reads_factor_as_joint_block']
    assert independent['local_rank']==independent['free_parameters']==7
    assert paired['local_rank']==7<paired['free_parameters']
    assert reference['one_uninformative_binary_read']['local_rank']<7
    assert max(d['class_swap_difference'] for d in (independent,paired))<1e-12


def test_archived_chronology_and_exposure_reconstruct():
    base=Path('results/EAR-002/ea007d/prospective/investigation')
    contract=investigate(base,OPTIONS)
    assert contract['paired_path_mappings_checked']==11*13*4096
    assert 0<contract['distinct_ordered_paths']<contract['paired_path_mappings_checked']
