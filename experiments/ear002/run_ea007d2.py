"""EA-007D2 fixed-target tail certificates and independent audit allocations."""

import numpy as np

from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.ea007d_tail_identification import (
    ObservedCells,
    binomial_interval,
    bounded_cvar,
    endpoints,
    finite_strata_envelope,
    fixed_gap,
    orthogonal_scores,
    paired_sharp,
    rank_audits,
    retained_interval,
    sensitivity_box,
    signed_endpoint,
    worst_ratio,
)
from experiments.ear002.ea007d_common import meter, parse, seed, start
from experiments.ear002.run_ea005 import save_npz

CONDITIONS=("mcar","mar","mnar","rare_overlap","relocated_tail","heterogeneous_cost")
ALLOCATION=("tiv","random","low_propensity","stratified","entropy","variance",
            "expected_prediction_loss","boundary","decision_value","influence")
METRIC=("p1_plugin_lo","p1_plugin_hi","orthogonal_lo","orthogonal_hi","outer_lo","outer_hi",
        "p2_plugin_lo","p2_plugin_hi","p2_outer_lo","p2_outer_hi",
        "oracle_nuisance_remainder","misspecified_lo","misspecified_hi")


def mechanism(name):
    group = np.arange(12)
    mass = np.array([.105,.104,.103,.10,.099,.094,.092,.09,.084,.078,.027,.024])
    mass /= mass.sum()
    m = np.array([.12,.19,.27,.33,.39,.45,.55,.66,.73,.85,.19,.79])
    e = np.array([.72,.65,.63,.6,.55,.46,.44,.42,.36,.31,.14,.09])
    if name=="mcar":
        e[:] = .49
    if name=="rare_overlap":
        e[-4:] = [.14,.06,.03,.018]
    log_odds = np.log(m/(1-m))
    log_ratio = np.where(group%3==0,-.9,.9)*np.log(3)
    ratio = np.exp(log_ratio) if name not in ("mcar","mar") else np.ones(len(m))
    odds = np.exp(log_odds)*ratio
    h = odds/(1+odds)
    f0 = m+(group%3-1)*.12
    f0[-2:] = [.94,.045]
    f1 = m+(group%3-1)*.10
    f1[-2:] = [.57,.42]
    if name=="relocated_tail":
        f0[[0,3,10,11]] = [.91,.96,.40,.81]
        f1[[0,3,10,11]] = [.62,.60,.24,.86]
    costs = np.where(group%3==0,2.,np.where(group%3==1,1.5,1.)) if name=="heterogeneous_cost" else np.ones(len(m))
    assert worst_ratio(m,h).max()<=3.+1e-10
    return mass,e,m,h,f0,f1,costs


def sample_table(rng,mass,e,p,hidden,n,folds):
    groups = len(mass)
    counts = (mass*(n-groups)).astype(int)+1
    counts[np.argmax(counts)] += n-counts.sum()
    family = np.floor_divide(counts,folds)[None,:]+(np.arange(folds)[:,None]<counts%folds)
    seen = rng.binomial(family,e)
    pos = rng.binomial(seen,p)
    unknown = rng.binomial(family-seen,hidden)
    return ObservedCells(family,seen,pos),unknown


def allocation(total,secret,e,p,f,costs,mass,gamma,alpha,cut,budgets,rng):
    available=total.size-total.verified
    order=rank_audits(mass,available,e,p,f,costs,gamma,alpha,cut,int(rng.integers(2**31)))
    fixed_width = fixed_gap(mass,sensitivity_box(e,p,gamma),f,alpha,cut)
    plug_initial = endpoints(mass,sensitivity_box(e,p,gamma),f,alpha)
    hidden = []
    for count,positives in zip(available,secret,strict=True):
        hidden.append(np.r_[np.zeros(count-positives,dtype=np.int8),np.ones(positives,dtype=np.int8)][rng.permutation(count)])
    out=np.empty((len(ALLOCATION),len(budgets),7))
    for j,name in enumerate(ALLOCATION):
        groups=order[name]
        coin=costs[groups].cumsum()
        for i,b in enumerate(budgets):
            prefix=groups[:np.searchsorted(coin,b,side="right")]
            query=np.bincount(prefix,minlength=len(e))
            positives=np.array([y[:num].sum() for y,num in zip(hidden,query,strict=True)])
            revealed_weight = (1-e)/np.maximum(available,1)
            resulting,box,clipped = retained_interval(mass,e,p,gamma,query*revealed_weight,
                                                       positives*revealed_weight,f,alpha)
            fixed_after=fixed_gap(mass,box,f,alpha,cut)
            out[j,i] = (len(prefix),costs@query,fixed_width-fixed_after,
                        np.ptp(plug_initial)-np.ptp(resulting),resulting[0],resulting[1],clipped)
    return out


def analytical(seed_value):
    p=np.array([1/3])
    box=sensitivity_box([.5],p,2.)
    result=endpoints(np.array([1.]),box,np.array([.2]),.5)
    # Appendix C strictly distinguishes a fixed threshold from reoptimization.
    b=np.array([[11/24,13/24]])
    rng=np.random.default_rng(seed_value)
    a=np.array([.071,.26,.83])
    c=np.array([.39,.32,.63])
    mass=np.array([.2,.35,.45])
    shared=np.array([[.03,.48],[.20,.62],[.37,.92]])
    paired=paired_sharp(mass,shared,a,c,.82)
    ea,eb=(endpoints(mass,shared,f,.82) for f in (a,c))
    pairs=[bounded_cvar(mass,q,a,.82)-bounded_cvar(mass,q,c,.82)
           for q in rng.uniform(shared[:,0],shared[:,1],size=(1000,3))]
    # Tiny matched-cost problem with one allowable audited cell. The objective uses the known
    # revealed conditional mean in this population reference.
    f=np.array([.05,.22,.69])
    m=np.array([.23,.39,.49])
    e=np.array([.51,.62,.11])
    initial=sensitivity_box(e,m,3.)
    base=endpoints(mass,initial,f,.88)
    base_width=fixed_gap(mass,initial,f,.88,.25)
    by_cell=[]
    for cell in range(len(e)):
        audited=np.eye(len(e))[cell]*np.minimum(.04/mass,1-e)
        result_cell,retained,_=retained_interval(mass,e,m,3.,audited,audited*m,f,.88)
        by_cell.append({"cell":cell,"fixed_reduction":base_width-fixed_gap(mass,retained,f,.88,.25),
                        "open_interval_reduction":float(np.ptp(base)-np.ptp(result_cell))})
    return {"published_population_example":{"interval":result.tolist(),"source_expected":[.36,.54]},
            "published_revelation_example":{"fixed_cutoff_gap":fixed_gap([1.],b,np.array([0.]),.75,0.),
                                             "reoptimized_width":float(np.ptp(endpoints([1.],b,np.array([0.]),.75)))},
            "paired_example":{"sharp":paired.tolist(),"marginal_arithmetic":[float(ea[0]-eb[1]),float(ea[1]-eb[0])],
                             "sampled_extrema":[min(pairs),max(pairs)],"sampling_is_not_sharpness_proof":True},
            "one_cell_allocation":by_cell}


def zero_support(n,seed_value):
    rng=np.random.default_rng(seed_value)
    m=np.array([.58,.30,.12])
    outcome=np.array([.20,.42,.91])
    f=np.array([.19,.33,.055])
    box=np.column_stack((outcome,outcome))
    box[2]=[0.,1.]
    related_true=box.copy()
    related_wrong=box.copy()
    related_true[2]=[.86,.96]
    related_wrong[2]=[.35,.49]
    samples=rng.binomial(64,outcome[2],size=n)
    audit_boxes=binomial_interval(samples,64,.05)
    audit_intervals=[]
    for audit_box in audit_boxes:
        bounded=box.copy()
        bounded[2]=audit_box
        audit_intervals.append(endpoints(m,bounded,f,.85))
    return np.array(audit_intervals),{"unrestricted":endpoints(m,box,f,.85).tolist(),
                                    "justified_cross_action":endpoints(m,related_true,f,.85).tolist(),
                                    "wrong_cross_action":endpoints(m,related_wrong,f,.85).tolist(),
                                    "true":bounded_cvar(m,outcome,f,.85),
                                    "controlled_audit_labels":64,"ordinary_support_blocked":0.}


def run(cfg,stage,dest):
    started=start()
    spec=cfg["tail"]
    alpha,cut=spec["alpha"],.30
    n,replications=cfg[stage]["tail_n"],cfg[stage]["tail_repetitions"]
    raw,truths={},{}
    for i,name in enumerate(CONDITIONS):
        mass,e,m,h,f0,f1,cost=mechanism(name)
        generator=np.random.default_rng(seed(cfg,stage,"data","tail",variant=i*37))
        exact,score_rows,audit_rows,known=[],[],[],[]
        for gamma in spec["gammas"]:
            box=sensitivity_box(e,m,gamma)
            exact.append(np.stack([endpoints(mass,box,f,alpha) for f in (f0,f1)]))
        pop=e*m+(1-e)*h
        for _ in range(replications):
            folds,hidden=sample_table(generator,mass,e,m,h,n,spec["folds"])
            total=ObservedCells(folds.size.sum(0),folds.verified.sum(0),folds.positive.sum(0))
            p=(total.positive+.5)/(total.verified+1.)
            prop=(total.verified+.5)/(total.size+1.)
            gamma_rows=[]
            for gamma in spec["gammas"]:
                box=sensitivity_box(prop,p,gamma)
                outer,p_interval,e_interval=finite_strata_envelope(total,gamma)
                effective,phat,ehat=orthogonal_scores(folds,e.min(),mass,f0,gamma)
                nuisance_error=np.sqrt(((phat-m)**2*mass).sum(1)).max()
                propensity_error=np.sqrt(((ehat-e)**2*mass).sum(1)).max()
                oracle=(gamma*(gamma-1)*nuisance_error**2+2*gamma/e.min()*nuisance_error*propensity_error)/(1-alpha)
                wrong,_,_=orthogonal_scores(folds,e.min(),mass,f0,gamma,offset=.13)
                gamma_rows.append(np.r_[endpoints(mass,box,f0,alpha),signed_endpoint(mass,effective,f0,alpha)[0],
                                        endpoints(mass,outer,f0,alpha),endpoints(mass,box,f1,alpha),
                                        endpoints(mass,outer,f1,alpha),oracle,signed_endpoint(mass,wrong,f0,alpha)[0]])
            score_rows.append(gamma_rows)
            audit_rows.append(allocation(total,hidden.sum(0),prop,p,f0,cost,mass,3.,alpha,cut,
                                         spec["audit_labels"],generator))
            known.append(np.stack((total.size,total.verified,total.positive,p_interval[:,0],e_interval[:,0])))
        raw[name+"_statistics"]=np.asarray(score_rows)
        raw[name+"_audits"]=np.asarray(audit_rows)
        raw[name+"_observed"]=np.asarray(known)
        truths[name]={"mass":mass.tolist(),"propensity":e.tolist(),"selected_H":m.tolist(),"hidden_H":h.tolist(),
                      "implied_gamma":float(worst_ratio(m,h).max()),"fA":f0.tolist(),"fB":f1.tolist(),
                      "identified_intervals":np.asarray(exact).tolist(),"mean_brier":[float(mass@((1-pop)*f**2+pop*(1-f)**2))
                                                                                     for f in (f0,f1)],
                      "population_cvar":[bounded_cvar(mass,pop,f,alpha) for f in (f0,f1)]}
    zero,reference=zero_support(replications,seed(cfg,stage,"evaluation","tail",variant=83))
    raw["zero_support_controlled_intervals"]=zero
    save_npz(dest/"paired.npz",**raw)
    report={"alpha":alpha,"cutoff":cut,"gamma":spec["gammas"],"n":n,"replications":replications,"truths":truths,
            "support_failure":reference,"reproduction_reference":analytical(seed(cfg,stage,"nuisance","tail")),
            "metric_order":METRIC,"allocation_order":ALLOCATION,"audit_budgets":spec["audit_labels"]}
    atomic_write_json(dest/"references.json",report)
    meter(dest,started)
    print(stage,"D2",replications,"independent pools per condition",flush=True)


if __name__=="__main__":
    cfg,stage,out,_=parse("tail",__doc__)
    run(cfg,stage,out)
