"""EA-007D4 group-held-out human annotation prediction and finite-pool evaluation."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.ea007d_external import (
    JUDGES,
    METHODS,
    design,
    fit_all,
    load,
    logistic,
    prefixes,
    splits,
    tail,
)
from experiments.ear002.ea007d_common import meter, parse, seed, start
from experiments.ear002.run_ea005 import save_npz

CENSOR=("mcar","context","outcome","rare","zero_support")
AGGREGATE=("uniform","active","uniform_powered","active_powered")


def tune(judges,group,shape,labels,part,cfg):
    _,_,basic,_=design(judges,group,shape)
    options=(.008,.022,.055,.12,.24)
    rows={str(p):[] for p in options}
    tr,dv,_=part["behavior"]
    for j in range(cfg["development"]["pairs"]):
        rng=np.random.default_rng(seed(cfg,"development","calibration","external",j,19))
        train=rng.choice(tr,size=round(len(tr)*.10),replace=False)
        for penalty in options:
            value=logistic(basic[train],labels[train],basic[dv],penalty)
            rows[str(penalty)].append(float(np.mean(np.square(value-labels[dv]))))
    selected=min(options,key=lambda x:np.mean(rows[str(x)]))
    return selected,rows


def select(job):
    pair,cfg,stage,out,judge,groups,shape,y,divisions,penalty=job
    clk=start()
    if all((out/f"pair-{pair}.{suffix}").exists() for suffix in ("json","npz")):
        return pair
    outputs={}
    counts={}
    for j,(name,(train,dev,test)) in enumerate(divisions.items()):
        target=dev if stage=="development" else test
        rng=np.random.default_rng(seed(cfg,stage,"train","external",pair,31*j))
        ordered=rng.permutation(train)
        raw=[]
        counts[name] = []
        for budget_number,budget in enumerate(cfg["external"]["budgets"]):
            revealed=np.sort(ordered[:max(1,round(budget*len(train)))])
            disclosed=y[revealed].copy()
            raw.append(fit_all(judge,groups,shape,train,target,revealed,disclosed,penalty,rng))
            counts[name].append(len(disclosed))
            outputs[f"{name}_reveal_{budget_number}"]=revealed
        outputs[name]=np.stack(raw)
    save_npz(out/f"pair-{pair}.npz",**outputs)
    from experiments.ear002.run_ea005c import metadata
    atomic_write_json(out/f"pair-{pair}.json",{"pair":pair,"disclosed_label_counts":counts,
                                            "resources":metadata(*clk)})
    return pair


def frame_interval(p,y,observed,alpha):
    true=(p-y)**2
    l0,l1=p*p,(1-p)**2
    low=np.where(observed,true,np.minimum(l0,l1))
    high=np.where(observed,true,np.maximum(l0,l1))
    return np.array([tail(low,alpha),tail(high,alpha)])


def limited_trials(outputs,test,y,prompt,cfg,stage):
    budget_ind=cfg["external"]["budgets"].index(.10)
    p=outputs["behavior"][budget_ind,METHODS.index("ridge")]
    label=y[test]
    losses=(p-label)**2
    surrogate=p*(1-p)
    cams=prompt[test]
    rounds=cfg[stage]["tail_repetitions"]
    n=len(test)
    rng=np.random.default_rng(seed(cfg,stage,"evaluation","external",variant=83))
    select_rng=np.random.default_rng(seed(cfg,stage,"nuisance","external",variant=111))
    alpha=cfg["tail"]["alpha"]
    exposed={}
    exogenous={"mcar":np.full(n,.45),"context":.22+.52*p,
                "outcome":np.where(label==1,.21,.40),
                "rare":np.where(p<.24,.037,.47),
                "zero_support":np.where(cams%5==0,0.,.49)}
    for name in CENSOR:
        g=exogenous[name]
        rows=[]
        for _ in range(rounds):
            mask=rng.random(n)<g
            base=frame_interval(p,label,mask,alpha)
            hidden=np.flatnonzero(~mask)
            priority=abs(np.maximum((1-p[hidden])**2-.30,0.)-np.maximum(p[hidden]**2-.30,0.))
            shuffled=select_rng.permutation(len(hidden))
            choice=(hidden[shuffled[:64]],hidden[shuffled[np.argsort(-priority[shuffled],kind="stable")[:64]]])
            estimates=[]
            for audit in choice:
                observed=mask.copy()
                observed[audit]=True
                estimates.append(frame_interval(p,label,observed,alpha))
            empirical=tail(losses[mask],alpha) if mask.any() else np.nan
            rows.append(np.r_[base,*estimates,empirical,mask.sum()])
        exposed[name]=np.stack(rows)
    aggregate=[]
    for _ in range(rounds):
        estimates=[prefixes(losses,surrogate,select_rng,min(96,n-1),method) for method in AGGREGATE]
        aggregate.append(estimates)
    return exposed,np.asarray(aggregate),{"mean_brier":float(losses.mean()),"full_finite_pool_tail_brier":tail(losses,alpha),
                                          "artificial_only":True,"fixed_predictor":"behavior ridge at 10% labels, fit 0",
                                          "aggregate_methods":AGGREGATE}


def run(cfg,stage,out,dataset):
    clk=start()
    judge,groups,shape,prompt,y,card=load(dataset,cfg["external"]["sha256"],cfg["external"]["label_threshold"])
    division=splits(prompt,groups,seed(cfg,"prospective","calibration","external"))
    if stage=="development":
        penalty,options=tune(judge,groups,shape,y,division,cfg)
    else:
        penalty=cfg["external"]["ridge_penalty"]
        options=None
    # Development fits have no access to prospective labels or scoring outcomes.
    jobs=[(j,cfg,stage,out,judge,groups,shape,y,division,penalty) for j in range(cfg[stage]["pairs"])]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for pair in pool.map(select,jobs):
            print(stage,"D4 fit",pair+1,flush=True)
    data={}
    for name,(tr,dev,test) in division.items():
        selected=dev if stage=="development" else test
        data[f"{name}_train"]=tr
        data[f"{name}_eval"]=selected
        data[f"{name}_prompt_cluster"]=prompt[selected]
        data[f"{name}_group"]=groups[selected]
    save_npz(out/"fixed_split.npz",**data)
    test=division["behavior"][1 if stage=="development" else 2]
    with np.load(out/"pair-0.npz",allow_pickle=False) as pair0:
        raw,aggregate,target=limited_trials(pair0,test,y,prompt,cfg,stage)
    save_npz(out/"censoring_and_aggregate.npz",**raw,aggregate=aggregate)
    atomic_write_json(out/"design.json",{"dataset_audit":card,"ridge_penalty":penalty,"development_tuning":options,
                      "reference_target":target,"methods":METHODS,"judges":JUDGES,
                      "budgets":cfg["external"]["budgets"],"split_seed":seed(cfg,"prospective","calibration","external")})
    meter(out,clk)


if __name__=="__main__":
    cfg,stage,out,args=parse("external",__doc__,external=True)
    run(cfg,stage,out,args.dataset)
