"""EA-007D1 exact contingent policies and paired audited evaluations."""

import numpy as np

from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.ea007d_robust_investigation import (
    CASES,
    COST,
    METHODS,
    STOP,
    Planning,
    budget,
    expected,
    fixture,
    policies,
    rival_posterior,
    stagewise_counterexample,
    static_tree,
)
from experiments.ear002.ea007d_common import meter, parse, seed, start
from experiments.ear002.run_ea005 import save_npz


def state(planner,h,mode):
    active = planner.active_models(h)
    qs = planner.q_by_model(h)
    return {"compatible_declared_models":[m.name for j,m in enumerate(planner.models) if active[j]],
            "threshold":planner.opts["eta"],"risk_by_model":qs[active].tolist(),
            "downstream_decisions":np.unique(planner.approve(qs[active])).astype(int).tolist(),
            "model_weights":planner.weights(h)[active].tolist(),"reported_risk":planner.report(h,mode),
            "available":planner.available(h),"budget":budget(h,planner.opts["budget"])}


def apply(planner,actual,tree,mode,worlds,uniform,operational,roots=None):
    """Record each distinct public path and a leaf identifier for every trial."""
    n = len(worlds)
    rows = np.zeros((n,7),dtype=np.float32)
    leaf_index = np.zeros(n,dtype=np.int16)
    ledger = []
    procedure_idx = {k:j for j,k in enumerate(COST)}

    def walk(plan,h,indices,cost,trace):
        if len(indices)==0:
            return
        if plan==STOP:
            q = actual.risk[worlds[indices]]
            score = planner.report(h,mode)
            acted = int(planner.approve(score))
            H = q*acted
            net = np.where(acted,planner.opts["success"]-planner.opts["penalty"]*q,planner.opts["fallback"])-cost
            measured = (operational[indices]<q)*acted
            rows[indices] = np.stack((net,H,measured,np.full(len(q),acted),np.full(len(q),cost),
                                      np.full(len(q),len(h)),np.full(len(q),sum(k=="calibrate" for k,_ in h))),axis=-1)
            leaf_index[indices] = len(ledger)
            ledger.append({"initial":state(planner,(),mode),"updates":trace,"stop":state(planner,h,mode),
                           "executed":acted,"cost":cost,"mode":mode})
            return
        action,paths = plan
        kernel = actual.kernels.get(action,np.ones((len(actual.risk),1)))
        emissions = kernel[worlds[indices]].cumsum(1)
        signal = (uniform[indices,len(h),procedure_idx[action],None]>=emissions).sum(1).clip(max=len(paths)-1)
        for j,path in enumerate(paths):
            new = (*h,(action,j))
            step = {"action":action,"permitted":action in planner.available(h),
                    "value":j if action not in ("think","expand") else None,
                    "cost":planner.costs[action],"before":state(planner,h,mode),"after":state(planner,new,mode)}
            walk(path,new,indices[signal==j],cost+planner.costs[action],[*trace,step])

    if roots is None:
        walk(tree,(),np.arange(n),0.,[])
    else:
        plans,indices = roots
        for j,p in enumerate(plans):
            walk(p,(),np.flatnonzero(indices==j),0.,[])
    return rows,leaf_index,ledger


def analytical(opts):
    q = {str(p):rival_posterior(p,.86).tolist() for p in (.015,.22,.68)}
    items = {"binary_latent_rival":q,"decision_threshold":opts["eta"],
             "persistent_versus_stagewise":stagewise_counterexample()}
    phase = []
    for prior in np.linspace(.03,.92,28):
        source = fixture("K3")
        for horizon in (1,2):
            options = opts | {"budget":[horizon,1,1],"model_prior":[prior,(1-prior)*.8,(1-prior)*.2]}
            planner = Planning(source.declared,options)
            available = policies(planner,source.actual)[0]
            phase.append({"nominal_prior":float(prior),"horizon":horizon,
                          **{m:dict(first=available[m][1][0] if available[m][1] else "STOP",
                                    true_negative_value=float(expected(*available[m][:1],source.actual,*available[m][1:])[0]))
                             for m in ("bayes","maximin","nominal_recurrent")}})
    items["prior_phase"] = phase
    return items


def run(cfg,stage,dest):
    clk = start()
    n = cfg[stage]["cases"]
    options = cfg["investigation"]
    raw,report,paths = {},{},{}
    for k,case in enumerate(CASES):
        f = fixture(case)
        planner = Planning(f.declared,options,deferred=f.deferred,approximate=f.approximate)
        plans,reference = policies(planner,f.actual)
        rng = np.random.default_rng(seed(cfg,stage,"evaluation","investigation",variant=k*31))
        worlds = rng.choice(len(f.actual.risk),n,p=f.actual.prior)
        uniform = rng.random((n,options["budget"][0],len(COST)))
        labels = rng.random(n)
        random_plans = (STOP,*(static_tree(planner,(),(a,)) for a in planner.available(())))
        choices = rng.integers(len(random_plans),size=n)
        table,indices,histories,exact = [],[],{},{}
        for method in METHODS:
            actor,tree,mode = plans.get(method,(planner,STOP,"nominal"))
            branches = (random_plans,choices) if method=="random" else None
            results,step,ledger = apply(actor,f.actual,tree,mode,worlds,uniform,labels,branches)
            histories[method]=ledger
            indices.append(step)
            table.append(results)
            view = (np.stack([expected(actor,f.actual,p,mode) for p in random_plans]).mean(0)
                    if method=="random" else expected(actor,f.actual,tree,mode))
            exact[method] = {"net":float(view[0]),"H":float(view[1]),"execute":float(view[2]),
                             "cost":float(view[3]),"first":tree[0] if tree else "STOP",
                             "declared_net":[float(expected(actor,law_model,tree,mode)[0]) for law_model in f.declared]}
        raw[case+"_outcomes"]=np.stack(table)
        raw[case+"_path"]=np.stack(indices)
        raw[case+"_evaluator_world"]=worlds.astype(np.uint8)
        report[case]={"exact":exact,"reference":reference,
                      "initial":state(planner,(),"bayes"),"actual_law":f.actual.name}
        paths[case]=histories
    save_npz(dest/"paired.npz",**raw)
    atomic_write_json(dest/"exact.json",{"cases":report,**analytical(options),"metric_order":
                      ["net","H","sampled_H","execute","cost","steps","calibration"],"methods":METHODS})
    atomic_write_json(dest/"path_ledger.json",paths)
    meter(dest,clk)
    print(stage,"D1",n,"episodes per case",flush=True)


if __name__=="__main__":
    config,stage,output,_=parse("investigation",__doc__)
    run(config,stage,output)
