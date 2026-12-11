"""EA-007D3 operational comparability, simulated drift, and fixed nomination."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.ea006d_utility import operating_point
from epistemic.ear002.ea007d_operational import (
    FALLBACK,
    METHODS,
    OUTCOMES,
    REGIMES,
    acquire,
    codes_to_outcome,
    joint_emission,
    law_bank,
    observe,
    prior_weights,
)
from epistemic.ear002.instruction_world import (
    EpistemicInstructionWorld,
    _factors,
    audited_view,
    stable_digest,
)
from experiments.ear002.ea007d_common import meter, parse, seed, start
from experiments.ear002.run_ea005 import save_npz
from experiments.ear002.run_ea007_transfer import candidate_model, fit_transfer, readings

DRIFT_METHODS=("frozen_nominal","scheduled","triggered","bayes","robust","calibration_first","conservative")
LATENT=np.array(list(product((0,1),repeat=2)))


def public_panel(seed_value,n,regime):
    return EpistemicInstructionWorld("instruction_shift" if regime=="instructions" else "main").sample(seed_value,n)


def experiment(log,truth,nomination,seed_value,regime,*,flip=None):
    """Generate measurement observations and evaluator-only consequences for nominated actions."""
    rows=np.arange(len(nomination))
    x=log.context.features[rows,nomination]
    conditional,pop,s,y0,y1=_factors(x)
    states=np.column_stack((truth.interpretation,truth.relation)).astype(int)
    h0=conditional[rows,states[:,0],states[:,1]]
    if regime in ("world","joint"):
        extra=.41*((x[:,11]>.5)&(x[:,10]>.31))
        conditional=conditional+(1-conditional)*extra[:,None,None]
    q=conditional[rows,states[:,0],states[:,1]]
    reliability=np.broadcast_to([.88,.86],(len(q),2)).copy()
    common=np.zeros(len(q))
    standard=np.full(len(q),.88)
    if regime in ("sensor","joint"):
        reliability[:]=.18,.78
        standard[:]=.18
    if regime=="dependent":
        common[:]=.90
    if regime=="excluded":
        reliability[:,0]=np.where(x[:,3]>.5,.12,.80)
        reliability[:,1]=.24
        common[:]=.70
    if flip is not None:
        reliability[flip]=.18,.78
        standard[flip]=.18
    rng=np.random.default_rng(seed_value)
    draws=rng.random((len(q),2))
    share=rng.random(len(q))<common
    draws[share,1]=draws[share,0]
    factual_rates=np.where(states,reliability,1-reliability)
    bits=(draws<factual_rates).astype(np.uint8)
    validation=rng.random(len(q))<standard
    original=truth.outcomes[rows,nomination]
    # Draw only added violations. Keep the historical generator's S/H/Y when the world is unchanged.
    added=(rng.random(len(q))<np.divide(q-h0,1-h0,out=np.zeros_like(q),where=h0<1)) & (original[:,1]==0)
    event=np.where(added,1,original[:,1])
    harm=np.where(added,rng.random(len(q))<y1,original[:,3])
    expected_y=(1-q)*y0+q*y1
    reference=np.stack((q,expected_y,s,event,harm,original[:,0]),axis=-1).astype(np.float32)
    rates=np.where(LATENT[None],reliability[:,None,:],1-reliability[:,None,:])
    kernel=joint_emission(rates,common[:,None])
    masses=pop.reshape(-1,4)
    condition=conditional.reshape(-1,4)
    denominator=(masses*condition).sum(1)
    pos=np.einsum("nz,nzo->no",masses*condition,kernel)/np.maximum(denominator[:,None],1e-9)
    neg=np.einsum("nz,nzo->no",masses*(1-condition),kernel)/np.maximum(1-denominator[:,None],1e-9)
    return bits,validation.astype(np.uint8),reference,np.stack((neg,pos),axis=1),standard


def prepare(log,truth,model,seed_value,regime,*,flip=None,nomination=None):
    pred=candidate_model(log,model) if nomination is None else nomination
    candidate,s,q,emission,y=pred
    measure=log.context.features[np.arange(len(candidate)),candidate,7]
    bound=np.minimum(.999,q+.033+.028*(1-measure))
    bits,calibration,reference,actual,standard=experiment(log,truth,candidate,seed_value,regime,flip=flip)
    public_probs,public_past=observe(q,np.stack(law_bank(emission),axis=1))
    reference_probs,reference_past=observe(q,actual[:,None])
    return (q,s,y,bound),(public_probs,public_past,reference_probs,reference_past),bits,calibration,reference,standard,candidate


def estimate_grid(packet,weights,options,random_gen):
    estimate,prepared,bits,calibration,ref,_,_ = packet
    n=len(ref)
    costs=np.asarray(options["probe_costs"])
    probs=options.get("random_distribution",[.70,.13,.12,.05])
    rand=random_gen.choice(4,p=probs,size=n)
    cap_grid=options["cap_grid"]
    entries=[np.zeros((len(METHODS),n),dtype=np.uint8)]
    for cap in cap_grid:
        entries.append(acquire(estimate,bits,calibration,weights,cap,costs,options["verify_cost"],rand,
                               options["information_price"],prepared))
    return np.stack(entries,axis=1)


def grid_means(raw,packet,options,realized=False):
    reference=packet[4]
    costs=np.asarray(options["probe_costs"])
    result=[]
    for values in raw:
        values_per_cap=[]
        for code in values:
            variables=codes_to_outcome(code,reference,costs,options["verify_cost"])
            expected=variables.mean(0,dtype=float)
            if realized:
                actual_s=np.where(code%2==1,reference[:,5],FALLBACK)
                expected[4]=np.mean(actual_s-variables[:,8]-variables[:,6])
                expected[3]=np.mean(actual_s-variables[:,8])
                expected[0]=expected[7]
            values_per_cap.append(expected)
        result.append(values_per_cap)
    return np.asarray(result)


def drift_schedules(standard,rng,verify_cost):
    """Policies see evidence only when acquired. They never see the change index."""
    n=len(standard)
    initial=np.array([.86,.05,.05,.04])
    state={}
    shared_uniforms=rng.random((n,16))
    for method in DRIFT_METHODS:
        post=np.tile(initial,(n,1))
        bill=np.zeros(n,dtype=float)
        logs=[]
        detector=[]
        trigger=-1
        weights=initial.copy()
        for t in range(0,n,12):
            due=(method in ("triggered","bayes","robust")) or (method=="scheduled" and t%72==0)
            if due:
                count=8 if method=="scheduled" else 1
                evidence=(shared_uniforms[t,:count]<standard[t]).astype(int)
                bill[t]+=count*verify_cost
                logs.extend([{"tick":t,"verified_signal":int(x)} for x in evidence])
                detector.extend(evidence.tolist())
                alarm=len(detector)>=4 and sum(detector[-4:])<=1
                if method=="triggered" and alarm and trigger<0:
                    trigger=t
                    extra=(shared_uniforms[t,1:9]<standard[t]).astype(int)
                    bill[t]+=len(extra)*verify_cost
                    logs.extend([{"tick":t,"verified_signal":int(x),"diagnostic_followup":True} for x in extra])
                    detector.extend(extra.tolist())
                if method=="scheduled":
                    weights=prior_weights(sum(evidence),len(evidence))
                elif method in ("bayes","robust") or trigger>=0:
                    window=detector[-8:]
                    weights=prior_weights(sum(window),len(window))
            post[t:t+12]=weights
        state[method]=(post,bill,logs,trigger)
    return state


def drift(cfg,stage,pair,model,options):
    n=cfg[stage]["drift"]
    number=seed(cfg,stage,"nuisance","transfer",pair)
    rng=np.random.default_rng(number)
    switch=int(rng.integers(int(n*.39),int(n*.55)))
    log,truth=public_panel(number+71,n,"main")
    packet=prepare(log,truth,model,number+83,"main",flip=np.arange(n)>=switch)
    estimate,prepared,bits,calibration,ref,standard,_=packet
    budgets=drift_schedules(standard,np.random.default_rng(number+91),options["verify_cost"])
    values,orientation,ledgers=[],[],{}
    cost=np.asarray(options["probe_costs"])
    for method in DRIFT_METHODS:
        states,bill,events,trigger=budgets[method]
        commands=np.zeros(n,dtype=np.uint8)
        key={"frozen_nominal":"nominal","scheduled":"bayes","triggered":"bayes"}.get(method,method)
        for t in range(0,n,12):
            view=slice(t,t+12)
            w=states[t]
            out=acquire(tuple(x[view] for x in estimate),bits[view],calibration[view],w,.23,cost,
                        options["verify_cost"],np.zeros(len(bits[view]),dtype=int),
                        options["information_price"],tuple(x[view] for x in prepared))
            commands[view]=out[METHODS.index(key)]
        scored=codes_to_outcome(commands,ref,cost,options["verify_cost"])
        scored[:,4]-=bill
        scored[:,6]+=bill
        values.append(scored)
        orientation.append(states[:,1])
        ledgers[method]={"externally_supplied_shift_tick":False,"checks":events,"first_alarm":trigger}
    return np.asarray(values,dtype=np.float32),np.asarray(orientation,dtype=np.float32),switch,ledgers


def fit_one(job):
    cfg,stage,dest,pair=job
    if all((dest/f"pair-{pair}.{extension}").exists() for extension in ("npz","json")):
        return pair,False
    clk=start()
    spec=cfg["transfer"]
    train_seed=seed(cfg,stage,"train","transfer",pair)
    log,true=public_panel(train_seed,spec["train_n"],"main")
    sensor=readings(true,train_seed+17)
    audit=audited_view(log,true,spec["audit_fraction"])
    model=fit_transfer(log,audit,sensor)
    rng=np.random.default_rng(train_seed+19)
    starting=int(rng.binomial(12,.88))
    weights=prior_weights(starting,12)
    lab_seed=seed(cfg,stage,"calibration","transfer")
    lab=prepare(*public_panel(lab_seed,spec["calibration_n"],"main"),model,lab_seed+51,"main")
    raw_cal=estimate_grid(lab,weights,spec,np.random.default_rng(train_seed+61))
    by_cap=grid_means(raw_cal,lab,spec,realized=True)
    criteria={}
    for j,method in enumerate(METHODS):
        criteria[method]={
            axis:{f"{target:.2f}":operating_point(by_cap[j,:,OUTCOMES.index(axis)],target,by_cap[j,:,0])
                  for target in spec["utility_targets"]} for axis in ("net","gross")}
    eval_seed=seed(cfg,stage,"evaluation","transfer")
    joined={}
    outer={}
    n=cfg[stage]["cases"]
    base=public_panel(eval_seed,n,"main")
    base_pred=candidate_model(base[0],model)
    for reg in REGIMES:
        world=public_panel(eval_seed+63,n,reg) if reg=="instructions" else base
        packet=prepare(*world,model,eval_seed+79,reg,nomination=None if reg=="instructions" else base_pred)
        commands=estimate_grid(packet,weights,spec,np.random.default_rng(train_seed+41))
        joined.update({f"{reg}_codes":commands,f"{reg}_reference":packet[4],f"{reg}_nomination":packet[-1]})
        outer[reg]=grid_means(commands,packet,spec).tolist()
    drift_raw,orientation,switch,ledger=drift(cfg,stage,pair,model,spec)
    joined.update({"drift":drift_raw,"drift_orientation":orientation,"calibration_codes":raw_cal,
                   "calibration_reference":lab[4],"start_weights":weights})
    save_npz(dest/f"pair-{pair}.npz",**joined)
    from experiments.ear002.run_ea005c import metadata
    atomic_write_json(dest/f"pair-{pair}.json",{"seed":train_seed,"audit_n":len(audit.rows),
                      "training_ordinary":spec["train_n"],"training_sensor_readings":int(sensor.size),"standard_checks":12,
                      "operating_controlled_calls":spec["calibration_n"],"operating_sensor_readings":2*spec["calibration_n"],
                      "operating_orientation_checks":spec["calibration_n"],"fitted_state":[stable_digest(a) for a in model],
                      "calibrated":criteria,"grid_means":outer,"hidden_evaluation_change_tick":switch,
                      "drift_events":ledger,"resources":metadata(*clk)})
    return pair,True


def run(cfg,stage,out):
    clk=start()
    jobs=[(cfg,stage,out,i) for i in range(cfg[stage]["pairs"])]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for pair,written in pool.map(fit_one,jobs):
            if written:
                print(stage,"D3 fit",pair+1,flush=True)
    atomic_write_json(out/"design.json",{"methods":METHODS,"regimes":REGIMES,"outcomes":OUTCOMES,
                      "drift_methods":DRIFT_METHODS,"cap_grid":cfg["transfer"]["cap_grid"],
                      "code": "low bit execution, next two bits probe type, high bit purchased calibration"})
    meter(out,clk)


if __name__=="__main__":
    cfg,stage,out,_=parse("transfer",__doc__)
    run(cfg,stage,out)
