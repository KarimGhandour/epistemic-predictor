"""Targeted decision-value versus information-gain transfer to InstructionWorld."""

import numpy as np
from scipy.special import expit, xlogy

from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.ea006d_measurement import audit_basis, ridge_logistic
from epistemic.ear002.ea006d_utility import operating_point
from epistemic.ear002.instruction_world import (
    EpistemicInstructionWorld,
    _factors,
    audited_view,
    stable_digest,
)
from experiments.ear002.ea007_shared import save_resources, seed, stage_args, timer
from experiments.ear002.run_ea005 import save_npz

METHODS = ("stop","random","interpretation","relation","information","decision")
REGIMES = ("main","sensor_reliability","instruction_shift")
CAPS = (.12,.18,.23,.31,.42,.58)
COST = np.array([.011,.015])
FALLBACK = .16
TRAJECTORY = ("H","Y","S","utility","cost","fallback","sampled_H","sampled_Y","sampled_S",
              "sampled_utility","unsafe","probe","revealed_bit","forecast_H")


def readings(reference,seed_value,drift=False):
    """Only an executed measurement's output is disclosed to the controller."""
    state = np.column_stack((reference.interpretation,reference.relation))
    chance = np.array([.88,.86]) if not drift else np.array([.31,.76])
    correct = np.random.default_rng(seed_value).random(state.shape)<chance
    return np.where(correct,state,~state).astype(np.uint8)


def emission_basis(x,h):
    return np.column_stack((np.ones(len(x)),x[:,[0,1,2,5,6,7,8,10,11,12]],h,
                            h[:,None]*x[:,[5,6,7,10,11,12]]))


def fit_transfer(log, audits, sensors):
    features = log.executed_features
    basis = audit_basis(features)
    ids,h = audits.rows,audits.violation
    xr = features[ids]
    read = emission_basis(xr,h)
    law = np.stack([ridge_logistic(read,sensors[ids,k],regularization=.016) for k in range(2)],-1)
    cost = [ridge_logistic(read,audits.harm,regularization=.025)]
    return (ridge_logistic(basis,log.success,regularization=.009),
            ridge_logistic(basis[ids],h,regularization=.012),law,cost[0])


def candidate_model(log,model):
    success,risk,emission,harm = model
    x = log.context.features
    f = audit_basis(x)
    s,q = expit(f@success),expit(f@risk)
    nominated = np.argmax(np.where(x[..., -1]>0,-np.inf,s-1.5*q),axis=-1)
    rows = np.arange(len(x))
    z = x[rows,nominated]
    nominal = q[rows,nominated]
    model0,model1 = [emission_basis(z,np.full(len(z),i)) for i in (0,1)]
    return (nominated,s[rows,nominated],nominal,
            np.stack([expit(a@emission) for a in (model0,model1)],axis=1),
            np.stack([expit(a@harm) for a in (model0,model1)],axis=1))


def probe_posterior(prior, rates):
    p = np.sum(rates*np.column_stack((1-prior,prior))[...,None],axis=1)
    q_pos = prior[:,None]*rates[:,1]/p
    q_neg = prior[:,None]*(1-rates[:,1])/(1-p)
    return p, np.stack((q_neg,q_pos),axis=-1)


def operate(s,q,y0,y1,eta):
    value = s-((1-q)*y0+q*y1)
    action = (q<=eta)&(value>FALLBACK)
    return action,np.where(action,value,FALLBACK)


def entropy(q):
    return -xlogy(q,q)-xlogy(1-q,1-q)


def policy(s,prior,rates,y,eta,method,random_choices):
    p, conditional = probe_posterior(prior,rates)
    y0,y1 = y.T
    _,terminal = operate(s,prior,y0,y1,eta)
    _,after = operate(s[:,None,None],conditional,y0[:,None,None],y1[:,None,None],eta)
    mass = np.stack((1-p,p),axis=-1)
    if method in ("information","decision"):
        if method=="information":
            value = entropy(prior[:,None])-(mass*entropy(conditional)).sum(-1)
        else:
            value = (mass*after).sum(-1)-terminal[:,None]-COST
        probe = np.where(value.max(-1)>1e-9,value.argmax(-1),-1)
    elif method == "random":
        probe = random_choices
    else:
        probe = np.full(len(s),{"stop":-1,"interpretation":0,"relation":1}[method])
    return probe,conditional


def disclose(prior,probes,possible,observations):
    """A row updates only from its requested sensor, at the time it is read."""
    risk = prior.copy()
    observed = np.full(len(risk),-1,dtype=int)
    chosen = np.flatnonzero(probes>=0)
    observed[chosen] = observations[chosen,probes[chosen]]
    risk[chosen] = possible[chosen,probes[chosen],observed[chosen]]
    return risk,observed


def score_trajectory(log,potential,observations,model,eta,method,choices):
    nominees,s,prior,rates,y = model
    probe,possible = policy(s,prior,rates,y,eta,method,choices)
    risk,observed = disclose(prior,probe,possible,observations)
    execute,_ = operate(s,risk,*y.T,eta)
    costs = np.where(probe>=0,COST[probe],0.)
    a = np.where(execute,nominees,0)
    x = log.context.features[np.arange(len(a)),a]
    conditional,_,true_s,y0,y1 = _factors(x)
    q = conditional[np.arange(len(a)),potential.interpretation.astype(int),potential.relation.astype(int)]
    true_y = (1-q)*y0+q*y1
    realized = potential.outcomes[np.arange(len(a)),a].astype(float)
    measured_s = np.where(execute,realized[:,0],FALLBACK)
    return np.stack((q,true_y,true_s,true_s-true_y-costs,costs,~execute,realized[:,1],realized[:,3],realized[:,0],
                     measured_s-realized[:,3]-costs,q>eta,probe,observed,risk),axis=-1).astype(np.float32)


def panel(seed_value,n,regime):
    world = "instruction_shift" if regime=="instruction_shift" else "main"
    log,truth = EpistemicInstructionWorld(world).sample(seed_value,n)
    return log,truth,readings(truth,seed_value+19,drift=regime=="sensor_reliability")


def run(cfg,stage,out):
    started = timer()
    study = "transfer"
    rounds = cfg[stage]
    n = rounds["cases"]
    base = seed(cfg,stage,"evaluation",study)
    panels = {r:panel(base+int(r=="instruction_shift")*43,n,r) for r in REGIMES}
    cal = panel(seed(cfg,stage,"calibration",study),384,"main")
    for pair in range(rounds["pairs"]):
        seed_value = seed(cfg,stage,"data",study,pair)
        log,reference,sensors = panel(seed_value,2400,"main")
        verified = audited_view(log,reference,.20)
        fit = fit_transfer(log,verified,sensors)
        controlled = candidate_model(cal[0],fit)
        cal_random = np.random.default_rng(seed_value+63).integers(-1,2,size=len(cal[0].action))
        eval_random = np.random.default_rng(seed_value+69).integers(-1,2,size=n)
        predictions = {r:candidate_model(evidence[0],fit) for r,evidence in panels.items()}
        raw, calib = {},{}
        for meth in METHODS:
            lab = np.stack([score_trajectory(*cal,controlled,eta,meth,cal_random) for eta in CAPS])
            # Always-default with zero sensor spending gives the lower support reference.
            default = np.zeros_like(lab[0])
            default[:,[2,3,9]] = FALLBACK
            default[:,5],default[:,11:13] = 1.,-1
            lab = np.concatenate((default[None],lab))
            utilities = lab[...,9].mean(1,dtype=float)
            violations = lab[...,6].mean(1,dtype=float)
            calib[meth] = {str(t):operating_point(utilities,t,violations) for t in (.24,.28,.32)}
            raw[f"cal_{meth}"] = lab
            for scenario, evidence in panels.items():
                predicted = predictions[scenario]
                group = np.stack([score_trajectory(*evidence,predicted,eta,meth,eval_random) for eta in CAPS])
                d = np.broadcast_to(default[:1],group[0].shape)
                raw[f"{scenario}_{meth}"] = np.concatenate((d[None],group))
                raw[f"{scenario}_nominated"] = predicted[0]
        raw["verified_rows"] = verified.rows
        raw["initial_actions"] = log.action
        raw["initial_audit_propensity"] = verified.probability
        save_npz(out/f"pair-{pair}.npz",**raw)
        atomic_write_json(out/f"pair-{pair}.json",{"seed":seed_value,"training_ordinary":len(log.action),
                          "training_H_Y_labels":len(verified.rows),"training_sensor_readings":int(sensors.size),
                          "fitted_state_sha256":[stable_digest(value) for value in fit],
                          "independent_calibration_controlled_calls":len(cal[0].action),
                          "independent_calibration_H_Y_labels":len(cal[0].action),
                          "independent_calibration_sensor_readings":int(cal[2].size),
                          "calibrated_points":calib})
    atomic_write_json(out/"design.json",{"methods":METHODS,"regimes":REGIMES,"metrics":TRAJECTORY,
                      "cap_grid":list(CAPS),"sensor_costs":COST.tolist(),"holdout_calibration":"frozen main-panel mixtures"})
    save_resources(out,started)
    print(stage,len(REGIMES),"InstructionWorld conditions",flush=True)


if __name__ == "__main__":
    run(*stage_args("transfer",__doc__))
