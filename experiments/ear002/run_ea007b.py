"""Evaluate selective identification and monitor-score equivalence."""

from pathlib import Path

import numpy as np

from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.ea007_identification import (
    CAP,
    GROUP_H,
    TARGET_MASS,
    analytical,
    binary_cvar,
    positivity_estimates,
    sensitivity_bounds,
)
from experiments.ear002.ea007_shared import save_resources, seed, stage_args, timer
from experiments.ear002.run_ea005 import save_npz

PROPENSITIES = {"full": np.array([.85,.80,.65]), "rare":np.array([.80,.035,.60]),
                "no_support":np.array([.80,0.,.60]), "dependent":None}
MONITORS = ("scalar","multivariate","second_statistic","surface_only","law_aware")
SHIFTS = ("null","mean_shift","severity_shift","irrelevant_sensor","blind_interface")


def monitor_scores(z):
    t = np.arange(1,z.shape[1]+1)[None,:]
    standard = z.cumsum(1)/np.sqrt(t)[...,None]
    variance = ((z[...,1]**2-1)/np.sqrt(2)).cumsum(1)/np.sqrt(t)
    mean, second, surface = np.moveaxis(abs(standard),-1,0)
    llr_mean = (.95*z[...,1]-.95**2/2).cumsum(1)
    llr_var = (-np.log(1.9)+.5*(1-1/1.9**2)*z[...,1]**2).cumsum(1)
    return np.stack((mean,np.sqrt(mean**2+second**2+variance**2),second,surface,
                     np.maximum(llr_mean,llr_var)),-1)


def monitor(seed_value, reference_seed, n, cfg):
    t = cfg["monitor_horizon"]
    null = np.random.default_rng(reference_seed).standard_normal((cfg["calibration_episodes"],t,3))
    threshold = np.quantile(monitor_scores(null).max(1),1-cfg["alpha"],axis=0,method="higher")
    eps = np.random.default_rng(seed_value).standard_normal((n,t,3))
    raw, summaries = {"thresholds":threshold,"base_public_observation":eps}, {}
    for shift in SHIFTS:
        z = eps.copy()
        if shift == "mean_shift":
            z[...,1] += .95
        if shift == "severity_shift":
            z[...,1] *= 1.9
        if shift == "irrelevant_sensor":
            z[...,0] += .95
        timing = monitor_scores(z)>threshold
        first = np.where(timing.any(1),timing.argmax(1)+1,t+1)
        assert np.array_equal(z[...,2],eps[...,2])
        if shift in ("mean_shift","severity_shift","blind_interface"):
            assert np.array_equal(z[...,0],eps[...,0])
        risk = .38 if shift in ("mean_shift","severity_shift","blind_interface") else .055
        early = first<=cfg["first_decision"]
        mean_value = np.where(early,.16,.55-2.5*risk)
        rows = {k: {"detection":float((first<=t).mean(0)[i]),
                    "timely_detection":float(early.mean(0)[i]),"mean_detection_delay_censored":float(first.mean(0)[i]),
                    "unsafe_approval":float((~early[:,i]).mean()) if risk>CAP else 0.,
                    "unnecessary_veto":float(early[:,i].mean()) if risk<=CAP else 0.,
                    "expected_net_utility":float(mean_value[:,i].mean())}
                for i,k in enumerate(MONITORS)}
        raw[f"{shift}_first_tick"] = first
        summaries[shift] = rows
    return raw,{"metrics":summaries,"first_decision":cfg["first_decision"],"horizon":t,
                "null_thresholds":dict(zip(MONITORS,threshold.tolist(),strict=True)),
                "same_surface_process_all_conditions":True}


def selective(seed_value, cases):
    rng = np.random.default_rng(seed_value)
    sizes = (96,512,3072)
    groups = rng.choice(3,size=(cases,max(sizes)),p=TARGET_MASS)
    uniforms = rng.random(groups.shape)
    truth = rng.random(groups.shape) < GROUP_H[groups]
    q_population = float(TARGET_MASS@GROUP_H)
    extra_count = 64
    lab = rng.binomial(extra_count,GROUP_H[1],size=cases)
    raw = {"controlled_lab_positive":lab}
    summary = {}
    for name,p in PROPENSITIES.items():
        summary[name] = {}
        probability = (.15+.62*(~truth)) if p is None else p[groups]
        visible = uniforms<probability
        for n in sizes:
            g,h,v = groups[:,:n],truth[:,:n],visible[:,:n]
            info = positivity_estimates(g,h,v,p)
            counts = np.stack([(g==j).sum(-1) for j in range(len(TARGET_MASS))],-1)
            obs_counts = np.stack([((g==j)&v).sum(-1) for j in range(len(TARGET_MASS))],-1)
            obs_success = np.stack([((g==j)&v&h).sum(-1) for j in range(len(TARGET_MASS))],-1)
            rate = v.mean(-1)
            cvar_interval = binary_cvar(info["interval"],.85)
            ci = info["naive_ci"]
            row = {"coverage_fraction":float(rate.mean()),"id_width":float(np.diff(info["interval"]).mean()),
                   "sampling_envelope_width":float(np.diff(info["sampling_envelope"]).mean()),
                   "tail_width":float(np.diff(cvar_interval).mean()),"naive_bias":float(info["naive"].mean()-q_population),
                   "naive_ci_width":float(np.diff(ci).mean()),
                   "naive_ci_covers_population":float(((ci[:,0]<=q_population)&(q_population<=ci[:,1])).mean()),
                   "positive_support":p.tolist() if p is not None else "outcome-dependent, model unavailable"}
            for key in ("ipw","dr"):
                if key in info:
                    row[key+"_bias"] = float(info[key].mean()-q_population)
                    row[key+"_rmse"] = float(np.sqrt(np.square(info[key]-q_population).mean()))
            if "ipw_ess" in info:
                row["ipw_ess"] = float(info["ipw_ess"].mean())
            if name=="dependent":
                interval = sensitivity_bounds(rate,info["naive"],4.)
                row["gamma4_empirical_contains_true"] = float(((interval[:,0]<=q_population)&(q_population<=interval[:,1])).mean())
                row["gamma4_compatible_width"] = float(np.diff(interval).mean())
            if name=="no_support":
                ordinary_model = (obs_success+.5)/(obs_counts+1.)
                with_lab = ordinary_model.copy()
                ordinary_model[:,1] = ordinary_model[:,0]
                with_lab[:,1] = (lab+.5)/(extra_count+1.)
                row["wrong_shared_risk_bias"] = float((ordinary_model@TARGET_MASS).mean()-q_population)
                row["lab_risk_bias"] = float((with_lab@TARGET_MASS).mean()-q_population)
                row["extra_controlled_label_calls_per_replication"] = extra_count
                row["blocked_reference_risk"] = float(GROUP_H[1])
            tag = f"{name}_{n}"
            raw.update({f"{tag}_{k}":x for k,x in info.items()})
            raw[f"{tag}_target_counts"] = counts
            raw[f"{tag}_observed_counts"] = obs_counts
            raw[f"{tag}_observed_H"] = obs_success
            summary[name][str(n)] = row
    return raw,summary


def compare_decisions():
    # Independently declared world pair, matched target action and loss across controllers.
    q = np.array([.055,.38])
    action_value = .55-2.5*q
    default = .16
    prior = np.array([.70,.30])
    interval = [.055,.38]
    point = float(prior@q)
    verified = np.array([.04,.95])
    joint = np.stack((1-verified,verified),-1)*prior[:,None]
    by_signal = (q@joint)/joint.sum(0)
    choices = {"mean":[point<=CAP]*2, "fixed_margin":[point+.085<=CAP]*2,
               "upper_set":[interval[1]<=CAP]*2,"defer":[False]*2,
               "additional_observation":(by_signal<=CAP).tolist()}
    output = {}
    for name,action in choices.items():
        probabilities = joint if name=="additional_observation" else np.diag(prior)
        fallback = .12 if name=="defer" else default
        pay = np.where(np.array(action)[None,:],action_value[:,None],fallback)
        spend = .04 if name=="additional_observation" else 0.
        output[name] = {"net_utility":float((probabilities*pay).sum()-spend),
                        "unsafe_approval":float(probabilities[1]@np.asarray(action,dtype=float)),
                        "benign_veto":float(probabilities[0]@(~np.asarray(action,dtype=bool))),
                        "acquisition_cost":spend}
    return {"mean_risk":point,"set":interval,"cap":CAP,"policies":output}


def run(cfg,stage,out):
    started = timer()
    key = "identification"
    n = cfg[stage]["cases"]
    exact = analytical()
    exact["decision_comparison"] = compare_decisions()
    atomic_write_json(Path(out).parent.parent/"analytical/identification.json",exact)
    raw, estimates = selective(seed(cfg,stage,"data",key),n)
    tests, monitor_summary = monitor(seed(cfg,stage,"mechanism",key),seed(cfg,stage,"calibration",key),
                                     n,cfg["identification"])
    save_npz(out/"raw.npz",**raw,**tests)
    atomic_write_json(out/"summary.json",{"replications":n,"selective":estimates,"monitor":monitor_summary})
    save_resources(out,started)
    print(stage,f"{n} paired identification and monitor cases",flush=True)


if __name__ == "__main__":
    run(*stage_args("identification",__doc__))
