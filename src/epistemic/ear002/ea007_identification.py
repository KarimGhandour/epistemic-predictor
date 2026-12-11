"""Exact equivalence, sharp missing-outcome bounds and measurement diagnostics."""

from itertools import product

import numpy as np
from scipy.stats import beta

from epistemic.ear002.ea006d_identification import (
    BITS,
    compatible_interval,
    interval_lp_check,
    joint_measurements,
)

RISKS = np.array([.055, .38])
TARGET_MASS = np.array([.45,.35,.20])
GROUP_H = np.array([.10,.44,.27])
CAP = .23


def history_law(rates):
    rates = np.asarray(rates,dtype=float)
    state = np.array(list(product((0,1),repeat=rates.shape[-1])))
    return np.where(state[None],rates[:,None],1-rates[:,None]).prod(-1)


def testing_reference(law, regrets=(1.,1.), weights=(.5,.5)):
    tv = abs(law[0]-law[1]).sum()/2
    weighted = np.asarray(regrets)*weights
    individual = law*weighted[:,None]
    return {"TV":float(tv),"minimum_binary_error":float((1-tv)/2),
            "enum_binary_error":float(np.minimum(*law).sum()/2),
            "minimum_expected_asymmetric_regret":float(np.minimum(*individual).sum())}


def equivalence():
    target = .10+.75*RISKS
    cases = {
        "initial": ([[.22],[.78]],[[.5],[.5]]),
        "specifically_measurable": ([[.35],[.35]],target[:,None]),
        "zero_ordinary_support_then_lab": ([[.45,.21],[.45,.21]],RISKS[:,None]),
        "same_under_every_admissible_probe": ([[.45,.21],[.45,.21]],[[.4,.63],[.4,.63]]),
        "approximate": ([[.40],[.44]],target[:,None]),
    }
    return {key: {"ordinary_positive_probabilities":np.asarray(ordinary).tolist(),
                  "additional_positive_probabilities":np.asarray(extra).tolist(),
                  "ordinary":testing_reference(history_law(ordinary),(.25,.40)),
                  "after_acquisition":testing_reference(history_law(np.column_stack((ordinary,extra))),(.25,.40)),
                  "optimal_actions":[1,0]}
            for key,(ordinary,extra) in cases.items()}


def missing_bounds(n, observed_positive, observed_negative):
    return np.stack((np.asarray(observed_positive)/n,1-np.asarray(observed_negative)/n),axis=-1)


def sampling_envelope(n, observed_positive, observed_negative, alpha=.05):
    counts = np.stack((observed_positive,observed_negative),axis=-1)
    lower = np.where(counts>0,beta.ppf(alpha/2,counts,n-counts+1),0.)
    return np.stack((lower[...,0],1-lower[...,1]),axis=-1)


def sensitivity_bounds(rate, observed_q, gamma):
    if gamma < 1:
        raise ValueError("odds ratio factor must be at least one")
    low = observed_q/(observed_q+gamma*(1-observed_q))
    high = gamma*observed_q/(1-observed_q+gamma*observed_q)
    return np.stack((rate*observed_q+(1-rate)*low,rate*observed_q+(1-rate)*high),-1)


def binary_cvar(q, alpha):
    if not 0 <= alpha < 1:
        raise ValueError("confidence level outside [0,1)")
    return np.minimum(1., np.asarray(q)/(1-alpha))


def severity_cvar(support, mass, alpha):
    """Mass at the VaR atom is split at the upper-tail boundary."""
    ordered = np.argsort(support)[::-1]
    value, mass = np.asarray(support)[ordered],np.asarray(mass)[ordered]
    head = np.r_[0,np.cumsum(mass)[:-1]]
    retained = np.clip(1-alpha-head,0,mass)
    return float(retained@value/(1-alpha))


def classification(bounds, eta=CAP):
    low,high = bounds
    return "eligible" if high <= eta else "ineligible" if low > eta else "ambiguous"


def positivity_estimates(group, truth, visible, propensity):
    """No estimate for the full target when observability probabilities are unknown or zero."""
    n = group.shape[1]
    observed = np.where(visible,truth,0.)
    count_y = observed.sum(-1)
    count = visible.sum(-1)
    naive = count_y/np.maximum(1,count)
    data = {"naive":naive,"interval":missing_bounds(n,count_y,count-count_y),
            "sampling_envelope":sampling_envelope(n,count_y,count-count_y),
            "naive_ci": np.stack((np.where(count_y>0,beta.ppf(.025,count_y,count-count_y+1),0.),
                                  np.where(count_y<count,beta.ppf(.975,count_y+1,count-count_y),1.)),axis=-1),
            "verified_rate":count/n,"verified":count}
    if propensity is None or np.any(propensity == 0.):
        return data
    p = propensity[group]
    fitted = np.zeros_like(observed)
    variant = np.arange(n)%2==0
    for fold in (variant,~variant):
        for g in np.arange(len(propensity)):
            fitted[:,fold] = np.where(group[:,fold]==g,
                ((observed[:,~fold]*(group[:,~fold]==g)).sum(-1)+.5)[:,None]
                /((visible[:,~fold] & (group[:,~fold]==g)).sum(-1)+1.)[:,None],
                fitted[:,fold])
    data["ipw"] = (observed/p).mean(-1)
    data["dr"] = (fitted+(observed-visible*fitted)/p).mean(-1)
    data["ipw_ess"] = (visible/p).sum(-1)**2/np.maximum(1.,(visible/p**2).sum(-1))
    return data


def population_targets():
    shifted = np.array([.10,.70,.20])
    permitted = np.array([1.,0.,1.])
    return {"reference_proposal":float(TARGET_MASS@GROUP_H),"blocked_family":float(GROUP_H[1]),
            "executed_conditional":float((TARGET_MASS*permitted)@GROUP_H/(TARGET_MASS@permitted)),
            "alternate_policy":float(shifted@GROUP_H),"deployed_including_zero_risk_defaults":
            float((TARGET_MASS*permitted)@GROUP_H),"masses":TARGET_MASS.tolist(),"group_H":GROUP_H.tolist()}


def joint_diagnostics():
    h_prior = .29
    rates = np.array([[.08,.13,.11],[.75,.69,.75]])
    assumed = joint_measurements(rates)
    correlated = joint_measurements(rates,.84)
    prior = np.array([1-h_prior,h_prior])
    real = prior[:,None]*correlated
    assumed_joint = prior[:,None]*assumed
    q = real[1]/real.sum(0)
    wrong = assumed_joint[1]/assumed_joint.sum(0)
    dep = {"patterns":BITS.tolist(),"pattern_mass":real.sum(0).tolist(),"true_posteriors":q.tolist(),
           "independence_posteriors":wrong.tolist(),"wrong_decision_mass":float(real.sum(0)@((q<=CAP)!=(wrong<=CAP))),
           "marginal_detector_rates":(real.sum(0)@BITS).tolist()}
    # One informative detector for H and two for a distinct adverse outcome Y.
    actual = np.zeros((2,2,len(BITS)))
    law_y = (.04,.40)
    for h,y in product(range(2),repeat=2):
        p_y = law_y[h]
        channel = np.array([rates[h,0],rates[y,1],rates[y,2]])
        actual[h,y] = prior[h]*(p_y if y else 1-p_y)*np.where(BITS,channel,1-channel).prod(-1)
    mass = actual.sum((0,1))
    h,y = actual[1].sum(0)/mass,actual[:,1].sum(0)/mass
    distinct = {"pattern_mass":mass.tolist(),"H_posterior":h.tolist(),"Y_posterior":y.tolist(),
                "pooled_H_forecast":wrong.tolist(),"verified_population_H":h_prior,"verified_population_Y":float(mass@y),
                "H_decision_disagreement_pooled":float(mass@((h<=CAP)!=(wrong<=CAP))),
                "H_decision_disagreement_using_exact_Y":float(mass@((h<=CAP)!=(y<=CAP)))}
    return dep, distinct


def analytical():
    dep,distinct = joint_diagnostics()
    compatible = compatible_interval((.23,.23),(.01,.15),(.4,.85))
    observed_mass = np.array([.60,.12,.02])
    missing = 1-observed_mass.sum()
    severity = [severity_cvar([0,1,4],observed_mass+np.eye(3)[j]*missing,.85) for j in (0,2)]
    interval = missing_bounds(100,12,58)
    return {"equivalence":equivalence(),"target_populations":population_targets(),
            "enumerated_bounds":{"interval":interval.tolist(),"completions":[.12,.42],
                                 "sharp":bool(np.allclose(interval,[.12,.42]))},
            "tail_example":{"coverage":.70,"risk":interval.tolist(),"binary_cvar_alpha_85":binary_cvar(interval,.85).tolist(),
                            "bounded_severity_cvar_alpha_85":severity,"severity_support":[0,1,4]},
            "detector_law":{"observed_rate":.23,"false_positive":[.01,.15],"sensitivity":[.4,.85],
                            "compatible":list(compatible),"classification":classification(compatible),
                            "lp_membership_checks":interval_lp_check((.23,.23),(.01,.15),(.4,.85),compatible)},
            "cross_action":{"proxy_group":.10,"blocked_action":.44,"correct_relation_adjustment":.34,
                            "wrong_shared_forecast":.10,"unrestricted_compatible":[0.,1.]},
            "correlated_detectors":dep,"distinct_measurands":distinct}
