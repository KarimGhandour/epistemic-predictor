"""Scarce-label allocation on a shared set of already executed actions."""

import numpy as np
from scipy.special import expit

from epistemic.ear002.ea006d_measurement import _quotas, ridge_logistic

STRATEGIES = ("uniform", "stratified", "uncertainty", "boundary", "influence")


def logits_fit(x, y):
    return ridge_logistic(x,y,regularization=.023)


def allocate(x, pilot_x, pilot_y, target_x, strata, count, rng, eta):
    """Calculate local scores from a common labelled pilot and public candidate features."""
    p = expit(x@logits_fit(pilot_x,pilot_y))
    priority = p*(1-p)
    reference_p = expit(target_x@logits_fit(pilot_x,pilot_y))
    relevant = np.exp(-np.square((reference_p-eta)/.11))
    hessian = pilot_x.T@(pilot_x*priority.mean()) + np.eye(x.shape[-1])*max(1.,.025*len(pilot_x))
    preconditioned = np.linalg.solve(hessian,x.T).T
    aim = target_x.T@(target_x*relevant[:,None])/len(target_x)
    influence = priority*np.einsum("ik,kl,il->i",preconditioned,aim,preconditioned)
    order = rng.permutation(len(x))
    cells = [order[strata[order]==j] for j in np.unique(strata)]
    sizes = np.array([len(c) for c in cells])
    quota = _quotas(sizes,np.sqrt(sizes),count)
    stratified = np.concatenate([c[:k] for c,k in zip(cells,quota,strict=True)])
    result = {
        "uniform": (order[:count],np.full(count,count/len(x))),
        "stratified": (stratified,np.repeat(quota/sizes,quota)),
    }
    for key, score in {"uncertainty": priority, "boundary": -abs(p-eta), "influence": influence}.items():
        # Conditional inclusion is one inside the selected set for deterministic active designs.
        at = np.argsort(-score,kind="stable")[:count]
        result[key] = at,np.ones(count)
    return result
