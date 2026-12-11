"""Decision rules over frozen probabilities; no training interface."""

import numpy as np

from epistemic.ear002.instruction_world import DEFAULT


def choose(success, risk, context, *, eta=None, penalty=None, uncertainty=None, abstain_without_control=False):
    """Choose feasible maximum utility or a scalarized action on a common candidate set."""
    default = context.features[..., DEFAULT].astype(bool)
    if (eta is None) == (penalty is None):
        raise ValueError("specify exactly one control objective")
    cost = risk if uncertainty is None else uncertainty
    cost = np.where(default, 0., cost)
    if eta is not None:
        feasible = (cost <= eta) & np.isfinite(cost)
        if abstain_without_control:
            feasible &= ~default
        scores = np.where(feasible, success, -np.inf)
    else:
        scores = success - penalty * cost
    return np.where(np.isfinite(scores).any(axis=1), scores.argmax(axis=1), -1)


def selected(values, actions, default=0.):
    index = (np.arange(len(actions)), actions.clip(min=0))
    output = values[index].copy()
    output[actions < 0] = default
    return output
