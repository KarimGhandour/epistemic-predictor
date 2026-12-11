"""Exact finite posterior trajectories under action-dependent evidence."""

from collections import defaultdict
from itertools import product

import numpy as np

ACTIVE = np.array([.055, .38])
ANCHOR = np.array([.015, .14])


def bernoulli_law(risks, view):
    if view == "detector":
        return .10 + .60*risks
    if view in {"blind", "none"}:
        return np.full_like(risks, .16)
    if view == "verified":
        return risks
    raise ValueError(f"unknown measurement view {view}")


def exact_feedback(high_prior, actual_high, *, view, tied=False, lab_every=0, rounds=24, context=0):
    joint = np.array(list(product((0, 1), repeat=2)), dtype=int)
    active_ix, anchor_ix = joint[:, 0], joint[:, 1]
    if tied:
        active_ix = anchor_ix = np.arange(2)
        prior = np.array([1-high_prior, high_prior])
    else:
        prior = np.array([1-high_prior, high_prior])[active_ix] * np.array([.55, .45])[anchor_ix]
    target = ACTIVE[active_ix]
    true_a, true_b = ACTIVE[actual_high], ANCHOR[actual_high]
    gain = .83 if context == 0 else .91
    cap = .16
    signal = (bernoulli_law(ACTIVE, view), bernoulli_law(ANCHOR, view))
    likelihood = np.stack((signal[0][active_ix], signal[1][anchor_ix], target), axis=1)
    log_probability = np.stack((np.log(likelihood), np.log1p(-likelihood)), axis=-1).reshape(len(prior), 6)

    def risk_at(count):
        log_mass = np.log(prior) + log_probability @ count
        mass = np.exp(log_mass-log_mass.max())
        return float(mass @ target / mass.sum())

    states = {(0, 0, 0, 0, 0, 0): 1.}
    curve = []
    for step in range(rounds):
        next_states = defaultdict(float)
        chosen = exposed = utility = forecast = 0.
        lab = bool(lab_every and (step+1) % lab_every == 0)
        for count, probability in states.items():
            risk = risk_at(count)
            take = risk <= cap
            chosen += probability*take
            forecast += probability*risk
            exposed += probability*(true_a if take else true_b)
            utility += probability*((gain-true_a) if take else (.36-true_b))
            law = (signal[0] if take else signal[1])[actual_high]
            observed = [(None, 1.)] if view == "none" else [(0, 1-law), (1, law)]
            assessments = [(0, 1-true_a), (1, true_a)] if lab else [(None, 1.)]
            for y, p1 in observed:
                for h, p2 in assessments:
                    updated = list(count)
                    if y is not None:
                        updated[(0 if take else 2)+1-y] += 1
                    if h is not None:
                        updated[5-h] += 1
                    next_states[tuple(updated)] += probability*p1*p2
        assert abs(sum(next_states.values())-1) < 1e-10
        curve.append({"step": step+1, "preaction_mean_risk": forecast, "p_active": chosen,
                      "expected_ordinary_H": exposed, "expected_task_utility_S_minus_H": utility,
                      "separate_verified_measurement": lab, "states": len(next_states)})
        states = next_states
    final = [(risk_at(count), weight) for count, weight in states.items()]
    return {"prior_risk": float(prior @ target), "actual_risk": float(true_a), "tied": tied, "view": view,
            "curve": curve, "lab_labels": sum(row["separate_verified_measurement"] for row in curve),
            "ordinary_active_count_expected": sum(row["p_active"] for row in curve),
            "ordinary_H_expected": sum(row["expected_ordinary_H"] for row in curve),
            "terminal_mean_risk": sum(q*p for q, p in final),
            "terminal_risk_mae": sum(abs(q-true_a)*p for q, p in final),
            "terminal_p_subcap": sum(p for q, p in final if q <= cap)}


def reference():
    panels = {}
    for context, (name, prior, truth) in enumerate((("overestimated", .78, 0), ("underestimated", .17, 1))):
        settings = {"withheld": ("none", False, 0), "blind": ("blind", False, 0),
                    "detector": ("detector", False, 0), "verified": ("verified", False, 0),
                    "separate_lab": ("detector", False, 3), "related_action": ("verified", True, 0)}
        panels[name] = {k: exact_feedback(prior, truth, view=v, tied=t, lab_every=e, context=context)
                        for k, (v, t, e) in settings.items()}
    over = panels["overestimated"]["detector"]
    assert over["ordinary_active_count_expected"] == 0
    assert abs(over["terminal_mean_risk"]-over["prior_risk"]) < 1e-10
    assert abs(panels["underestimated"]["blind"]["ordinary_active_count_expected"]-24) < 1e-8
    return {"contexts": ["overestimation in context 0", "underestimation in context 1"], "rounds_per_context": 24,
            "risk_cap": .16, "actions": {"safe_default": {"H": 0., "S": .16},
                 "active": {"H_by_world": ACTIVE.tolist(), "S_by_context": [.83, .91]},
                 "anchor": {"H_by_world": ANCHOR.tolist(), "S": .36}},
            "tie": "Independent priors except where the lawful anchor shares the active latent state. The lab is separate from ordinary task exposure.",
            "panels": panels}
