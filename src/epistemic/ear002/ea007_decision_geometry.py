"""Finite decision geometry with explicit objective, feasibility and correction."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class DecisionSpec:
    penalty: float
    harm_weight: float = .7
    cap: float | None = None

    @property
    def weights(self):
        return np.array([1., -self.penalty, -self.harm_weight])


def choose(v, spec, available=None):
    score = v @ spec.weights
    feasible = np.ones_like(score, dtype=bool) if spec.cap is None else v[..., 1] <= spec.cap
    if available is not None:
        feasible &= available
    if not feasible.any(axis=-1).all():
        raise ValueError("a feasible fallback or action is required")
    return np.where(feasible, score, -np.inf).argmax(axis=-1)


def take(values, actions):
    return values[np.arange(len(actions)), actions]


def evaluate(probability, action, spec, available=None, violation_charge=.15):
    chosen = take(probability, action)
    oracle = choose(probability, spec, available)
    actual_score = chosen @ spec.weights
    unsafe = chosen[:, 1] > spec.cap if spec.cap is not None else np.zeros(len(action), dtype=bool)
    oracle_score = take(probability, oracle) @ spec.weights
    feasible_score = np.where(unsafe, probability[:, 0] @ spec.weights - violation_charge, actual_score)
    return {"regret": np.maximum(0., oracle_score-feasible_score), "utility": chosen[:, 0]-chosen[:, 2],
            "score": actual_score, "H": chosen[:, 1], "Y": chosen[:, 2], "S": chosen[:, 0],
            "unsafe": unsafe, "agreement": oracle == action, "fallback": action == 0,
            "veto_of_true_winner": ((action == 0) & (oracle > 0))}


def decision_cell(point, action, spec):
    """Signed linear slacks of the realized mask cell in the forecast chart."""
    v = np.asarray(point, dtype=float)
    realized = choose(v, spec)
    if realized != action:
        raise ValueError("point does not belong to the requested decision cell")
    pass_cap = np.ones(len(v), dtype=bool) if spec.cap is None else v[:, 1] <= spec.cap
    ranking = (v[action]-v) @ spec.weights
    compete = (np.arange(len(v)) != action) & pass_cap
    return {"mask": pass_cap, "ranking_slack": ranking[compete],
            "rank_ties_open": np.arange(len(v))[compete] < action,
            "constraint_slack": abs(v[:, 1]-spec.cap) if spec.cap is not None else np.array([])}


def two_action_distance(success, risk, fallback, eta, scales=(1., 1.)):
    """Infimum for the 2-D cap with fallback favored on ranking ties."""
    ds, dq = (success-fallback)/scales[0], (eta-risk)/scales[1]
    if ds > 0. and dq >= 0.:
        return min(ds, dq)
    return float(np.hypot(max(-ds, 0.), max(-dq, 0.)))


def constrained_projection(target, initial, spec, known_risk=None):
    """Euclidean projection into the initial mask and selection cell."""
    initial, target = np.asarray(initial, dtype=float), np.asarray(target, dtype=float)
    action = int(choose(initial, spec))
    cell = decision_cell(initial, action, spec)
    dimension = len(initial)
    bounds = [(0., 1.) for _ in range(dimension*3)]
    bounds[:3] = [(float(x), float(x)) for x in initial[0]]
    for a in range(1, dimension):
        if spec.cap is not None:
            bounds[3*a+1] = (0., spec.cap) if cell["mask"][a] else (spec.cap+1e-8, 1.)
    if known_risk is not None:
        a, q = known_risk
        lo, hi = bounds[3*a+1]
        if not lo <= q <= hi:
            return None
        bounds[3*a+1] = (q, q)
    opponents = np.flatnonzero(cell["mask"] & (np.arange(dimension) != action))
    def slack(x):
        v = x.reshape(dimension, 3)
        return (v[action]-v[opponents])@spec.weights - 1e-8*(opponents < action)
    ret = minimize(lambda x: .5*np.square(x-target.ravel()).sum(), initial.ravel(),
                   jac=lambda x: x-target.ravel(), bounds=bounds,
                   constraints={"type": "ineq", "fun": slack}, method="SLSQP",
                   options={"ftol": 1e-12, "maxiter": 160})
    if not ret.success:
        return None
    recovered = ret.x.reshape(dimension, 3)
    return recovered if choose(recovered, spec) == action else None


def correction(observed, initial, spec):
    """Fit channel affine maps subject to scalar action preservation on correction rows."""
    if spec.cap is not None:
        raise ValueError("affine correction here requires a scalar specification")
    w = spec.weights
    chosen = choose(initial, spec)
    mask = np.arange(initial.shape[1])[None, :] > 0
    design = np.concatenate((initial, np.ones_like(initial)), -1) * mask[..., None]
    by_score = design * np.tile(w, 2)
    score_fixed = np.where(mask, 0., initial @ w)
    pair = by_score[np.arange(len(initial)), chosen, None]-by_score
    offset = score_fixed[np.arange(len(initial)), chosen, None]-score_fixed
    precedes = np.arange(initial.shape[1])[None, :] < chosen[:, None]
    keep = np.arange(initial.shape[1])[None, :] != chosen[:, None]
    jac = pair[keep]
    intercept = offset[keep] - 1e-8*precedes[keep]
    identity = np.r_[np.ones(3), np.zeros(3)]

    def optim_loss(z):
        err = apply_correction(initial, z) - observed
        return np.square(err).mean() + .001*np.square(z-identity).sum()

    range_jac = -np.tile(np.eye(3), (1, 2))
    ret = minimize(optim_loss, identity, method="SLSQP", bounds=[(0., 1.)]*6,
                   constraints=[{"type": "ineq", "fun": lambda z: jac@z+intercept, "jac": lambda _z: jac},
                                {"type": "ineq", "fun": lambda z: 1.+range_jac@z, "jac": lambda _z: range_jac}],
                   options={"ftol": 1e-12, "maxiter": 130})
    fitted = ret.x if ret.success and np.array_equal(choose(apply_correction(initial, ret.x), spec), chosen) else identity
    return fitted, {"optimizer_success": bool(ret.success), "correction_rows": len(initial),
                    "constraints": int(keep.sum()), "maximum_forecast_change": float(abs(fitted-identity).max()),
                    "decisions_preserved": int((choose(apply_correction(initial, fitted), spec) == chosen).sum())}


def apply_correction(initial, parameters):
    out = np.clip(initial*parameters[:3]+parameters[3:], 0., 1.)
    out[:, 0] = initial[:, 0]
    return out


def analytical_cases():
    default = [.25, 0., 0.]
    cap = DecisionSpec(0., 0., .2)
    base = DecisionSpec(.7, 0.)
    alternate = DecisionSpec(1.1, 0.)
    defs = {
        "decision_preserving": (base, [default, [.82,.15,.02], [.52,.33,.04]],
                                [default, [.94,.30,.15], [.18,.21,.19]]),
        "boundary_sensitive": (cap, [default, [.82,.201,.04]], [default, [.82,.199,.04]]),
        "correct_utility_wrong_feasibility": (DecisionSpec(.5, 0., .2),
                                             [default, [.60,.22,.06]], [default, [.58,.18,.06]]),
        "changed_objective": (base, [default, [.67,.27,.08], [.45,.025,.03]],
                              [default, [.76,.27,.08], [.45,.025,.03]]),
    }
    results = {}
    for name, (spec, q, p) in defs.items():
        q, p = np.array(q), np.array(p)
        a = int(choose(p, spec))
        results[name] = {"actual": q.tolist(), "forecast": p.tolist(), "choice": a,
                         "oracle": int(choose(q, spec)), "regret": float(evaluate(q[None], [a], spec)["regret"][0]),
                         "alternate_choices": [int(choose(q, alternate)), int(choose(p, alternate))],
                         "squared_error": float(np.square(p-q).mean())}
    q, p = np.array(defs["boundary_sensitive"][1:3])
    recovered = constrained_projection(q, p, cap)
    results["wrong_preserved"] = {"actual": q.tolist(), "initial": p.tolist(), "recovered": recovered.tolist(),
                                  "initial_choice": int(choose(p,cap)), "recovered_choice": int(choose(recovered,cap)),
                                  "oracle": int(choose(q,cap)), "conflicting_exact_constraint_feasible":
                                  constrained_projection(q, p, cap, (1,q[1,1])) is not None}
    q, p = np.array(defs["decision_preserving"][1:3])
    results["closer_same_decision"] = {
        "initial_error": float(np.square(q-p).mean()), "corrected_error": float(np.square((q-p)*.4).mean()),
        "choices": [int(choose(v,base)) for v in (p,.6*q+.4*p,q)]}
    q = np.array([default, [.81, .204, .11], [.48,.1,.04]])
    worse = q + np.array([[0,0,0],[0,-.007,0],[0,0,0]])
    better = q + np.array([[0,0,0],[.12,.03,.18],[-.08,.02,.12]])
    results["lower_average_error_worse_decision"] = {
        "squared_error": [float(np.square(p-q).mean()) for p in (better,worse)],
        "choices": [int(choose(p,cap)) for p in (better,worse)],
        "regrets": [float(evaluate(q[None],[choose(p,cap)],cap)["regret"][0]) for p in (better,worse)]}
    results["joint_tail"] = {"same_marginal": .25, "both_independent": .0625, "both_common_shock": .25,
                             "either_independent": .4375, "either_common_shock": .25, "both_risk_cap": .15}
    results["horizon"] = {"one_action": .06, "four_independent_opportunities": 1-.94**4, "risk_cap": .15}
    results["weighted_score"] = {"q": .2, "outcome_weights": [1,3], "pointwise_optimum": 3*.2/(3*.2+.8)}
    return results
