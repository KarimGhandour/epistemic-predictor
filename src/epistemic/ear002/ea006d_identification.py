"""Finite measurement models and population identification references."""

from itertools import product

import numpy as np
from scipy.optimize import linprog
from scipy.stats import binomtest

BITS = np.array(list(product((0, 1), repeat=3)), dtype=np.int8)


def joint_measurements(rates, dependence=0.):
    """Mix independent draws with a common uniform shock, preserving each marginal."""
    r = np.asarray(rates)[..., None, :]
    positive = np.where(BITS, r, 1.).min(-1)
    negative = np.where(BITS, 0., r).max(-1)
    coupled = np.maximum(positive - negative, 0.)
    independent = np.where(BITS, r, 1-r).prod(-1)
    return (1-dependence)*independent + dependence*coupled


def compatible_interval(observed, false_positive, sensitivity):
    """Sharp closed bounds with rectangular rate constraints and monotone orientation."""
    lo_d, hi_d = observed
    lo_f, hi_f = false_positive
    lo_s, hi_s = sensitivity
    for lo, hi in (observed, false_positive, sensitivity):
        if not 0 <= lo <= hi <= 1:
            raise ValueError("each ordered probability interval must lie in [0, 1]")
    if lo_f > hi_s:
        return None
    hi_f, lo_s = min(hi_f, hi_s), max(lo_s, lo_f)
    span_min, span_max = lo_s-lo_f, hi_s-hi_f
    if lo_f > hi_d or hi_s < lo_d:
        return None
    lo = max(0., (lo_d-hi_f)/span_max) if span_max > 0 else 0.
    hi = min(1., (hi_d-lo_f)/span_min) if span_min > 0 else 1.
    if lo-hi > 1e-12:
        return None
    return [float(min(lo, hi)), float(hi)]


def three_channel_moments(table):
    """Recover a two-class model with three independent views and D oriented positive."""
    table = np.asarray(table)
    means = table @ BITS
    center = BITS - means
    a, b, c = ((table * center[:, i] * center[:, j]).sum() for i, j in ((0, 1), (0, 2), (1, 2)))
    if abs(a*b*c) < 1e-15 or a*b*c <= 0:
        raise ValueError("three informative nondegenerate views are required")
    third = table @ center.prod(-1)
    z = third / (np.sign(a*b) * np.sqrt(a*b*c))
    q = (1-z/np.sqrt(z*z+4))/2
    variance = q*(1-q)
    d0 = np.sqrt(a*b/(variance*c))
    difference = np.array([d0, a/(variance*d0), b/(variance*d0)])
    f = means - q*difference
    return float(q), np.stack((f, f+difference))


def interval_lp_check(observed, false_positive, sensitivity, interval):
    """Independently check membership over a grid and at claimed interval endpoints."""
    candidates = np.linspace(0, 1, 81).tolist() + ([] if interval is None else interval)
    mismatches = []
    for q in candidates:
        weight = np.array([1-q, q])
        feasible = linprog([0., 0.], A_ub=[weight, -weight, [1., -1.]],
                           b_ub=[observed[1], -observed[0], 0.], bounds=[false_positive, sensitivity],
                           method="highs").success
        analytical = interval is not None and interval[0]-1e-10 <= q <= interval[1]+1e-10
        if feasible != analytical:
            mismatches.append(q)
    if mismatches:
        raise AssertionError(f"compatibility disagreement at {mismatches}")
    return len(candidates)


def population_reference():
    d = .23
    interval_cases = {
        "known_detector": ((d, d), (.05, .05), (.65, .65)),
        "unknown_sensitivity": ((d, d), (.05, .05), (.4, .85)),
        "both_partially_calibrated": ((d, d), (.02, .15), (.35, .85)),
        "both_unknown": ((d, d), (0., 1.), (0., 1.)),
        "incompatible": ((.04, .08), (.1, .2), (.35, .85)),
    }
    rng = np.random.default_rng(3100100)
    interval_cases.update({f"random_check_{i}": tuple(map(tuple, np.sort(rng.random((3, 2)), axis=-1)))
                           for i in range(12)})
    intervals = {}
    checked = 0
    for name, inputs in interval_cases.items():
        interval = compatible_interval(*inputs)
        checked += interval_lp_check(*inputs, interval)
        if not name.startswith("random"):
            intervals[name] = {"admissible_inputs": inputs, "q_interval": interval}
    true_q = .30
    rates = np.array([[.05, .15, .25], [.65, .80, .72]])
    mixture = np.array([1-true_q, true_q]) @ joint_measurements(rates)
    calibrated = ((mixture @ BITS) - rates[0])/(rates[1]-rates[0])
    inferred, fitted = three_channel_moments(mixture)
    np.testing.assert_allclose(calibrated, true_q)
    np.testing.assert_allclose(inferred, true_q)
    np.testing.assert_allclose(fitted, rates)
    switched = np.array([true_q, 1-true_q]) @ joint_measurements(rates[::-1])
    np.testing.assert_allclose(switched, mixture)
    means = [.4, .5]
    two_models = []
    for q, gap in ((.25, .4), (.50, np.sqrt(.12))):
        false = np.asarray(means)-q*gap
        emissions = np.stack((false, false+gap))
        two_models.append({"q": q, "rates": emissions.tolist(), "covariance": q*(1-q)*gap**2})
    np.testing.assert_allclose(two_models[0]["covariance"], two_models[1]["covariance"])
    # Vary class weights against a fixed full eight-cell law. Positive association with H is retained.
    perturb = (BITS.sum(-1)-1.5) * .018
    dependent = []
    for q in (.13, .55):
        components = np.stack((mixture-q*perturb, mixture+(1-q)*perturb))
        assert components.min() > 0 and np.all(perturb @ BITS > 0)
        np.testing.assert_allclose(components.sum(-1), 1.)
        np.testing.assert_allclose(np.array([1-q, q]) @ components, mixture)
        dependent.append({"q": q, "conditional_joint": components.tolist()})
    audit_interval = binomtest(12, 40).proportion_ci()
    selective_interval = [.6*.30, .6*.30+.4]
    return {"lp_feasibility_checks": checked, "intervals": intervals,
            "multiple_calibrated_marginal_inverse": calibrated.tolist(),
            "three_unknown_independent": {"q": inferred, "rates": fitted.tolist(), "label_swap_q": 1-inferred,
                                          "same_observed_table": mixture.tolist()},
            "two_unknown_independent_alias": {"shared_marginals": means, "components": two_models},
            "three_unknown_dependent_alias": {"same_observed_table": mixture.tolist(), "components": dependent},
            "sparse_independent_audits": {"estimated_q": .30, "n": 40, "binomial_ci95": [audit_interval.low, audit_interval.high]},
            "selective_uncovered_group": {"identified_population_mass": .6, "identified_q": .30,
                                           "q_interval_without_positivity": selective_interval},
            "misspecification_example": {"actual_q": .30, "detector_prevalence": .23,
                                         "estimand_with_assumed_f_05_s_35": (.23-.05)/(.35-.05)}}
