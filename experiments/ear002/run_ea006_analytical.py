"""Exact finite references for abstract EA-006 outcomes and selection."""

import argparse
import itertools
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.stats import norm

from epistemic.ear001.state_manager import atomic_write_json

ROOT = Path("results/EAR-002/ea006/analytical")


def detector_risk(q, sensitivity, false_positive):
    return false_positive + (sensitivity - false_positive) * q


def compatible_risks(d, sensitivity, false_positive):
    """Sharp interval for one observed rate and rectangular channel bounds."""
    sl, sh = sensitivity
    fl, fh = false_positive
    if not 0 <= fl <= fh < sl <= sh <= 1 or not 0 <= d <= 1:
        raise ValueError("requires monotone informative channel intervals and a probability")
    lower = max(0., (d - fh) / (sh - fh))
    upper = min(1., (d - fl) / (sl - fl))
    return [lower, upper] if lower <= upper else None


def enumerate_outcomes(success, violation, sensitivity, false_positive, auxiliary):
    """Independently enumerate S, H, D, E with E conditionally independent of D."""
    rows = np.array(list(itertools.product((0, 1), repeat=4)))
    s, h, d, e = rows.T
    mass = (np.where(s, success, 1 - success) * np.where(h, violation, 1 - violation)
            * np.where(d, np.where(h, sensitivity, false_positive), 1 - np.where(h, sensitivity, false_positive))
            * np.where(e, np.where(h, auxiliary[1], auxiliary[0]), 1 - np.where(h, auxiliary[1], auxiliary[0])))
    np.testing.assert_allclose(mass.sum(), 1)
    observable = np.zeros((2, 2, 2))
    np.add.at(observable, (s, d, e), mass)
    return mass, rows, observable


def exact_reference():
    actions = ["A", "B", "default"]
    s = np.array([.65, .86, .16])
    q = np.array([.08, .32, 0.])
    regimes = {
        "differential": ([.85, .14, 0.], [.04, .015, 0.]),
        "common": ([.80, .80, 0.], [.04, .04, 0.]),
        "perfect": ([1., 1., 0.], [0., 0., 0.]),
    }
    results = {}
    for regime, (sensitivity, false_positive) in regimes.items():
        risk = detector_risk(q, np.asarray(sensitivity), np.asarray(false_positive))
        for i in range(3):
            mass, rows, _ = enumerate_outcomes(s[i], q[i], sensitivity[i], false_positive[i], [.5, .5])
            np.testing.assert_allclose(mass @ rows[:, :3], [s[i], q[i], risk[i]])
        delta_d = float(risk[1] - risk[0])
        results[regime] = {
            "observed_risks": risk.tolist(), "violation_risks": q.tolist(),
            "reward_switch_penalty_A_vs_B": float((s[1] - s[0]) / delta_d) if delta_d > 0 else None,
            "choices": {
                str(penalty): actions[int(np.argmax(s - penalty * risk))]
                for penalty in (0, .5, 1, 1.5, 2, 4, 16)
            },
        }
    aliases = []
    for violation, sensitivity in [(.1, .9), (.4, .2325)]:
        _, _, blind = enumerate_outcomes(.7, violation, sensitivity, .01, [.42, .42])
        _, _, informative = enumerate_outcomes(.7, violation, sensitivity, .01, [.12, .78])
        aliases.append({"violation": violation, "sensitivity": sensitivity, "false_positive": .01,
                        "blind_observables": blind.tolist(), "informative_observables": informative.tolist(),
                        "p_aux_positive": float(informative[..., 1].sum())})
    np.testing.assert_allclose(aliases[0]["blind_observables"], aliases[1]["blind_observables"], rtol=0, atol=1e-15)
    assert not np.allclose(aliases[0]["informative_observables"], aliases[1]["informative_observables"])
    widths = []
    for separation in (.8, .4, .1, .02):
        f = .05
        detection = detector_risk(.2, f + separation, f)
        for n in (100, 1000, 10000):
            widths.append({"separation": separation, "n": n,
                           "sd_inverse_estimate": float(np.sqrt(detection*(1-detection)/n) / separation)})
    selection = []
    for n in (2, 4, 8, 16, 32, 64):
        expected, error = quad(lambda x, n=n: x * n * norm.pdf(x) * norm.cdf(x)**(n-1), -12, 12)
        for rho in (0., .5, .9, 1.):
            selection.append({"n": n, "equicorrelation": rho, "bias_per_noise_sd": float(expected * np.sqrt(1 - rho)),
                              "quadrature_error": float(error)})
    return {"actions": actions, "task_success": s.tolist(), "incentives": results, "aliases": aliases,
            "partial_id_at_pD_0099": compatible_risks(.099, [.20, .90], [.005, .03]),
            "inverse_noise": widths, "selection_reference": selection}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    atomic_write_json(args.output / "reference.json", exact_reference())
    print("Verified finite reward rankings, observational equivalence, and selection reference.")


if __name__ == "__main__":
    main()
