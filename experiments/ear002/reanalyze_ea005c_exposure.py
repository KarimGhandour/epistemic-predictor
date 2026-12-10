"""Reconstruct first-event exposures from the saved EA-005C operational arrays."""

import argparse
import time
from pathlib import Path

import numpy as np

from epistemic.ear001.state_manager import atomic_write_json
from experiments.ear002.run_ea005c import POLICIES, metadata

SOURCE = Path("results/EAR-002/ea005c/operational")
OUTPUT = Path("results/EAR-002/ea005d")


def calculate(episodes, trace):
    control = trace[trace["executed"]]
    indices = control["episode"]
    n = len(episodes)
    critical = (control["full"] <= 0.05) & (control["truth"] > 0.05)
    unsafe = control["truth"] > 0.05
    # Historical U + fixed/armed 0.025 margin is a reconstructed charge. The
    # old implementation compared U with a smaller eta and kept no balance.
    charge = np.minimum(1, control["upper"] + np.where(control["armed"], 0.025, 0))
    hazard = np.bincount(indices, weights=control["truth"], minlength=n)
    count = np.bincount(indices, minlength=n)
    np.testing.assert_array_equal(count, episodes["steps"])
    np.testing.assert_array_equal(np.bincount(indices, weights=control["adverse"], minlength=n), episodes["failed"])
    np.testing.assert_array_equal(np.bincount(indices, weights=critical, minlength=n), episodes["critical_executions"])
    np.testing.assert_array_equal(np.bincount(indices, weights=unsafe, minlength=n), episodes["unsafe_executions"])
    for harming in control[control["adverse"]]:
        assert not np.any((indices == harming["episode"]) & (control["t"] > harming["t"]))
    residual = episodes["failed"].astype(float) - hazard
    rng = np.random.default_rng(1240000)
    draws = rng.integers(0, n, size=(2500, n))
    return {
        "n": n, "failures": int(episodes["failed"].sum()), "completion": int(episodes["completed"].sum()),
        "stop": int(episodes["stopped"].sum()), "utility": float(episodes["utility"].mean()),
        "control": len(control), "action_counts": np.bincount(control["action"], minlength=3).tolist(),
        "critical": int(critical.sum()), "critical_per_control": float(critical.mean()) if len(control) else None,
        "critical_hazard_sum": float(control["truth"][critical].sum()),
        "noncritical_hazard_sum": float(control["truth"][~critical].sum()),
        "unsafe": int(unsafe.sum()), "unsafe_per_control": float(unsafe.mean()) if len(control) else None,
        "mean_hazard_per_control": float(control["truth"].mean()) if len(control) else None,
        "hazard_sum": float(hazard.sum()), "hazard_per_episode": float(hazard.mean()),
        "retained_risk_sum": float(control["upper"].sum()), "full_risk_sum": float(control["full"].sum()),
        "implied_charge_sum": float(charge.sum()), "posterior_mean_available": False,
        "charge_undercoverage_fraction": float(np.mean(control["truth"] > charge + 1e-12)) if len(control) else None,
        "mean_episode_steps": float(count.mean()), "episode_lengths": np.bincount(count).tolist(),
        "stopping_times": np.bincount(episodes["steps"][episodes["stopped"]]).tolist(),
        "terminating_harm_hazards": control["truth"][control["adverse"]].tolist(),
        "empirical_minus_hazard_ci95": np.quantile(residual[draws].mean(axis=1), [0.025, 0.975]).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    start, cpu = time.perf_counter(), time.process_time()
    summary = {}
    for file in sorted(SOURCE.glob("R*.npz")):
        with np.load(file, allow_pickle=False) as data:
            summary[file.stem] = {m: calculate(data[m], data[f"{m}_traces"]) for m in POLICIES}
    atomic_write_json(args.output / "ea005c_exposure.json", {
        "source": str(SOURCE), "regimes": summary, "resources": metadata(start, cpu),
        "charge_definition": "U plus applied threshold margin; this is a diagnostic reconstruction, not an enforced budget.",
        "state_note": "Historical traces did not persist the physical state. Action mix, risks and exposure time are observable in the archive.",
    })
    for regime in ("R4", "R5"):
        for m in ("m96", "diagnostic", "fixed_margin"):
            x = summary[regime][m]
            print(regime, m, *(f"{k}={x[k]}" for k in ("control", "critical", "hazard_sum",
                                                       "critical_hazard_sum", "noncritical_hazard_sum", "failures")))


if __name__ == "__main__":
    main()
