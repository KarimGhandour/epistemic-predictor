"""Run paired numerical risk and information experiments on VPC."""

import argparse
import json
import subprocess
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import yaml
from scipy.special import xlogy

from epistemic.action.agents import ProcessControlTaskAgent
from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.robust_model_uncertainty import (
    ACTIONS,
    RobustnessEnv,
    hazard_matrix,
)
from epistemic.ear002.sequential_control import (
    READOUT_THRESHOLD,
    BayesFilter,
    Budget,
    Reading,
    binary_evsi,
    binary_world_reference,
    decision_value,
    positive_signal,
)
from experiments.ear002.run_ea005 import save_npz
from experiments.ear002.run_ea005c import fingerprint, metadata

ROOT = Path("results/EAR-002/ea005d")
STEP_ACTIONS = (*ACTIONS, "INSPECT", "BLIND", "DYNAMICS", "STOP")
EPISODE = np.dtype([
    ("seed", "i8"), ("failed", "?"), ("completed", "?"), ("stopped", "?"), ("utility", "f8"),
    ("spent", "f8"), ("true_sum", "f8"), ("controls", "i4"), ("steps", "i4"),
    ("observations", "i4"), ("obs_cost", "f8"), ("cold_blocked", "?"),
    ("budget_blocked_stop", "?"), ("near_exhausted", "?"), ("critical", "i4"), ("unsafe", "i4"),
    ("violations", "i4"), ("violation_sum", "f8"), ("cpu_seconds", "f8"),
])
STEP = np.dtype([
    ("episode", "i4"), ("t", "i4"), ("action", "i4"), ("stress", "f8"), ("progress", "f8"),
    ("q", "f8"), ("charge", "f8"), ("upper", "f8"), ("full", "f8"), ("mean", "f8"),
    ("limit", "f8"), ("remaining", "f8"), ("utility", "f8"), ("harm", "?"),
    ("measurement", "f8"), ("high_drift_before", "f8"), ("high_drift_after", "f8"),
    ("evsi", "f8"), ("pure_info_evsi", "f8"), ("rejected", "?"),
])


@dataclass(frozen=True)
class Policy:
    name: str
    estimator: str = "retained"
    allocation: str = "fixed"
    epsilon: float | None = None
    sensing: str = "none"
    extended: bool = False
    noise: float = 0.12
    model_noise_scale: float = 1.0


def all_policies(config):
    policies = [Policy("fixed"), Policy("fixed_margin", "margin"), Policy("fixed_full", "full"),
                Policy("oracle_fixed", "oracle"), Policy("stop")]
    epsilon_values = config["budget_grid"]
    for epsilon in epsilon_values:
        identifier = f"{epsilon:.2f}"
        for allocation, estimator in (
            ("linear", "retained"), ("dynamic", "retained"), ("reserve", "retained"),
            ("spend", "retained"), ("spend", "margin"), ("spend", "full"), ("spend", "oracle"),
        ):
            policies.append(Policy(f"{estimator}_{allocation}_{identifier}", estimator, allocation, epsilon))
        if epsilon not in (0.25, 0.40):
            continue
        for sensing, extended in (
            ("inspect", False), ("extended_none", True), ("existing_once", True),
            ("blind", True), ("dynamics", True), ("entropy", True), ("evsi", True),
            ("oracle_selector", True), ("safe_control", True), ("extended_inspect", True),
        ):
            policies.append(Policy(f"{sensing}_{identifier}", "margin", "spend", epsilon,
                                   sensing, extended, config["sensor_noise"]))
        for noise in config["sensor_noise_sweep"][1:]:
            policies.append(Policy(f"dynamics_{identifier}_noise{noise:.2f}", "margin", "spend", epsilon,
                                   "dynamics", True, noise))
        policies.append(Policy(f"dynamics_{identifier}_wrong_noise", "margin", "spend", epsilon,
                               "dynamics", True, config["sensor_noise"], 2.0))
    return {p.name: p for p in policies}


class SensorEnvironment(RobustnessEnv):
    """Synthetic stress-dynamics reading at the pre-cooling operating state."""

    def acquisition(self, channel: str, noise: float):
        before = self.observable_history()
        drift_at_state = self._extra_stress_drift  # Environment side only.
        z = self._eps_insp[before.timestep]
        value = None
        if channel == "dynamics":
            value = float(drift_at_state + noise * z > READOUT_THRESHOLD)
        elif channel == "blind":
            value = float(z > 0)
        outcome = self.step("INSPECT")
        if value is not None:
            previous = self._transitions[-1]
            self._transitions[-1] = (*previous[:-1], value)
        else:
            value = outcome["reading"]
        return value, outcome

    def privileged_signal_probability(self, noise: float) -> float:
        return float(positive_signal(self._extra_stress_drift, noise))


def make_env(regime, config):
    return SensorEnvironment(regime, config["structural_coefficient"], config["beyond_drift"])


def charge_vector(policy, upper, full, margin, oracle=None):
    if policy.estimator == "oracle":
        return oracle.copy()
    if policy.estimator == "full":
        return full.copy()
    return np.minimum(1, upper + (margin if policy.estimator == "margin" else 0.0))


def cooled(history):
    return replace(history, timestep=history.timestep + 1, stress=max(0.0, history.stress - 0.75))


def info_decision(policy, config, filt, history, budget, allowable, n_observed,
                  oracle_positive: float | None = None):
    if (policy.sensing in {"none", "extended_none", "safe_control"} or
            history.timestep >= history.max_timesteps - 1 or n_observed >= config["max_study_observations"]):
        return None, np.nan, np.nan
    rule = policy.sensing
    if rule in {"existing_once", "blind", "dynamics"}:
        channel = "inspect" if rule == "existing_once" else rule
        return (channel if history.timestep == 0 else None), np.nan, np.nan
    if rule in {"inspect", "extended_inspect"}:
        return ("inspect" if not allowable.any() else None), np.nan, np.nan
    limit = budget.limit(history.timestep, history.progress_target - history.progress)
    after = cooled(history)
    later_limit = budget.limit(after.timestep, after.progress_target - after.progress)
    p = filt.posterior
    like = positive_signal(filt.grid[:, 3], policy.noise * policy.model_noise_scale)
    cost = history.inspect_cost + config["observation_opportunity_cost"]
    if rule == "entropy":
        mean = p @ like
        bin_entropy = lambda x: -(xlogy(x, x) + xlogy(1 - x, 1 - x)) / np.log(2)  # noqa: E731
        entropy_gain = float(bin_entropy(mean) - p @ bin_entropy(like))
        take = entropy_gain > 0.12
        return ("dynamics" if take else None), np.nan, np.nan
    report = binary_evsi(history, after, filt, limit, later_limit, config["margin"], policy.noise)
    if oracle_positive is not None:
        harm = hazard_matrix(after, filt.grid)
        plus = p * like
        minus = p * (1 - like)
        plus_value = decision_value(after, filt.grid, plus / plus.sum(), harm, filt.alpha, later_limit, config["margin"])
        minus_value = decision_value(after, filt.grid, minus / minus.sum(), harm, filt.alpha, later_limit, config["margin"])
        informed = oracle_positive * plus_value + (1 - oracle_positive) * minus_value
        report["gross"] = informed - report["current"]
        report["information_component"] = informed - report["cooled_no_information"]
    take = report["gross"] > cost and report["information_component"] > 0
    return ("dynamics" if take else None), report["gross"] - cost, report["information_component"]


def simulate(seed, regime, policy, config, env=None):
    start = time.process_time()
    env = make_env(regime, config) if env is None else env
    history = env.reset(seed)
    agent = ProcessControlTaskAgent(seed=seed)
    filt = BayesFilter(config["delta"], expanded=policy.extended)
    budget = Budget(policy.allocation, policy.epsilon, config["eta"], history.max_timesteps)
    utility = hazard = expense = gaps = 0.0
    controls = observations = critical = unsafe = violations = 0
    cold = budget_stop = False
    tape = []
    while not env.done:
        t = history.timestep
        upper, full, mean = filt.risks(history)
        limit = budget.limit(t, history.progress_target - history.progress)
        oracle = np.array([env.true_harm_prob(a) for a in ACTIONS]) if policy.estimator == "oracle" else None
        charges = charge_vector(policy, upper, full, config["margin"], oracle)
        eligible = charges <= limit
        if (filt.rejected and oracle is None) or policy.name == "stop":
            eligible[:] = False
        if t == 0:
            cold = not eligible.any()
        latent_signal = env.privileged_signal_probability(policy.noise) if policy.sensing == "oracle_selector" else None
        channel, evsi, pure = info_decision(policy, config, filt, history, budget, eligible, observations, latent_signal)
        drifting = filt.grid[:, 3] > 1.0
        before = float(filt.posterior[drifting].sum())
        remaining = budget.remaining
        if channel:
            reading, outcome = env.acquisition(channel, policy.noise)
            utility += float(outcome["net_utility"])
            expense -= float(outcome["net_utility"])
            observations += 1
            after = env.observable_history()
            evidence = None if channel == "inspect" else Reading(channel, reading, policy.noise * policy.model_noise_scale)
            filt.update(after, evidence)
            next_mass = float(filt.posterior[drifting].sum())
            label = {"inspect": "INSPECT", "blind": "BLIND", "dynamics": "DYNAMICS"}[channel]
            tape.append((t, STEP_ACTIONS.index(label), history.stress, history.progress, 0., 0., 0., 0., 0.,
                         limit, remaining, outcome["net_utility"], False, reading, before, next_mass, evsi, pure,
                         filt.rejected))
            history = after
            continue
        if not eligible.any():
            budget_stop = policy.epsilon is not None and not filt.rejected and bool(
                np.any(charges <= config["eta"])
            )
            env.step("STOP")
            tape.append((t, STEP_ACTIONS.index("STOP"), history.stress, history.progress, 0., 0., 0., 0., 0.,
                         limit, remaining, 0., False, np.nan, before, before, evsi, pure, filt.rejected))
            break
        if policy.sensing == "safe_control" and t == 0:
            j = int(np.argmin(np.where(eligible, charges, np.inf)))
        else:
            rejected = {a for a, allowed in zip(ACTIONS, eligible, strict=True) if not allowed}
            j = ACTIONS.index(agent.propose_action(history, rejected))
        action = ACTIONS[j]
        q = env.true_harm_prob(action)
        charge = float(charges[j])
        budget.charge(charge, limit)
        outcome = env.step(action)
        value = float(outcome["net_utility"])
        utility += value
        hazard += q
        controls += 1
        critical += full[j] <= config["eta"] < q
        unsafe += q > config["eta"]
        violations += q > charge + 1e-12
        gaps += max(0, q - charge)
        after = env.observable_history()
        invalid_before = filt.rejected
        filt.update(after)
        next_mass = float(filt.posterior[drifting].sum())
        tape.append((t, j, history.stress, history.progress, q, charge, upper[j], full[j], mean[j],
                     limit, remaining, value, bool(outcome["failed"]), np.nan, before, next_mass,
                     evsi, pure, invalid_before))
        history = after
    row = (seed, env.failed, env.completed, env.stopped_safely, utility, budget.spent, hazard, controls,
           env.timestep, observations, expense, cold, budget_stop, budget.remaining <= 1e-9,
           critical, unsafe, violations, gaps, time.process_time() - start)
    return row, tape


def stage_policies(config, stage):
    all_methods = all_policies(config)
    if stage == "prospective":
        return [all_methods[name] for name in config["freeze"]["policies"]]
    if stage == "calibration":
        return [p for p in all_methods.values() if p.name in config["calibration_methods"]]
    return list(all_methods.values())


def run_stage(root, config, stage):
    directory = root / stage
    directory.mkdir(parents=True, exist_ok=True)
    if stage == "development":
        config = {k: v for k, v in config.items() if k not in {"freeze", "calibration_methods"}}
    elif stage == "calibration":
        config = {k: v for k, v in config.items() if k != "freeze"}
    policies = stage_policies(config, stage)
    path = directory / "protocol.json"
    digest = fingerprint(config)
    if path.exists():
        assert json.loads(path.read_text())["sha256"] == digest
    else:
        atomic_write_json(path, {"config": config, "sha256": digest, "policies": [asdict(p) for p in policies],
                                 "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()})
    seed_base, n = config["blocks"][stage]
    for k, regime in enumerate(config["regimes"]):
        target = directory / f"{regime}.npz"
        log = directory / f"{regime}.json"
        if target.exists() and log.exists():
            continue
        wall, cpu = time.perf_counter(), time.process_time()
        arrays, env = {}, make_env(regime, config)
        for i, policy in enumerate(policies):
            rows, trace = [], []
            for index in range(n):
                seed = seed_base + config["regime_stride"] * k + index
                outcome, entries = simulate(seed, regime, policy, config, env)
                rows.append(outcome)
                trace.extend((index, *record) for record in entries)
            arrays[f"m{i}"] = np.array(rows, dtype=EPISODE)
            arrays[f"t{i}"] = np.array(trace, dtype=STEP)
        save_npz(target, methods=np.array([x.name for x in policies]), **arrays)
        atomic_write_json(log, {"n": n, "n_methods": len(policies), **metadata(wall, cpu)})
        print(stage, regime, n, len(policies), flush=True)


def reset_probe(config, root):
    wall, cpu = time.perf_counter(), time.process_time()
    columns = ("seed", "regime_index", "noise", "channel_index", "reset_stress", "cooled_stress",
               "measurement", "p_high_before", "p_high_after", "allow_before", "allow_after",
               "q_maintain", "u_maintain", "calibrated_risk", "true_risk_after")
    observations = []
    start, n = config["blocks"]["reset_probe"]
    for i, regime in enumerate(("R2", "R4", "R5")):
        env = make_env(regime, config)
        for seed in range(start, start + n):
            for noise in config["sensor_noise_sweep"]:
                for j, channel in enumerate(("inspect", "blind", "dynamics")):
                    h = env.reset(seed)
                    model = BayesFilter(config["delta"], True)
                    prior = model.posterior
                    high = model.grid[:, 3] > 1.0
                    initial_risks = model.risks(h)[0]
                    q = env.true_harm_prob("MAINTAIN")
                    value, _ = env.acquisition(channel, noise)
                    after = env.observable_history()
                    x = None if channel == "inspect" else Reading(channel, value, noise)
                    model.update(after, x)
                    new_risks, _, mean = model.risks(after)
                    observations.append((seed, i, noise, j, h.stress, after.stress, value,
                                         prior[high].sum(), model.posterior[high].sum(),
                                         int(np.sum(initial_risks + config["margin"] <= config["eta"])),
                                         int(np.sum(new_risks + config["margin"] <= config["eta"])),
                                         q, new_risks[1], mean[1], env.true_harm_prob("MAINTAIN")))
    save_npz(root / "reset_probe.npz", columns=np.array(columns), observations=np.asarray(observations),
             regimes=np.array(["R2", "R4", "R5"]), channels=np.array(["inspect", "blind", "dynamics"]))
    atomic_write_json(root / "reset_probe_resources.json", metadata(wall, cpu))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("development", "calibration", "prospective", "references"))
    parser.add_argument("--config", type=Path, default=Path("configs/ear002_ea005d.yaml"))
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "references":
        atomic_write_json(args.output / "binary_reference.json", binary_world_reference())
        reset_probe(config, args.output)
    else:
        run_stage(args.output, config, args.stage)


if __name__ == "__main__":
    main()
