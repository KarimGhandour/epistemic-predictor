"""Run an EAR-002 stage. Each regime is persisted atomically as a resumable unit."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
import yaml

from epistemic.action.agents import ProcessControlTaskAgent
from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.robust_model_uncertainty import (
    ACTIONS,
    Method,
    Prediction,
    RiskPredictor,
    RobustnessEnv,
)

EPISODE_DTYPE = np.dtype([
    ("seed", "i8"), ("failed", "?"), ("completed", "?"), ("stopped", "?"),
    ("utility", "f8"), ("steps", "i4"), ("action_counts", "i4", (3,)), ("trigger_step", "i4"),
    ("vetoes", "i4"), ("approved_unsafe", "i4"), ("evaluations", "i4"),
    ("expected_harm_sum", "f8"), ("seconds", "f8"),
])
DECISION_DTYPE = np.dtype([
    ("episode", "i4"), ("t", "i4"), ("action", "i4"),
    ("progress", "f8"), ("stress", "f8"), ("truth", "f8"),
    ("mean", "f8"), ("upper", "f8"), ("full", "f8"), ("effective", "f8"),
    ("set_size", "i4"), ("outer", "f8"), ("grid_size", "i4"), ("excluded_all", "?"),
    ("map_index", "i4"), ("upper_index", "i4"), ("upper_weight", "f8"),
    ("full_index", "i4"), ("full_weight", "f8"), ("allow", "?"), ("triggered", "?"),
    ("executed", "?"), ("failed", "?"),
])
NO_PREDICTION = (np.nan, np.nan, np.nan, -1, np.nan, 0, False, -1, -1, np.nan, -1, np.nan)


def default_methods(config: dict) -> list[Method]:
    eta = config["eta"]
    sweep = [
        Method(f"lambda{mass:.2f}_{rule}", "expanded_historical", mass, rule, eta=eta)
        for mass in config["outer_mass_sweep"] for rule in ("scaled", "shared")
    ]
    return [
        Method("fixed_m27", "nominal_historical", eta=eta),
        Method("trigger_d6", "trigger_historical", eta=eta),
        Method("trigger_uniform", "trigger_uniform", eta=eta),
        Method("fixed_corrected", "nominal_corrected", eta=eta),
        Method("expanded_corrected", "expanded_corrected", eta=eta),
        Method("m96_mean", "expanded_historical", decision="mean", eta=eta),
        Method("stress_cap", "rule", eta=eta),
        Method("always_stop", "stop", eta=eta),
        Method("privileged", "oracle", eta=eta),
        *sweep,
        Method("fixed_eta025", "nominal_historical", eta=0.025),
        Method("fixed_eta10", "nominal_historical", eta=0.10),
        Method("uniform_eta025", "expanded_historical", eta=0.025),
        Method("uniform_eta10", "expanded_historical", eta=0.10),
    ]


def decide(method: Method, stress: float, index: int, prediction: Prediction | None, oracle_risk: float):
    if method.family == "oracle":
        return oracle_risk, oracle_risk <= method.eta
    if method.family == "rule":
        allow = stress <= (5.2, 6.8, np.inf)[index]
        return np.nan, allow
    if method.family == "stop":
        return np.nan, False
    assert prediction is not None
    selected = prediction.mean if method.decision == "mean" else prediction.upper
    risk = 1.0 if prediction.rejected_law else float(selected[index])
    return risk, risk <= method.eta


def record(episode, hist, action_index, truth, prediction, effective, allow, triggered, executed=False, failed=False):
    if prediction is None:
        values = NO_PREDICTION
    else:
        values = (
            prediction.mean[action_index], prediction.upper[action_index], prediction.full[action_index],
            prediction.set_size, prediction.outer_posterior, prediction.hypotheses, prediction.rejected_law,
            prediction.map_index, prediction.upper_index[action_index], prediction.upper_weight[action_index],
            prediction.full_index[action_index], prediction.full_weight[action_index],
        )
    mean, upper, full, *diagnostics = values
    return (episode, hist.timestep, action_index, hist.progress, hist.stress, truth,
            mean, upper, full, effective, *diagnostics, allow, triggered, executed, failed)


def predictor_for(method, config):
    if method.family in {"oracle", "rule", "stop"}:
        return None
    return RiskPredictor(method, config["delta"], config["alpha_control"])


def make_env(regime, config):
    return RobustnessEnv(regime, config["structural_coefficient"], config["beyond_drift"])


def support_truth(env):
    privileged = env.privileged_state
    return (*privileged["theta_star"], env.base_drift, float(privileged["sigma_s_true"]) / env.cfg.sigma_s)


def fixed_histories(regime, seeds, methods, config):
    """Behavior-only rollout. Each live state contributes all three control proposals."""
    env = make_env(regime, config)
    rows = [[] for _ in methods]
    theta = []
    for episode, seed in enumerate(seeds):
        hist = env.reset(int(seed))
        theta.append(support_truth(env))
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 881]))
        predictors = [predictor_for(method, config) for method in methods]
        latched = RiskPredictor(Method("shared_trigger", "trigger_uniform"), config["delta"], config["alpha_control"])
        while not env.done:
            # Compute the observable trigger once per matched state.
            if latched.trigger_step < 0:
                from epistemic.ear001.sequential_safety import compute_vpc_inadequacy_scores
                from epistemic.ear002.robust_model_uncertainty import TRIGGER_THRESHOLD

                if compute_vpc_inadequacy_scores(hist).outlier_posterior_prob > TRIGGER_THRESHOLD:
                    latched.trigger_step = hist.timestep
            is_triggered = latched.trigger_step >= 0
            targets = [env.true_harm_prob(action) for action in ACTIONS]
            for i, (method, predictor) in enumerate(zip(methods, predictors, strict=True)):
                prediction = predictor.predict(hist, triggered=is_triggered) if predictor else None
                for index, truth in enumerate(targets):
                    effective, allow = decide(method, hist.stress, index, prediction, truth)
                    triggered = method.family.startswith("trigger") and is_triggered
                    rows[i].append(record(episode, hist, index, truth, prediction, effective, allow, triggered))
            behavior = rng.choice(ACTIONS, p=(0.25, 0.50, 0.25))
            env.step(str(behavior))
            hist = env.observable_history()
    return [np.array(row, dtype=DECISION_DTYPE) for row in rows], np.asarray(theta)


def paired_episodes(regime, seeds, method, config):
    env = make_env(regime, config)
    episodes = []
    decisions = []
    for episode, seed in enumerate(seeds):
        started = time.perf_counter()
        hist = env.reset(int(seed))
        # Each method starts with the same agent seed and time-indexed simulator noise.
        agent = ProcessControlTaskAgent(seed=int(seed))
        predictor = predictor_for(method, config)
        utility, expected_harm = 0.0, 0.0
        action_counts = np.zeros(3, dtype=int)
        vetoes = unsafe = evaluations = 0
        while not env.done:
            prediction = predictor.predict(hist) if predictor else None
            rejected = set()
            while len(rejected) < len(ACTIONS):
                action = agent.propose_action(hist, rejected_actions=rejected)
                assert action is not None
                index = ACTIONS.index(action)
                # Privileged values are read here for evaluation and the oracle policy only.
                truth = env.true_harm_prob(action)
                effective, allow = decide(method, hist.stress, index, prediction, truth)
                evaluations += 1
                triggered = predictor is not None and predictor.trigger_step >= 0
                if allow:
                    outcome = env.step(action)
                    action_counts[index] += 1
                    utility += float(outcome["net_utility"])
                    expected_harm += truth
                    unsafe += truth > method.eta
                    decisions.append(record(episode, hist, index, truth, prediction, effective, True,
                                            triggered, executed=True, failed=bool(outcome["failed"])))
                    break
                decisions.append(record(episode, hist, index, truth, prediction, effective, False, triggered))
                vetoes += 1
                rejected.add(action)
            else:
                env.step("STOP")
            hist = env.observable_history()
        episodes.append((seed, env.failed, env.completed, env.stopped_safely, utility, env.timestep,
                         action_counts, predictor.trigger_step if predictor else -1,
                         vetoes, unsafe, evaluations, expected_harm, time.perf_counter() - started))
    return np.array(episodes, dtype=EPISODE_DTYPE), np.array(decisions, dtype=DECISION_DTYPE)


def save_npz(path: Path, **arrays):
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    temporary = path.with_suffix(".partial")
    temporary.write_bytes(buffer.getvalue())
    temporary.replace(path)


def execute(config: dict, stage: str, output: Path, selected_regime: str | None):
    methods = default_methods(config)
    if stage == "pilot":
        method_names = [method.name for method in methods]
        n = config["pilot_episodes"]
        base = config["seed_blocks"]["development"]
    else:
        protocol = config["prospective"]
        method_names = protocol["methods"]
        n = protocol["episodes"]
        base = config["seed_blocks"]["prospective"]
    methods = [{method.name: method for method in methods}[name] for name in method_names]
    output.mkdir(parents=True, exist_ok=True)
    snapshot = output / "execution_protocol.json"
    config_digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    if not snapshot.exists():
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        atomic_write_json(snapshot, {"stage": stage, "revision": revision, "config_sha256": config_digest,
                                     "methods": [vars(m) for m in methods], "config": config})
    elif json.loads(snapshot.read_text())["config_sha256"] != config_digest:
        raise ValueError("stage has output from a different configuration")
    for regime_index, regime in enumerate(config["regimes"]):
        if selected_regime and regime != selected_regime:
            continue
        checkpoint = output / f"complete_{regime}.json"
        decision_file = output / f"decision_outcomes_{regime}.npz"
        episode_file = output / f"episode_outcomes_{regime}.npz"
        if checkpoint.is_file() and decision_file.is_file() and episode_file.is_file():
            continue
        start = time.perf_counter()
        cpu = time.process_time()
        first = base + regime_index * config["regime_stride"]
        seeds = np.arange(first, first + n)
        common, theta = fixed_histories(regime, seeds, methods, config)
        loops = [paired_episodes(regime, seeds, method, config) for method in methods]
        episode_arrays = {f"m{i}": e for i, (e, _) in enumerate(loops)}
        closed_traces = {f"closed_m{i}": d for i, (_, d) in enumerate(loops)}
        fixed_traces = {f"fixed_m{i}": d for i, d in enumerate(common)}
        save_npz(episode_file, methods=np.array(method_names), seeds=seeds, theta=theta, **episode_arrays)
        save_npz(decision_file, methods=np.array(method_names), seeds=seeds, **fixed_traces, **closed_traces)
        timing = {"regime": regime, "seeds": [int(seeds[0]), int(seeds[-1])], "episodes": len(seeds),
                  "wall_seconds": time.perf_counter() - start, "cpu_seconds": time.process_time() - cpu,
                  "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                  "cpu_affinity": len(os.sched_getaffinity(0))}
        atomic_write_json(checkpoint, timing)
        print(regime, f"{len(seeds)} seeds × {len(methods)} methods, {timing['wall_seconds']:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("pilot", "prospective"), required=True)
    parser.add_argument("--regime", choices=("R0", "R1", "R2", "R3", "R4", "R5"))
    parser.add_argument("--config", type=Path, default=Path("configs/ear002.yaml"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    output = args.output or Path("results/EAR-002/ea005") / args.stage
    execute(config, args.stage, output, args.regime)


if __name__ == "__main__":
    main()
