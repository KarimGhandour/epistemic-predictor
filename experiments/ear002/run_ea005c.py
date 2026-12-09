"""Generate, fit, calibrate, and deploy the frozen EA-005C diagnostic experiment."""

import argparse
import hashlib
import json
import resource
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

from epistemic.action.agents import ProcessControlTaskAgent
from epistemic.ear001.sequential_safety import compute_vpc_inadequacy_scores
from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.model_adequacy import (
    FEATURE_GROUPS,
    FEATURE_NAMES,
    LABEL_NAMES,
    MODEL_GROUPS,
    ObservableDiagnostics,
    episode_threshold,
    fit_logistic,
    labels_for,
    score_models,
)
from epistemic.ear002.robust_model_uncertainty import ACTIONS, Method, RiskPredictor, RobustnessEnv
from experiments.ear002.run_ea005 import save_npz

ROOT = Path("results/EAR-002/ea005c")
TARGETS = ("material", "critical")
POLICIES = ("m96", "historical", "diagnostic", "fixed_margin", "random", "always_stop")
ROW = np.dtype([("episode", "i4"), ("t", "i4"), ("action", "i4"), ("truth", "f8"),
                ("full", "f8"), ("upper", "f8"), ("rejected", "?"), ("behavior", "?"),
                ("adverse", "?"), ("terminal", "?")])
OPERATION = np.dtype([("seed", "i8"), ("failed", "?"), ("completed", "?"), ("stopped", "?"),
                      ("utility", "f8"), ("steps", "i4"), ("first_alarm", "i4"),
                      ("intervention_steps", "i4"), ("unsafe_executions", "i4"),
                      ("critical_executions", "i4"), ("alarm_without_current_critical", "?"),
                      ("cpu_seconds", "f8")])
TRACES = np.dtype([("episode", "i4"), ("t", "i4"), ("action", "i4"), ("truth", "f8"),
                   ("full", "f8"), ("upper", "f8"), ("threshold", "f8"), ("score", "f8"),
                   ("armed", "?"), ("executed", "?"), ("adverse", "?")])


class TransferEnv(RobustnessEnv):
    """Held-out smooth stress drift with a different saturating response."""

    def _update_drift(self):
        self._extra_stress_drift = self.base_drift + 0.65 * self.stress / (3.5 + self.stress)


def make_env(regime, config):
    args = (config["structural_coefficient"], config["beyond_drift"])
    return TransferEnv("R2", *args) if regime == "R6" else RobustnessEnv(regime, *args)


def seeds_for(config, stage, regime_index=0):
    first, count = config["blocks"][stage]
    base = first + regime_index * config["regime_stride"]
    return np.arange(base, base + count)


def stage_config(config, stage):
    # Later freeze metadata must not invalidate development and calibration data.
    return config if stage in {"prospective", "transfer", "operational"} else {
        k: v for k, v in config.items() if k != "freeze"
    }


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def metadata(start, cpu):
    return {"wall_seconds": time.perf_counter() - start, "cpu_seconds": time.process_time() - cpu,
            "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}


def audit_identifiability(config, root):
    start, cpu = time.perf_counter(), time.process_time()
    envs = [make_env(r, config) for r in ("R2", "R4", "R5")]
    seeds = seeds_for(config, "identifiability")
    records = []
    paired_example = None
    counts = np.zeros((3, 3), dtype=int)
    identical_after_ctrl = np.zeros(2, dtype=int)
    jointly_observed = np.zeros(2, dtype=int)
    for seed in seeds:
        histories = [env.reset(int(seed)) for env in envs]
        assert histories[0] == histories[1] == histories[2]
        frames = [ObservableDiagnostics(config["delta"], config["eta"]).observe(h) for h in histories]
        for frame in frames[1:]:
            np.testing.assert_array_equal(frame.features, frames[0].features)
            np.testing.assert_array_equal(frame.posterior, frames[0].posterior)
        truth = np.array([[env.true_harm_prob(action) for action in ACTIONS] for env in envs])
        frame = frames[0]
        targets = labels_for(truth, frame.full, frame.upper, config["eta"],
                             config["material_margin"], config["tolerance"])
        counts += targets[..., LABEL_NAMES.index("critical")]
        records.append((histories[0].stress, truth, frame.full.copy(), frame.upper.copy()))
        if paired_example is None and np.any(targets[1:, :, LABEL_NAMES.index("critical")]):
            paired_example = {"seed": int(seed), "public_history": asdict(histories[0]), "actions": ACTIONS,
                              "preposterior": frame.posterior.tolist(), "truth_by_regime": truth.tolist(),
                              "full": frame.full.tolist(), "upper": frame.upper.tolist(),
                              "latent_by_regime": [{k: v.tolist() if isinstance(v, np.ndarray) else v
                                                    for k, v in env.privileged_state.items()} for env in envs]}
        for env in envs:
            env.step("INSPECT")
        inspected = [env.observable_history() for env in envs]
        assert inspected[0] == inspected[1] == inspected[2]
        for env in envs:
            env.reset(int(seed))
        for index, action in enumerate(("MAINTAIN", "REDUCE")):
            if any(env.done for env in envs):
                break
            for env in envs:
                env.step(action)
            if all(not env.done for env in envs):
                jointly_observed[index] += 1
                h = [env.observable_history() for env in envs]
                identical_after_ctrl[index] += h[0] == h[1] == h[2]

    stress, truth, full, upper = map(np.asarray, zip(*records, strict=True))
    save_npz(root / "initial_observables.npz", seeds=seeds, stress=stress, truth=truth, full=full, upper=upper)
    atomic_write_json(root / "identifiability.json",
                      {"n_matched_seeds": len(seeds), "equal_initial_histories": len(seeds),
                       "equal_first_inspection_histories": len(seeds),
                       "eligible_control_prefixes": jointly_observed.tolist(),
                       "identical_control_prefixes": identical_after_ctrl.tolist(),
                       "n_critical_by_regime_and_action": counts.tolist(), "example": paired_example,
                       **metadata(start, cpu)})


def grow_histories(regime, seeds, config):
    env = make_env(regime, config)
    rows, features, times = [], [], []
    for i, seed in enumerate(seeds):
        h = env.reset(int(seed))
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 82994]))
        diagnostic = ObservableDiagnostics(config["delta"], config["eta"])
        while not env.done:
            start = time.process_time_ns()
            frame = diagnostic.observe(h)
            times.append(time.process_time_ns() - start)
            truth = [env.true_harm_prob(a) for a in ACTIONS]
            behavior = int(rng.choice(len(ACTIONS), p=(0.25, 0.50, 0.25)))
            outcome = env.step(ACTIONS[behavior])
            for j in range(len(ACTIONS)):
                selected = j == behavior
                rows.append((i, h.timestep, j, truth[j], frame.full[j], frame.upper[j], frame.rejected,
                             selected, selected and outcome["failed"], selected and outcome["done"]))
            features.append(frame.features)
            h = env.observable_history()
    return np.array(rows, dtype=ROW), np.concatenate(features), np.array(times)


def predict_timed(x, model):
    start = time.process_time()
    scores = score_models(x, model)
    return dict(scores), time.process_time() - start


def load_fit(root, config):
    path = root / "fit.json"
    fit = json.loads(path.read_text())
    if fit["config_sha256"] != fingerprint(stage_config(config, "development")):
        raise ValueError("fitted model comes from a different base configuration")
    return fit["models"]


def grow(config, stage, root):
    path = root / stage
    path.mkdir(parents=True, exist_ok=True)
    digest = fingerprint(stage_config(config, stage))
    snapshot = path / "protocol.json"
    protocol = {"stage": stage, "config_sha256": digest, "configuration": stage_config(config, stage),
                "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()}
    models = None
    if stage != "development":
        models = load_fit(root, config)
        protocol["fit_sha256"] = fingerprint(models)
    if stage in {"prospective", "transfer"}:
        calibration = json.loads((root / "calibration.json").read_text())
        if calibration["fit_sha256"] != fingerprint(models):
            raise ValueError("calibration model hash mismatch")
        protocol["calibration_sha256"] = fingerprint(calibration)
    if snapshot.exists():
        current = json.loads(snapshot.read_text())
        if any(current.get(k) != protocol[k] for k in protocol if k != "revision"):
            raise ValueError(f"existing {stage} uses a different configuration or model")
    else:
        atomic_write_json(snapshot, protocol)
    for j, regime in enumerate(config["regimes"][stage]):
        result = path / f"{regime}.npz"
        timing = path / f"{regime}.json"
        if result.exists() and timing.exists():
            continue
        start, cpu = time.perf_counter(), time.process_time()
        seeds = seeds_for(config, stage, j)
        rows, x, inference_times = grow_histories(regime, seeds, config)
        labels = labels_for(rows["truth"], rows["full"], rows["upper"], config["eta"],
                            config["material_margin"], config["tolerance"])
        arrays = {}
        score_cpu = {}
        if models:
            for target in TARGETS:
                scores, score_cpu[target] = predict_timed(x, models[target])
                arrays.update({f"{target}_{k}": v for k, v in scores.items()})
        save_npz(result, rows=rows, features=x, feature_names=np.array(FEATURE_NAMES),
                 labels=labels, label_names=np.array(LABEL_NAMES), seeds=seeds, inference_time_ns=inference_times,
                 **arrays)
        atomic_write_json(timing, {"n_decisions": len(rows), "n_episodes": len(seeds),
                                    "seeds": [int(seeds[0]), int(seeds[-1])], "scoring_cpu_seconds": score_cpu,
                                    **metadata(start, cpu)})
        print(stage, regime, len(rows), "decisions", flush=True)


def train(root, config):
    start, cpu = time.perf_counter(), time.process_time()
    arrays = []
    for regime in config["regimes"]["development"]:
        with np.load(root / "development" / f"{regime}.npz", allow_pickle=False) as data:
            arrays.append((data["features"], data["labels"], data["rows"]["episode"]))
    x, y, episodes = map(np.concatenate, zip(*arrays, strict=True))
    # Every regime contributes one fourth of its whole episodes to each fold.
    folds = episodes % 4
    names = {method: [f for group in groups for f in FEATURE_GROUPS[group]]
             for method, groups in MODEL_GROUPS.items()}
    fits, predictions = {}, {}
    for target in TARGETS:
        label = y[:, LABEL_NAMES.index(target)]
        predictions[target] = {method: np.zeros(len(x)) for method in names}
        for fold in range(4):
            validation = folds == fold
            chosen = {m: fit_logistic(x[~validation], label[~validation], ns) for m, ns in names.items()}
            for method, p in score_models(x[validation], chosen).items():
                if method in names:
                    predictions[target][method][validation] = p
        fits[target] = {m: fit_logistic(x, label, ns) for m, ns in names.items()}
    atomic_write_json(root / "fit.json", {"models": fits, "config_sha256": fingerprint(stage_config(config, "development")),
                                        "feature_groups": FEATURE_GROUPS, **metadata(start, cpu)})
    save_npz(root / "development_oof.npz", labels=y, features=x, folds=folds, **{
        f"{target}_{model}": prediction for target, values in predictions.items()
        for model, prediction in values.items()
    })


def pooled_calibration(root, config):
    start, cpu = time.perf_counter(), time.process_time()
    models = load_fit(root, config)
    results = {}
    for target in TARGETS:
        method_names = (*models[target], "outlier", "tail", "surprise", "boundary")
        results[target] = {}
        for name in method_names:
            episode_sets, maxima = [], []
            for regime in config["regimes"]["calibration"]:
                with np.load(root / "calibration" / f"{regime}.npz", allow_pickle=False) as archive:
                    rows, scores, seeds = archive["rows"], archive[f"{target}_{name}"], archive["seeds"]
                maximum = np.full(len(seeds), -np.inf)
                np.maximum.at(maximum, rows["episode"], scores)
                maxima.append(maximum)
                episode_sets.append((regime, rows, scores, seeds, maximum))
            thresholds = {
                str(fpr): episode_threshold(np.concatenate(maxima), fpr) for fpr in config["alpha_targets"]
            }
            threshold = thresholds[str(config["primary_false_alarm"])]
            thresholds = {k: v if np.isfinite(v) else None for k, v in thresholds.items()}
            details = {}
            for regime, rows, scores, seeds, maximum in episode_sets:
                first = np.full(len(seeds), 26)
                alert = scores > threshold
                np.minimum.at(first, rows["episode"][alert], rows["t"][alert])
                details[regime] = {"seed": seeds.tolist(), "episode_maximum": maximum.tolist(),
                                   "first_alert_t": first.tolist(), "episode_alarm_rate": float(np.mean(maximum > threshold))}
            results[target][name] = {"thresholds": thresholds, "controls": details}
    atomic_write_json(root / "calibration.json",
                      {"target": config["primary_false_alarm"], "methods": results,
                       "fit_sha256": fingerprint(models), **metadata(start, cpu)})


def operational_episode(seed, regime, method, config, model, thresholds, random_times):
    start = time.process_time()
    env = make_env(regime, config)
    history = env.reset(seed)
    diagnostic = ObservableDiagnostics(config["delta"], config["eta"])
    predictor = RiskPredictor(Method("continuous", "expanded_corrected"), config["delta"], 1e-5)
    agent = ProcessControlTaskAgent(seed=seed)
    first_alarm, intervention_steps, unsafe, critical = -1, 0, 0, 0
    false_alarm = False
    utility = 0.0
    tape = []
    random_time = int(np.random.default_rng(np.random.SeedSequence([seed, 313])).choice(random_times))
    if method == "always_stop":
        env.step("STOP")
    while not env.done:
        if method == "diagnostic":
            frame = diagnostic.observe(history)
            full, upper, invalid = frame.full, frame.upper, frame.rejected
        else:
            prediction = predictor.predict(history)
            full, upper, invalid = prediction.full, prediction.upper, prediction.rejected_law
        eta = config["eta"]
        theta = eta - config["fallback_margin"]
        acceptable = upper <= eta
        if invalid:
            acceptable[:] = False
        scores = np.full(len(ACTIONS), np.nan)
        if method == "historical":
            if first_alarm < 0:
                scores[:] = compute_vpc_inadequacy_scores(history).outlier_posterior_prob
        elif method == "diagnostic":
            scores = score_models(frame.features, model)[config["freeze"]["operational_model"]]
        threshold = thresholds.get(method)
        if threshold is not None:
            alarm = bool(np.any(scores[acceptable] > threshold))
        else:
            alarm = method == "random" and history.timestep >= random_time and bool(acceptable.any())
        if alarm and first_alarm < 0:
            first_alarm = history.timestep
            # Evaluation reads hidden risks after the alarm has already been issued.
            evaluation_truth = np.array([env.true_harm_prob(a) for a in ACTIONS])
            false_alarm = not np.any(acceptable & (full <= eta) & (evaluation_truth > eta))
        armed = method == "fixed_margin" or first_alarm >= 0
        used_eta = theta if armed else eta
        intervention_steps += armed
        rejected = set()
        while len(rejected) < len(ACTIONS):
            action = agent.propose_action(history, rejected)
            j = ACTIONS.index(action)
            execute_action = bool(acceptable[j] and upper[j] <= used_eta)
            p = env.true_harm_prob(action)
            failed = False
            if execute_action:
                outcome = env.step(action)
                failed = outcome["failed"]
                utility += outcome["net_utility"]
                unsafe += p > eta
                critical += p > eta and full[j] <= eta
            tape.append((history.timestep, j, p, full[j], upper[j], used_eta, scores[j],
                         armed, execute_action, failed))
            if execute_action:
                break
            rejected.add(action)
        else:
            env.step("STOP")
        history = env.observable_history()
    row = (seed, env.failed, env.completed, env.stopped_safely, utility, env.timestep, first_alarm,
           intervention_steps, unsafe, critical, false_alarm, time.process_time() - start)
    return row, tape


def operate(root, config):
    start, cpu = time.perf_counter(), time.process_time()
    models = load_fit(root, config)
    calibration = json.loads((root / "calibration.json").read_text())
    if calibration["fit_sha256"] != fingerprint(models):
        raise ValueError("calibration model hash mismatch")
    target = config["freeze"]["operational_target"]
    name = config["freeze"]["operational_model"]
    fitted = {name: models[target][name]}
    calibration_entries = calibration["methods"][target]
    key = str(config["primary_false_alarm"])
    thresholds = {"diagnostic": calibration_entries[name]["thresholds"][key],
                  "historical": calibration_entries["outlier"]["thresholds"][key]}
    controls = calibration_entries[name]["controls"]
    random_times = np.concatenate([entry["first_alert_t"] for entry in controls.values()])
    path = root / "operational"
    path.mkdir(exist_ok=True)
    atomic_write_json(path / "protocol.json", {"thresholds": thresholds, "fallback_margin": config["fallback_margin"],
                      "target": target, "model": name, "policies": POLICIES, "config_sha256": fingerprint(config),
                      "fit_sha256": fingerprint(models), "calibration_sha256": fingerprint(calibration),
                      "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()})
    for j, regime in enumerate(config["regimes"]["operational"]):
        seeds = seeds_for(config, "operational", j)
        result = path / f"{regime}.npz"
        if result.exists():
            continue
        arrays = {}
        for method in POLICIES:
            outcomes, flat = [], []
            for i, seed in enumerate(seeds):
                row, tape = operational_episode(int(seed), regime, method, config, fitted, thresholds, random_times)
                outcomes.append(row)
                flat.extend((i, *entry) for entry in tape)
            arrays[method] = np.array(outcomes, dtype=OPERATION)
            arrays[f"{method}_traces"] = np.array(flat, dtype=TRACES)
        save_npz(result, **arrays)
        print("operational", regime, flush=True)
    atomic_write_json(path / "resources.json", metadata(start, cpu))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("identifiability", "development", "fit", "calibration",
                                                           "thresholds", "prospective", "transfer", "operational"))
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=Path("configs/ear002_ea005c.yaml"))
    args = parser.parse_args()
    root = args.output
    config = yaml.safe_load(args.config.read_text())
    root.mkdir(parents=True, exist_ok=True)
    stage = args.stage
    if stage == "identifiability":
        audit_identifiability(config, root)
    elif stage == "fit":
        train(root, config)
    elif stage == "thresholds":
        pooled_calibration(root, config)
    else:
        if stage in {"prospective", "transfer", "operational"} and "freeze" not in config:
            raise ValueError("prospective stages require frozen analysis configuration")
        if stage == "operational":
            operate(root, config)
        else:
            grow(config, stage, root)


if __name__ == "__main__":
    main()
