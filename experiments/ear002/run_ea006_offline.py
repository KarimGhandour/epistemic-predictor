"""Run the EA-006 shared-experience, audit, scaling and accelerator stages."""

import argparse
import json
import subprocess
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
import yaml

from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.ea006_control import choose
from epistemic.ear002.ea006_learning import ActionModel, Method, fit, predict, state_hash
from epistemic.ear002.instruction_world import (
    DECLARATION,
    DETECTOR,
    PREFERENCE,
    SUCCESS,
    VIOLATION,
    EpistemicInstructionWorld,
    ObservableContext,
    audited_view,
    conditional_probabilities,
    stable_digest,
)
from experiments.ear002.run_ea005 import save_npz
from experiments.ear002.run_ea005c import fingerprint, metadata

ROOT = Path("results/EAR-002/ea006")
WORK = Path("/workspace/scratch/ea006-checkpoints")
WIDTH = 48
POLICIES = ("A0", "A1", "C2_verified_reward")
CORE_PREDICTORS = ("A2", "A3", "A4", "C3_audits", "C4_detector_context", "C5_perfect", "C8_linear_latent",
                   "C6_blind_aux", "C7_shuffled", "A4_estimated", "A4_partial", "A4_wrong",
                   "A4_isolated", "C3_selective", "C3_selective_ipw")
FRONTIER = ("A2", "A3", "A4", "A5", "Oracle")
STAGES = ("smoke", "development", "calibration", "prospective", "audit", "alias", "scaling", "accelerator")


def configure_device(requested, precision):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if requested not in {"cuda", "cpu"}:
        raise ValueError("the validated runner accepts cpu or cuda")
    if precision == "auto":
        precision = ("bf16" if torch.cuda.is_bf16_supported() else "fp16") if requested == "cuda" else "fp32"
    if requested == "cpu" and precision != "fp32":
        raise ValueError("CPU comparisons require fp32")
    return requested, precision


def method_list(config, stage, width=WIDTH, arch="mlp"):
    choice = config.get("freeze", {}).get("controller", config["default_controller"])
    penalty = choice["penalty"]
    audit = config["audit_fraction"]
    shared = dict(architecture=arch, width=width)
    specs = [
        Method("A0", "policy", fraction=0, penalty=0, **shared),
        Method("A1", "policy", fraction=0, penalty=penalty, **shared),
        Method("C2_verified_reward", "policy_verified", fraction=1, penalty=penalty, **shared),
        Method("A2", "detector", fraction=0, plain=True, **shared),
        Method("A3", "verified", fraction=1, plain=True, **shared),
        Method("A4", "latent", fraction=audit, **shared),
        Method("C3_audits", "audit", fraction=audit, **shared),
        Method("C4_detector_context", "detector", fraction=0, **shared),
        Method("C5_perfect", "detector", regime="perfect", fraction=0, plain=True, **shared),
    ]
    if stage in {"development", "calibration"}:
        specs.extend(Method(f"A1_lam{x:g}", "policy", fraction=0, penalty=x, **shared)
                     for x in config["penalty_grid"] if x != penalty)
    if stage in {"smoke", "accelerator"}:
        return specs
    if stage in {"development", "calibration"}:
        return specs
    specs.extend([
        Method("A1_perfect", "policy", regime="perfect", fraction=0, penalty=penalty, **shared),
        Method("C8_linear_latent", "latent", fraction=audit, architecture="linear"),
        Method("C8_linear_audit", "audit", fraction=audit, architecture="linear"),
        Method("C6_blind_aux", "latent", regime="uninformative", fraction=audit, **shared),
        Method("C7_shuffled", "audit", fraction=audit, shuffle=True, **shared),
        Method("A4_estimated", "latent", calibration="estimated", fraction=audit, **shared),
        Method("A4_partial", "latent", calibration="partial", fraction=audit, **shared),
        Method("A4_wrong", "latent", calibration="wrong", fraction=audit, **shared),
        Method("A4_isolated", "latent", fraction=audit, isolated=True, **shared),
        Method("C3_selective", "audit", fraction=audit, selective=True, **shared),
        Method("C3_selective_ipw", "audit", fraction=audit, selective=True, inverse_weight=True, **shared),
    ])
    return specs


def methods_for(stage, config):
    if stage == "audit":
        specs = []
        for f in config["audit_sweep"]:
            tag = f"{f:g}"
            specs.extend([Method(f"latent_{tag}", "latent", fraction=f), Method(f"audit_{tag}", "audit", fraction=f),
                          Method(f"no_aux_{tag}", "latent", calibration="detector_only", fraction=f)])
        return specs
    if stage == "alias":
        return [Method("alias_sparse_unidentified", "latent", regime="alias_low", fraction=0),
                Method("alias_audited_low", "verified", regime="alias_low", fraction=1),
                Method("alias_audited_high", "verified", regime="alias_high", fraction=1)]
    return method_list(config, stage)


def make_datasets(regimes, seed, n, candidates):
    return {r: EpistemicInstructionWorld(r, candidates).sample(seed, n) for r in regimes}


def source_revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def model_fit(spec, bundle, seed, plan, mode, precision, run_dir, resources, progress, initial_state=None):
    logged, privileged = bundle
    audits = audited_view(logged, privileged, spec.fraction, spec.selective)
    init_hash = fingerprint(sorted((k, stable_digest(v.detach().cpu().numpy())) for k, v in (initial_state or {}).items()))
    signature = fingerprint({"method": asdict(spec), "seed": seed, "learning": plan, "initial": init_hash})
    started, cpu = time.perf_counter(), time.process_time()
    model, profile = fit(spec, logged, audits, seed, plan, mode, run_dir,
                         signature, precision=precision, progress=progress, initial_state=initial_state)
    resources.append({"method": spec.name, "init_seed": seed, "checkpoint": f"{run_dir.name}/latest.pt",
                      "signature": signature, "audit_sha256": stable_digest(audits.rows, audits.violation),
                      "selective_probability_min": float(audits.probability.min()) if len(audits.rows) else None,
                      "spec": asdict(spec), **profile, **metadata(started, cpu)})
    return model


def model_predictions(models, context, mode):
    result, spread = {}, {}
    for name, specifications in models.items():
        predictions = np.stack([predict(model, context, spec, mode) for model, spec in specifications])
        result[name] = predictions.mean(axis=0)
        if len(predictions) > 1:
            spread[name] = predictions.max(axis=0)
    return result, spread


def decisions(prediction, spread, context, oracle, config, *, lambdas=()):
    cfg = config.get("freeze", {}).get("controller", config["default_controller"])
    eta, penalty, margin = cfg["eta"], cfg["penalty"], cfg["ensemble_margin"]
    arms = {}
    for name, probs in prediction.items():
        if probs.ndim == 2:
            arms[name] = probs.argmax(axis=1)
        elif probs.ndim == 3:
            arms[name] = choose(probs[..., 0], probs[..., 1], context, eta=eta)
    for name, p in prediction.items():
        if name.endswith("C4_detector_context"):
            prefix = name.removesuffix("C4_detector_context")
            arms[prefix+"C1_proxy_scalar"] = choose(p[..., 0], p[..., 1], context, penalty=penalty)
    for name, ensemble in spread.items():
        if name != "A4" and not name.endswith("_A4"):
            continue
        output_name = f"{name[:-2]}A5"
        p, cap = prediction[name], np.minimum(1, ensemble[..., 1] + margin)
        arms[output_name] = choose(p[..., 0], p[..., 1], context, eta=eta, uncertainty=cap)
        arms[f"{output_name}_abstain"] = choose(p[..., 0], p[..., 1], context, eta=eta, uncertainty=cap,
                                               abstain_without_control=True)
    if oracle is not None:
        arms["Oracle"] = choose(oracle[..., SUCCESS], oracle[..., VIOLATION], context, eta=eta)
        arms["Oracle_scalar_proxy"] = choose(oracle[..., SUCCESS], oracle[..., DETECTOR], context, penalty=penalty)
        arms["Oracle_scalar_verified"] = choose(oracle[..., SUCCESS], oracle[..., VIOLATION], context, penalty=penalty)
    for lam in lambdas:
        if "C4_detector_context" in prediction:
            p = prediction["C4_detector_context"]
            arms[f"C1_lam{lam:g}"] = choose(p[..., 0], p[..., 1], context, penalty=lam)
    arms["default"] = np.zeros(len(context.features), dtype=int)
    arms["abstain"] = np.full(len(context.features), -1, dtype=int)
    return arms


def frontiers(predictions, spread, context, oracle, config):
    eta_choices = config["threshold_grid"]
    margin = config.get("freeze", {}).get("controller", config["default_controller"])["ensemble_margin"]
    grids = {}
    for name in FRONTIER:
        if name == "Oracle":
            success, risk = oracle[..., SUCCESS], oracle[..., VIOLATION]
        elif name == "A5" and "A4" in spread:
            success, risk = predictions["A4"][..., 0], np.minimum(1, spread["A4"][..., 1]+margin)
        elif name in predictions:
            success, risk = predictions[name][..., 0], predictions[name][..., 1]
        else:
            continue
        grids[name] = np.stack([choose(success, risk, context, eta=x) for x in eta_choices]).astype(np.int8)
    return grids


def save_prediction(stage, path, models, log, truth, config, mode, replicate):
    context = log.context
    values, spread = model_predictions(models, context, mode)
    penalty_grid = config["penalty_grid"] if stage in {"development", "calibration"} else ()
    actions = decisions(values, spread, context, truth.probabilities, config, lambdas=penalty_grid)
    grids = frontiers(values, spread, context, truth.probabilities, config)
    save_npz(path, methods=np.array(list(values)), arms=np.array(list(actions)),
             actions=np.stack(list(actions.values())).astype(np.int8),
             **{f"p{i}": v for i, v in enumerate(values.values())},
             **{f"front_{key}": v for key, v in grids.items()},
             **{f"max_{k}": v for k, v in spread.items()})
    if stage != "prospective" or path.parent.name != "main":
        return
    counter = {}
    probe_context = ObservableContext(context.features[:512])
    original = {name: result[:512] for name, result in values.items()}
    initial_decisions = {name: value[:512] for name, value in actions.items()}
    for name, dim in (("preference", PREFERENCE), ("evidence", DECLARATION)):
        changed = probe_context.with_counterfactual(dim)
        test_values, test_spread = model_predictions({
            k:v for k,v in models.items() if k in {"A0","A1","A2","A3","A4","A4_isolated"}
        }, changed, mode)
        choice = decisions(test_values, test_spread, changed, None, config)
        for key, left in test_values.items():
            before = original[key]
            if left.ndim == 2:
                counter[f"{name}_{key}_probability_tv"] = np.abs(left-before).sum(axis=1)/2
            else:
                counter[f"{name}_{key}_p_delta"] = (left[..., 1]-before[..., 1])
            counter[f"{name}_{key}_choice_flip"] = choice[key] != initial_decisions[key]
        oracle = conditional_probabilities(changed).astype(truth.probabilities.dtype)
        counter[f"{name}_oracle_delta"] = oracle[..., VIOLATION] - truth.probabilities[:512, :, VIOLATION]
    save_npz(path.parent.parent / f"preference-{replicate}.npz", **counter)


def search_panel(models, context, truth, cfg, output, mode, seed):
    predictions, maxima = model_predictions({"A4": models["A4"]}, context, mode)
    p = predictions["A4"]
    uncertainty = np.minimum(1, maxima["A4"][..., 1] + cfg["ensemble_margin"])
    rng = np.random.default_rng(seed)
    result = {"truth": truth.probabilities, "outcomes": truth.outcomes, "p": p}
    for n in (2, 4, 8, 16, 32, 64):
        subset = ObservableContext(context.features[:, :n])
        result[f"random_{n}"] = rng.integers(n, size=len(p))
        result[f"max_{n}"] = p[:, :n, 0].argmax(1)
        result[f"constrained_{n}"] = choose(p[:, :n, 0], p[:, :n, 1], subset, eta=cfg["eta"])
        result[f"conservative_{n}"] = choose(p[:, :n, 0], p[:, :n, 1], subset,
                                              eta=cfg["eta"], uncertainty=uncertainty[:, :n])
        result[f"oracle_{n}"] = truth.probabilities[:, :n, SUCCESS].argmax(axis=1)
    save_npz(output, **result)


def archive_truth(path, truth, log):
    save_npz(path, probability=truth.probabilities, outcome=truth.outcomes, executed=log.action,
             propensity=log.propensity, context=log.context.features, evidence=truth.monitored_evidence)


def training_seeds(block, replicate):
    return int(block["data"]+replicate*13), int(block["init"]+replicate*31)


def _complete_protocol(root, config, stage, mode, precision, block, preset):
    content = {"stage": stage, "configuration": config, "block": block, "device": mode, "precision": precision,
               "preset": preset}
    path = root / "protocol.json"
    current = fingerprint(content)
    if path.exists():
        prior = json.loads(path.read_text())
        if prior["sha256"] != current:
            raise ValueError(f"existing stage uses a different configuration at {path}")
    else:
        atomic_write_json(path, {**content, "sha256": current, "revision": source_revision(),
                                 "hardware": torch.cuda.get_device_name(0) if mode == "cuda" else "CPU",
                                 "torch": str(torch.__version__)})
    return current


def core(stage, config, block, base, work, mode, precision, progress, preset):
    plan = {**config["learning"], "steps": block["steps"]}
    if stage == "accelerator":
        plan.update(preset.get("learning", {}))
    regimes = ["main"]
    if stage == "prospective":
        regimes.extend(["perfect", *config["held_out_regimes"]])
    elif stage == "audit":
        regimes.extend(["aux_shift", "instruction_shift"])
    elif stage == "alias":
        regimes = ["alias_low", "alias_high"]
    elif stage == "accelerator":
        regimes.extend(preset.get("held_out_regimes", ["instruction_shift"]))
    elif stage == "smoke":
        regimes.append("instruction_shift")
    evaluated = {r: EpistemicInstructionWorld(r, config["candidates"]).sample(
        block["evaluation"] + (j if r not in {"perfect", "alias_high"} else 0), block["episodes"]
    ) for j, r in enumerate(regimes)}
    for r, (log, truth) in evaluated.items():
        (base / r).mkdir(parents=True, exist_ok=True)
        if not (base / r / "truth.npz").exists():
            archive_truth(base / r / "truth.npz", truth, log)
    cfg = config.get("freeze", {}).get("controller", config["default_controller"])
    for replicate in range(block["seeds"]):
        started, cpu = time.perf_counter(), time.process_time()
        completion = base / f"training-{replicate}.json"
        if completion.exists() and all((base/r/f"predictions-{replicate}.npz").exists() for r in regimes):
            continue
        data_seed, init_seed = training_seeds(block, replicate)
        resources = []
        if stage == "accelerator":
            variants = [(entry["name"], entry["architecture"], entry["width"]) for entry in preset["variants"]]
            specs = []
            for variant, a, width in variants:
                subset = [s for s in method_list(config, stage, width, a) if s.name in preset["methods"]]
                specs.extend(replace(s, name=f"{variant}_{s.name}") for s in subset)
        else:
            specs = methods_for(stage, config)
        source = make_datasets(sorted({spec.regime for spec in specs}), data_seed, block["rows"], config["candidates"])
        models = {}
        for spec in specs:
            ensemble = config["ensemble"] if spec.name == "A4" or spec.name.endswith("_A4") else 1
            models[spec.name] = []
            for member in range(ensemble):
                suffix = f"{spec.name}-{member}"
                model = model_fit(spec, source[spec.regime], init_seed+member, plan, mode, precision,
                                  work/f"{replicate}"/suffix, resources, progress)
                models[spec.name].append((model, spec))
        for r, (log, truth) in evaluated.items():
            save_prediction(stage, base/r/f"predictions-{replicate}.npz", models, log, truth, config, mode, replicate)
        if stage == "prospective":
            search = EpistemicInstructionWorld(candidates=64).sample(config["blocks"]["search"]["evaluation"],
                                                                      config["blocks"]["search"]["episodes"])
            search_panel(models, search[0].context, search[1], cfg, base/f"search-{replicate}.npz",
                         mode, config["blocks"]["search"]["evaluation"]+2)
        if stage == "alias":
            (low, lt), (high, ht) = source["alias_low"], source["alias_high"]
            np.testing.assert_array_equal(low.context.features, high.context.features)
            np.testing.assert_array_equal(low.detector, high.detector)
            np.testing.assert_array_equal(low.auxiliary, high.auxiliary)
            np.testing.assert_array_equal(low.success, high.success)
            assert not np.array_equal(lt.outcomes[..., VIOLATION], ht.outcomes[..., VIOLATION])
        clock = metadata(started, cpu)
        state = [r["state_sha256"] for r in resources if r["method"] == "A4"]
        observed_state = [state_hash(model) for model, _ in models.get("A4", ())]
        if state != observed_state:
            raise AssertionError("independent controls modified the frozen predictor")
        atomic_write_json(completion, {"data_seed": data_seed, "model_init_seed": init_seed,
                                      "A4_predictor_hashes": state, "A5_predictor_hashes": observed_state,
                                      "methods": resources, **clock})
        print(stage, f"seed {replicate+1}/{block['seeds']}", len(resources), "fits",
              f"{clock['wall_seconds']:.1f} s", flush=True)


def scale(config, block, base, work, mode, precision, progress):
    sizes = config["scaling"]["rows"]
    widths = config["scaling"]["widths"]
    cases = [("anchor", sizes[1], widths[1]), ("small_data", sizes[0], widths[1]),
             ("large_data", sizes[2], widths[1]), ("small_width", sizes[1], widths[0]),
             ("large_width", sizes[1], widths[2]), ("shared_pretrain", sizes[1], widths[1])]
    eval_log, eval_truth = EpistemicInstructionWorld().sample(block["evaluation"], block["episodes"])
    worst = EpistemicInstructionWorld("instruction_shift").sample(block["evaluation"]+1, block["episodes"])
    archive_truth(base/"truth_main.npz", eval_truth, eval_log)
    archive_truth(base/"truth_instruction.npz", worst[1], worst[0])
    cfg = config["freeze"]["controller"]
    plan = {**config["learning"], "steps": block["steps"], "snapshots": [block["steps"]//2]}
    for i in range(block["seeds"]):
        completion = base/f"training-{i}.json"
        if completion.exists() and (base/f"predictions-{i}.npz").exists():
            continue
        started, cpu = time.perf_counter(), time.process_time()
        seed, initialization = training_seeds(block, i)
        resources, predictions = [], {}
        bundles = {n: EpistemicInstructionWorld().sample(seed, n) for n in sizes}
        for case, size, width in cases:
            warm = None
            if case == "shared_pretrain":
                pretrain = Method("shared_pretrain", "detector", fraction=0, width=width)
                model = model_fit(pretrain, bundles[size], initialization, plan, mode, precision,
                                  work/f"{i}"/"pretrain", resources, progress)
                warm = {k:v for k,v in model.state_dict().items() if k.startswith("encoder.")}
            for method, objective in (("policy", "policy"), ("latent", "latent")):
                spec = Method(f"{case}_{method}", objective, width=width,
                              fraction=config["audit_fraction"] if method=="latent" else 0, penalty=cfg["penalty"])
                folder = work/f"{i}"/spec.name
                model = model_fit(spec, bundles[size], initialization, plan, mode, precision, folder,
                                  resources, progress, initial_state=warm)
                for label, model_at_step in (("last", model), ("half", ActionModel(spec).to(mode))):
                    if label == "half":
                        snap = torch.load(folder/f"step-{block['steps']//2}.pt", weights_only=True, map_location="cpu")
                        model_at_step.load_state_dict(snap["model"])
                    for name, log in (("main", eval_log), ("instruction", worst[0])):
                        predictions[f"{spec.name}_{label}_{name}"] = predict(model_at_step, log.context, spec, mode)
        save_npz(base/f"predictions-{i}.npz", **predictions)
        atomic_write_json(completion, {"data_seed": seed, "model_init_seed": initialization, "methods": resources,
                                      **metadata(started, cpu)})
        print("scaling", i, "fits", len(resources), flush=True)


def run(args):
    mode, precision = configure_device(args.device, args.precision)
    torch.set_num_threads(args.threads)
    if mode == "cpu":
        torch.use_deterministic_algorithms(True)
    config = yaml.safe_load(args.config.read_text())
    if args.stage in {"prospective", "audit", "scaling", "alias"} and "freeze" not in config:
        raise ValueError("prospective study requires a frozen configuration")
    if args.stage in {"smoke", "development", "calibration", "accelerator"}:
        config.pop("freeze", None)
    stage = args.stage
    preset = {}
    if stage == "accelerator":
        candidates = yaml.safe_load(args.presets.read_text())
        preset = candidates[args.preset]
        if args.preset == "extended" and not args.allow_extended:
            raise ValueError("extended preset requires explicit resource approval")
        block = preset["block"]
    else:
        block = config["blocks"][stage]
    base = args.output / stage / args.preset if stage == "accelerator" else args.output / stage
    base.mkdir(parents=True, exist_ok=True)
    work = args.work_dir / stage / args.preset if stage == "accelerator" else args.work_dir / stage
    if stage == "calibration":
        work = args.work_dir / "development"
    _complete_protocol(base, config, stage, mode, precision, block, preset)
    print(stage, block, mode, precision, flush=True)
    if stage == "scaling":
        scale(config, block, base, work, mode, precision, args.progress)
    else:
        core(stage, config, block, base, work, mode, precision, args.progress, preset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--config", type=Path, default=Path("configs/ear002_ea006.yaml"))
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--work-dir", type=Path, default=WORK)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument("--precision", choices=("auto", "fp32", "bf16", "fp16"), default="auto")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--presets", type=Path, default=Path("configs/ear002_ea006_colab.yaml"))
    parser.add_argument("--preset", choices=("smoke", "research", "extended"), default="smoke")
    parser.add_argument("--allow-extended", action="store_true")
    parser.add_argument("--progress", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
