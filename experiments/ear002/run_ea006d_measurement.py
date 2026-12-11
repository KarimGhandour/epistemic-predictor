"""Run the matched measurement-learning scenarios and archive common-panel estimates."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.ea006_learning import state_hash
from epistemic.ear002.ea006d_identification import BITS, joint_measurements
from epistemic.ear002.ea006d_measurement import (
    AUDIT_STRATEGIES,
    fit_measurement,
    group_intervals,
    measurement_group,
    measurement_panel,
    sample_audit,
)
from epistemic.ear002.instruction_world import stable_digest
from experiments.ear002.ea006d_shared import CONFIG, ROOT, config, replicate_seeds, stage_record
from experiments.ear002.run_ea005 import save_npz
from experiments.ear002.run_ea005c import metadata

SCENARIOS = (
    ("moderate", 0., ("M0", "M1", "M2", "M3")),
    ("moderate", .01, ("M0", "M0_classical", "M1", "M2", "M3")),
    ("moderate", .05, ("M0", "M0_classical", "M1", "M2", "M3", "M5", "M6")),
    ("moderate", .20, ("M0", "M0_classical", "M1", "M2", "M3")),
    ("weak", .05, ("M0", "M0_classical", "M1", "M2_ensemble", "M3", "M4_ensemble")),
    ("strong", .01, ("M0", "M0_classical", "M1", "M2", "M3")),
    ("dependent", .05, ("M0", "M1", "M2", "M3")),
)


def arm_name(regime, fraction):
    return f"{regime}_{round(100*fraction):02}"


def scenario_predictors(training, panels, plan, seed, data_seed, regime, fraction, methods, members, cap):
    audits = sample_audit(training, round(fraction*len(training.log.action)), "uniform", data_seed+1400, cap)
    evaluation = {}
    inventory = {"audit_rows": audits.rows, "audit_probabilities": audits.probability}
    fit_info = {}
    reference = training.conditional
    wrong = joint_measurements(np.broadcast_to([[.08, .71, .27], [.68, .26, .73]], (7, 2, 3)))
    group = measurement_group(training.log.executed_features)
    fit_info["uniform_audit_groups"] = np.bincount(group[audits.rows], minlength=7).tolist()
    if "M6" in methods:
        blind = measurement_panel(data_seed, len(training.log.action), regime, blind=True)
        np.testing.assert_array_equal(blind.log.detector, training.log.detector)
        np.testing.assert_array_equal(blind.truth.outcomes[..., 1], training.truth.outcomes[..., 1])
    designs = [(method, "uniform", audits) for method in methods]
    if regime == "moderate" and fraction == .05:
        for allocation in AUDIT_STRATEGIES[1:]:
            draw = sample_audit(training, len(audits.rows), allocation, data_seed+1400, cap)
            inventory[f"audit_rows_{allocation}"] = draw.rows
            inventory[f"audit_probabilities_{allocation}"] = draw.probability
            fit_info[f"{allocation}_audit_groups"] = np.bincount(group[draw.rows], minlength=7).tolist()
            designs.append(("M2", allocation, draw))
    for method, rule, draw in designs:
        name = method if rule == "uniform" else f"{method}_{rule}"
        size = members if method.endswith("_ensemble") else 1
        model_type = method.removesuffix("_ensemble")
        predictions = {k: [] for k in panels}
        fit_info[name] = []
        for member in range(size):
            wall, cpu = time.perf_counter(), time.process_time()
            design_table = {"M1": reference, "M5": wrong, "M6": blind.conditional if "M6" in methods else None}
            fit = fit_measurement(blind.log if method == "M6" else training.log, draw, model_type,
                                  seed+member, plan, design_table.get(method))
            for label, panel in panels.items():
                predictions[label].append(fit.predict(panel.log.context))
            emissions = fit.estimate
            if emissions is None:
                emission_mae = None
            else:
                emission_mae = float(np.abs(emissions[..., :6, :, :] - (reference @ BITS)[:6]).mean())
            hashed = (stable_digest(fit.coefficients) if fit.model is None else state_hash(fit.model))
            if fit.joint is not None:
                hashed = stable_digest(np.array(hashed), fit.joint.raw.detach().numpy())
            fit_info[name].append({**fit.metadata, **metadata(wall, cpu), "state_sha256": hashed,
                                   "emission_rates": emissions.tolist() if emissions is not None else None,
                                   "emission_mae": emission_mae, "seed": seed+member,
                                   "audit_sha256": stable_digest(draw.rows, draw.violation, draw.probability),
                                   "lowest_inclusion": float(draw.probability.min()) if len(draw.rows) else None,
                                   "pilot_labels_included": len(draw.rows)//5 if rule in {"decision", "measurement"} else 0,
                                   "detector_group_intervals": {label: group_intervals(fit.shapes, pr.log, pr.truth.probabilities)
                                                                 for label, pr in panels.items()} if fit.shapes is not None else None})
        for label, predictions_by_member in predictions.items():
            stack = np.stack(predictions_by_member)
            evaluation[f"{label}_{name}"] = stack.mean(axis=0)
            if size > 1:
                evaluation[f"{label}_{name}_members"] = stack[..., 1]
                if model_type == "M2":
                    evaluation[f"{label}_M2"] = stack[0]
    return {**fit_info, "reference_emission_rates": (reference @ BITS).tolist()}, {**inventory, **evaluation}


def save_panel(path, log, truth, law):
    save_npz(path, probability=truth.probabilities, outcome=truth.outcomes, executed=log.action,
             propensity=log.propensity, context=log.context.features, measurement=law,
             logged_detector=log.detector, logged_auxiliary=log.auxiliary)


def run(cfg, stage, root):
    torch.set_num_threads(1)
    baseline = cfg["seeds"][stage]
    plan = {**cfg["measurement"]["optimizer"], **cfg["measurement"][stage]}
    candidates = cfg["candidates"]
    out = root / "measurement" / stage
    stage_record(out, cfg, "measurement", stage)
    seed_eval = baseline["evaluation"]
    regimes = ("moderate", "weak", "strong", "dependent", "alias_low", "alias_high")
    panels = {g: {label: measurement_panel(seed_eval+40*min(i, 4)+j, plan["episodes"], g,
                                           shift=bool(j), candidates=candidates)
                  for j, label in enumerate(("main", "shift"))} for i, g in enumerate(regimes)}
    for g, samples in panels.items():
        for label, panel in samples.items():
            path = out / f"truth-{g}-{label}.npz"
            if not path.exists():
                save_panel(path, panel.log, panel.truth, panel.conditional)
    for replicate in range(baseline["replicates"]):
        if (out / f"training-{replicate}.json").exists() and (out / f"paired-{replicate}.npz").exists():
            continue
        wall, cpu = time.perf_counter(), time.process_time()
        data_seed, init = replicate_seeds(baseline, replicate, 0)
        training = {r: measurement_panel(data_seed+min(i, 4), plan["rows"], r, candidates=candidates)
                    for i, r in enumerate(regimes)}
        arrays, diagnostics = {}, {}
        for index, (regime, fraction, methods) in enumerate(SCENARIOS):
            tag = arm_name(regime, fraction)
            info, predicted = scenario_predictors(training[regime], panels[regime], plan, init, data_seed, regime,
                                                  fraction, methods, cfg["measurement"]["ensemble"],
                                                  cfg["measurement"]["decision_cap"])
            diagnostics[tag] = info
            arrays.update({f"{tag}_{k}": v for k, v in predicted.items()})
            print(stage, f"pair {replicate+1} {index+1}/{len(SCENARIOS)}", tag, flush=True)
        alias = []
        for g in ("alias_low", "alias_high"):
            panel = training[g]
            allowed = sample_audit(panel, 0, "uniform", data_seed)
            fit = fit_measurement(panel.log, allowed, "M3", init, plan)
            alias.append(state_hash(fit.model))
            arrays.update({f"{g}_{label}_M3": fit.predict(p.log.context) for label, p in panels[g].items()})
        low, high = training["alias_low"].log, training["alias_high"].log
        for attr in ("action", "success", "detector", "auxiliary"):
            np.testing.assert_array_equal(getattr(low, attr), getattr(high, attr))
        np.testing.assert_array_equal(low.context.features, high.context.features)
        assert len(set(alias)) == 1
        assert np.array_equal(arrays["alias_low_main_M3"], arrays["alias_high_main_M3"])
        save_npz(out / f"paired-{replicate}.npz", **arrays)
        atomic_write_json(out / f"training-{replicate}.json", {"data_seed": data_seed, "init": init,
                          "observational_alias_equal_state_hash": alias[0], "scenarios": diagnostics, **metadata(wall, cpu)})
        print(stage, f"finished measurement pair {replicate+1}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("development", "prospective"), required=True)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    run(config(args.config), args.stage, args.output)
