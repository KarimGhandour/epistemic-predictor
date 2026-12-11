"""Calibrate one-step operating points before scoring prospective counterfactual outcomes."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.ea006_control import choose, selected
from epistemic.ear002.ea006_learning import Method, atomic_checkpoint, fit, state_hash
from epistemic.ear002.ea006d_utility import (
    crossfit_nuisance,
    fit_outcome,
    fit_policy,
    operating_point,
    outcome_predictions,
    policy_scores,
)
from epistemic.ear002.instruction_world import (
    EpistemicInstructionWorld,
    audited_view,
    stable_digest,
)
from experiments.ear002.ea006d_shared import (
    CONFIG,
    ROOT,
    WORK,
    config,
    replicate_seeds,
    stage_record,
)
from experiments.ear002.run_ea005 import save_npz
from experiments.ear002.run_ea005c import fingerprint, metadata
from experiments.ear002.run_ea006_offline import archive_truth


def train_models(log, truth, plan, init, work, penalties):
    verified = audited_view(log, truth, 1.)
    sparse = audited_view(log, truth, .05)
    empty = audited_view(log, truth, 0.)
    record = {}

    def train(name, function, budget, *args):
        start, cpu = time.perf_counter(), time.process_time()
        model = function(*args)
        hashed = state_hash(model)
        atomic_checkpoint(work/f"{name}.pt", {"model": model.state_dict(), "state_sha256": hashed})
        record[name] = {**metadata(start, cpu), "parameters": sum(x.numel() for x in model.parameters()),
                        "unique_verified_rows": len(budget.rows), "audit_sha256": stable_digest(budget.rows, budget.violation),
                        "optimizer_steps": plan["steps"], "state_sha256": hashed, "checkpoint": f"{name}.pt"}
        return model

    nuisance_plan = {**plan, "steps": plan["nuisance_steps"]}
    start, cpu = time.perf_counter(), time.process_time()
    nuisance, fold_id, fitted = crossfit_nuisance(log, verified, init, nuisance_plan)
    durations = metadata(start, cpu)
    for i, (model, used) in enumerate(fitted):
        name = f"nuisance-{i}"
        hashed = state_hash(model)
        atomic_checkpoint(work/f"{name}.pt", {"model": model.state_dict(), "state_sha256": hashed})
        assert not np.intersect1d(used, np.flatnonzero(fold_id == i)).size
        record[name] = {"parameters": sum(x.numel() for x in model.parameters()), "optimizer_steps": nuisance_plan["steps"],
                        "unique_verified_rows": len(used), "audit_sha256": stable_digest(used, verified.violation[used]),
                        "held_out_rows_sha256": stable_digest(np.flatnonzero(fold_id == i)),
                        "state_sha256": hashed, "checkpoint": f"{name}.pt"}
    record["nuisance_total"] = durations
    policies = {
        "R_proxy_ips": train("R_proxy_ips", fit_policy, empty, log, empty, "D", init, plan, penalties),
        "R_verified_ips": train("R_verified_ips", fit_policy, verified, log, verified, "H", init, plan, penalties),
        "R_verified_dr": [train(f"R_verified_dr_{i}", fit_policy, verified, log, verified, "H", init+i, plan, penalties, nuisance)
                          for i in range(3)],
    }
    predictors = {"P_detector": train("P_detector", fit_outcome, empty, log, empty, "D", init, plan),
                  "P_verified": [train(f"P_verified_{i}", fit_outcome, verified, log, verified, "H", init+i, plan)
                                 for i in range(3)]}
    signed = {"lr": plan["lr"], "weight_decay": plan["weight_decay"], "steps": plan["steps"],
              "batch": plan["batch"], "accumulate": 1, "report_every": plan["steps"]}
    latent = []
    for i in range(3):
        spec = Method("A4_known", "latent", fraction=.05, width=plan["width"])
        start, cpu = time.perf_counter(), time.process_time()
        model, profile = fit(spec, log, sparse, init+i, signed, "cpu", work/f"A4-{i}", fingerprint(signed))
        record[f"A4_{i}"] = {**profile, **metadata(start, cpu), "unique_verified_rows": len(sparse.rows),
                             "observations": "simulator calibrated D/E laws",
                             "audit_sha256": stable_digest(sparse.rows, sparse.violation), "checkpoint": f"A4-{i}/latest.pt"}
        latent.append(model.eval())
    predictors["P_latent"] = latent
    return policies, predictors, record, fold_id, sparse.rows


def choices_for_panel(observable, privileged, policies, predictors, penalties, thresholds):
    out, pred = {}, {}
    for name, method in policies.items():
        if isinstance(method, list):
            score = np.stack([policy_scores(model, observable, penalties) for model in method])
            p = np.exp(score - score.max(-1, keepdims=True))
            p /= p.sum(-1, keepdims=True)
            out[name] = p[0].argmax(-1)
            out[f"{name}_ensemble"] = p.mean(0).argmax(-1)
        else:
            out[name] = policy_scores(method, observable, penalties).argmax(-1)
    for name, method in predictors.items():
        aggregate = isinstance(method, list)
        values = np.stack([outcome_predictions(m, observable) for m in method]) if aggregate else outcome_predictions(method, observable)[None]
        frozen = values.mean(0)
        pred[f"{name}_single"] = values[0]
        pred[f"{name}_members"] = values[..., 1]
        if aggregate:
            pred[f"{name}_ensemble"] = frozen
        out[f"{name}_scalar"] = np.stack([choose(values[0, ..., 0], values[0, ..., 1], observable, penalty=weight) for weight in penalties])
        out[f"{name}_constrained"] = np.stack([choose(values[0, ..., 0], values[0, ..., 1], observable, eta=t) for t in thresholds])
        if aggregate:
            out[f"{name}_scalar_ensemble"] = np.stack([choose(frozen[..., 0], frozen[..., 1], observable, penalty=weight) for weight in penalties])
            out[f"{name}_mean"] = np.stack([choose(frozen[..., 0], frozen[..., 1], observable, eta=t) for t in thresholds])
            out[f"{name}_upper"] = np.stack([choose(frozen[..., 0], frozen[..., 1], observable, eta=t, uncertainty=values[..., 1].max(0))
                                             for t in thresholds])
    expected = privileged.probabilities
    for target, col in (("verified", 1), ("detector", 2)):
        out[f"Oracle_{target}_scalar"] = np.stack([choose(expected[..., 0], expected[..., col], observable, penalty=weight) for weight in penalties])
    out["Oracle_constrained"] = np.stack([choose(expected[..., 0], expected[..., 1], observable, eta=t) for t in thresholds])
    out["Default"] = np.zeros((1, len(expected)), dtype=np.int8)
    out["Abstain"] = np.full((1, len(expected)), -1, dtype=np.int8)
    return {name: arr.astype(np.int8) for name, arr in out.items()}, pred


def operational(values, actions):
    return np.stack([selected(values, row) for row in actions])


def calibration_records(actions_by_arm, factual, utility_targets, risk_targets):
    by_arm = {}
    for name, actions in actions_by_arm.items():
        outcomes = operational(factual, actions).mean(axis=1)
        utility = outcomes[:, 0]-outcomes[:, 3]
        risk = outcomes[:, 1]
        by_arm[name] = {
            "calibration_grid": {"utility": utility.tolist(), "risk": risk.tolist()},
            "utility": {f"{value:g}": operating_point(utility, value, risk) for value in utility_targets},
            "risk": {f"{value:g}": operating_point(risk, value, -utility) for value in risk_targets},
        }
    return by_arm


def run(cfg, stage, root, work):
    torch.set_num_threads(1)
    block = cfg["seeds"][stage]
    section = cfg["utility"]
    plan = {**section["optimizer"], **section.get(stage, section["development"])}
    penalty, threshold = section["penalties"], section["risk_thresholds"]
    candidates = cfg["candidates"]
    out = root/"utility"/stage
    stage_record(out, cfg, "utility", stage)
    work = work/"utility"/stage
    cal_log, cal_truth = EpistemicInstructionWorld(candidates=candidates).sample(block["calibration"]+2000, plan["calibration_rows"])
    # All candidates' sampled outcomes are observed on this dedicated laboratory calibration panel.
    archive_truth(out/"calibration.npz", cal_truth, cal_log)
    panels = {name: EpistemicInstructionWorld(name, candidates=candidates).sample(block["evaluation"]+2000+i, plan["episodes"])
              for i, name in enumerate(("main", "instruction_shift"))}
    for name, (log, truth) in panels.items():
        archive_truth(out/f"truth-{name}.npz", truth, log)
    for j in range(block["replicates"]):
        if (out/f"training-{j}.json").exists() and (out/f"paired-{j}.npz").exists():
            continue
        start, cpu = time.perf_counter(), time.process_time()
        data_seed, init = replicate_seeds(block, j, 2000)
        log, truth = EpistemicInstructionWorld(candidates=candidates).sample(data_seed, plan["rows"])
        policies, estimators, records, folds, sparse = train_models(log, truth, plan, init, work/f"pair-{j}", penalty)
        state_before = [state_hash(m) for m in estimators["P_verified"]]
        cal_choice, _ = choices_for_panel(cal_log.context, cal_truth, policies, estimators, penalty, threshold)
        calibrated = calibration_records(cal_choice, cal_truth.outcomes, section["utility_targets"], section["risk_targets"])
        atomic_write_json(out/f"operating-points-{j}.json", calibrated)
        arrays = {"crossfit_fold": folds, "sparse_audit_rows": sparse,
                  **{f"cal_{name}": data for name, data in cal_choice.items()}}
        for label, (log_eval, truth_eval) in panels.items():
            actions, p = choices_for_panel(log_eval.context, truth_eval, policies, estimators, penalty, threshold)
            arrays.update({f"{label}_actions_{name}": value for name, value in actions.items()})
            arrays.update({f"{label}_predict_{name}": value for name, value in p.items()})
        after = [state_hash(m) for m in estimators["P_verified"]]
        if state_before != after:
            raise AssertionError("same-predictor decision comparison changed predictor weights")
        save_npz(out/f"paired-{j}.npz", **arrays)
        atomic_write_json(out/f"training-{j}.json", {"data_seed": data_seed, "init": init, "fit_records": records,
                          "identical_verified_predictor_hashes_across_controllers": state_before,
                          "unique_training_labels_acquired": plan["rows"],
                          "observed_calibration_candidate_outcomes": int(cal_truth.outcomes.shape[0]*candidates),
                          **metadata(start, cpu)})
        selected_point = str(section["utility_targets"][1])
        active = [calibrated[name]["utility"][selected_point]["reachable"] for name in ("P_verified_constrained", "R_verified_dr")]
        print(stage, f"utility pair {j+1}", f"primary-region support {active}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("development", "development_utility", "development_dense", "prospective"), required=True)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--work-dir", type=Path, default=WORK)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    run(config(args.config), args.stage, args.output, args.work_dir)
