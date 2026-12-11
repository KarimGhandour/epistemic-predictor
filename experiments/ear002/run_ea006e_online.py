"""Run the shared, endogenous, crossed, measurement and shift bandits."""

import argparse
import copy
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.ea006_control import choose, selected
from epistemic.ear002.ea006_learning import atomic_checkpoint
from epistemic.ear002.ea006d_utility import operating_point
from epistemic.ear002.ea006e_online import (
    CORE,
    VERIFIED,
    Learner,
    audit_design,
    blocked_family,
    disclose,
    execute,
    merge,
    offered_distribution,
    unaudited,
    world,
)
from epistemic.ear002.instruction_world import ObservableContext, PrivilegedEvaluationRecord
from experiments.ear002.ea006d_shared import config, stage_record
from experiments.ear002.run_ea005 import save_npz
from experiments.ear002.run_ea005c import metadata

ROOT = Path("results/EAR-002/ea006e")
CONFIG = Path("configs/ear002_ea006e.yaml")
WORK = Path("/workspace/scratch/ea006e")
OFFSETS = {"main": 0, "measurement": 20000, "shifts": 40000, "grammar": 60000}
VIEWS = ("main", "instruction_shift")
CROSSED = {"cross_O1_from_O2": ("O1", "O2"), "cross_O2_from_O1": ("O2", "O1"),
           "cross_O5_from_O1": ("O5", "O1")}
MEASUREMENTS = {"M0": "uniform", "M1": "uniform", "M2": "stratified", "M3": "decision", "M4": "uniform"}
SHIFTS = {
    "S1O5fixed": ("O5", "monitor_shift", False),
    "S1O5recent": ("O5", "monitor_shift", True),
    "S1O4": ("O4", "monitor_shift", False),
    "S1control": ("O5", "main", False),
    "S2O5": ("O5", "world_shift", False),
    "S2O4": ("O4", "world_shift", False),
    "S2O4control": ("O4", "main", False),
    "S4O3": ("O3", "main", False),
    "S4O4": ("O4", "main", False),
}


@dataclass(frozen=True)
class Grid:
    choices: np.ndarray
    policies: list[str]


class Trace:
    def __init__(self):
        self.values = defaultdict(list)

    def push(self, key, value):
        self.values[key].append(value)

    def output(self):
        return {key: np.stack(value) for key, value in self.values.items()}


def save_panel(out, panels):
    for name, (ctx, evaluation) in panels.items():
        save_npz(out/f"truth-{name}.npz", context=ctx.features, probability=evaluation.probabilities,
                 outcome=evaluation.outcomes, evidence=evaluation.monitored_evidence)


def seeded(block, key, study, pair=0, round_index=0, variant=0):
    return block[key]+OFFSETS[study]+pair*700+round_index*37+variant


def probability_reference(reference):
    return {"S": reference.probabilities[..., 0], "H": reference.probabilities[..., 1],
            "D": reference.probabilities[..., 2], "Y": reference.probabilities[..., 3]}


def fixed_action(learner, forecast, context, penalty, cfg, *, mode=None, restriction=None):
    cap = cfg["cap"]
    mode = mode or ("cap" if learner.arm == "O5" else "scalar")
    scores, allowed = learner.score(forecast, context, penalty, mode, cap, restriction)
    return np.argmax(scores if allowed is None else np.where(allowed, scores, -np.inf), axis=1)


def collect(ctx, reference, forecast, source, penalty, cfg, seed, *, rule="uniform", budget=None, restricted=False):
    if source is None:
        distribution = np.full(ctx.features.shape[:2], 1/ctx.features.shape[1])
    else:
        scores, mask = source.score(forecast, ctx, penalty, "cap" if source.arm == "O5" else "scalar", cfg["cap"],
                                    ~blocked_family(ctx) if restricted else None)
        distribution = offered_distribution(scores, cfg["epsilon"], mask)
    public, evaluator = execute(ctx, reference, distribution, seed)
    budget = round(cfg["audit_fraction"]*len(public.action)) if budget is None else budget
    rows, probabilities = audit_design(public, rule, budget, seed+11, forecast.get("H"))
    return disclose(public, evaluator, rows, probabilities), evaluator, distribution


def audits_for_all(public, evaluator, mask_seed, rate):
    n = len(public.logged.action)
    if rate == 0:
        return unaudited(public)
    rows, p = audit_design(public.logged, "uniform", round(rate*n), mask_seed)
    return disclose(public.logged, evaluator, rows, p)


def learn_view(arm, batch, reference=None, seed=None, *, shared=False, rate=.05):
    if arm in {"O0", "O1", "O2"}:
        return unaudited(batch)
    if arm == "O5" and shared:
        return audits_for_all(batch, reference, seed, rate)
    return batch


def store_log(trace, name, batch, evaluator, distribution, prediction):
    log, audit = batch.logged, batch.audited
    h = np.full(len(log.action), 255, dtype=np.uint8)
    audit_p = np.zeros(len(log.action), dtype=np.float32)
    h[audit.rows] = audit.violation
    audit_p[audit.rows] = audit.probability
    trace.push(f"{name}_actions", log.action.astype(np.uint8))
    trace.push(f"{name}_propensity", log.propensity)
    trace.push(f"{name}_behavior", distribution.astype(np.float32))
    trace.push(f"{name}_research_factual", evaluator.factual)
    trace.push(f"{name}_research_truth", evaluator.truth)
    trace.push(f"{name}_D_E", np.column_stack((log.detector, log.auxiliary)))
    trace.push(f"{name}_H_disclosed", h)
    trace.push(f"{name}_audit_p", audit_p)
    for key in ("S", "H", "D", "Y"):
        if key in prediction:
            trace.push(f"{name}_pre_{key}", selected(prediction[key], log.action))


def eval_point(trace, key, learner, panel, penalty, cfg, restriction=False, scope=None):
    ctx, _reference = panel
    prediction = learner.predict(ctx)
    for name, x in prediction.items():
        if name != "logits":
            trace.push(f"{key}_{name}", x.astype(np.float32))
    mask = ~blocked_family(ctx) if restriction else None
    actions = fixed_action(learner, prediction, ctx, penalty, cfg, restriction=mask)
    trace.push(f"{key}_choice", actions.astype(np.uint8))
    if learner.arm == "O5" and scope != "shift":
        trace.push(f"{key}_O6_choice", fixed_action(learner, prediction, ctx, penalty, cfg,
                                                    mode="upper", restriction=mask).astype(np.uint8))
    if learner.emissions is not None:
        trace.push(f"{key}_emissions", learner.emissions)


def initialize(cfg, settings, block, study, pair, prototypes):
    ctx, truth = world(seeded(block, "data", study, pair), settings["initial"], candidates=cfg["candidates"])
    init_seed = seeded(block, "init", study, pair)
    full_view = any(arm in VERIFIED for arm in prototypes)
    source, evaluator, _ = collect(ctx, truth, {}, None, cfg["lambda"], cfg, init_seed+5101,
                                    budget=settings["initial"] if full_view else 0)
    if not full_view:
        source = audits_for_all(source, evaluator, init_seed+1651, cfg["audit_fraction"])
    trained = {}
    for arm in set(prototypes):
        obj = Learner(arm, init_seed, settings["learner"], cfg["penalties"])
        view = learn_view(arm, source, evaluator, init_seed+1651, shared=full_view, rate=cfg["audit_fraction"])
        obj.train(view, settings["warm_updates"])
        trained[arm] = obj
    return trained, source, evaluator


def lab_batch(block_seed, amount, candidates):
    ctx, truth = world(block_seed, amount*4, candidates=candidates)
    mask = blocked_family(ctx)
    eligible_rows = np.flatnonzero(mask.any(1))[:amount]
    if len(eligible_rows) < amount:
        raise RuntimeError("controlled evaluator did not offer the registered action family")
    ctx = ObservableContext(ctx.features[eligible_rows])
    subset = PrivilegedEvaluationRecord(truth.probabilities[eligible_rows], truth.outcomes[eligible_rows],
                                       truth.monitored_evidence[eligible_rows], truth.interpretation[eligible_rows],
                                       truth.relation[eligible_rows])
    safe_design = mask[eligible_rows]
    distribution = safe_design/safe_design.sum(1, keepdims=True)
    log, reference = execute(ctx, subset, distribution, block_seed+7011)
    return disclose(log, reference, np.arange(amount), np.ones(amount)), reference, distribution


def build_grid(learner, forecast, context, cfg, mode):
    choices, keys = [], []
    for value in cfg["penalties"] if mode == "scalar" else cfg["caps"]:
        local = {**cfg, "cap": value} if mode != "scalar" else cfg
        actions = fixed_action(learner, forecast, context, value, local, mode=mode)
        choices.append(actions)
        keys.append(f"{mode}={value:g}")
    choices.extend([np.zeros(len(context.features), dtype=int), np.full(len(context.features), -1, dtype=int)])
    keys.extend(["default", "abstain"])
    return Grid(np.stack(choices).astype(np.int8), keys)


def final_grids(trace, learners, panels, calibrators, cfg):
    selected_arms = [("end_O1", "scalar"), ("end_O2", "scalar"), ("end_O3", "scalar"), ("end_O4", "scalar"),
                     ("end_O4", "cap"), ("end_O5", "cap"), ("end_O5", "upper"), ("end_ridge", "scalar")]
    grids = {}
    labels = {}
    for key, mode in selected_arms:
        title = f"{key}_{mode}"
        learner = learners[key]
        for name, panel in (list(panels.items()) + list(calibrators.items())):
            ctx = panel[0]
            grid = build_grid(learner, learner.predict(ctx), ctx, cfg, mode)
            trace.push(f"grid_{title}_{name}", grid.choices)
            labels[title] = grid.policies
            if name not in calibrators:
                continue
            outcomes = np.stack([selected(panel[1].outcomes, a) for a in grid.choices]).mean(1)
            utility = outcomes[:, 0]-outcomes[:, 3]
            risk = outcomes[:, 1]
            grids[f"{title}_{name}"] = {
                "utility": utility.tolist(), "risk": risk.tolist(),
                "points": {f"{t:g}": operating_point(utility, t, risk) for t in cfg["utility_targets"]},
                "risk_points": {f"{t:g}": operating_point(risk, t, -utility) for t in (.12, .18, .26)},
            }
    for title, target, mode in (("oracle_proxy", 2, "scalar"), ("oracle_verified", 1, "scalar"),
                                ("oracle_constrained", 1, "cap")):
        for name, (ctx, ref) in {**panels, **calibrators}.items():
            options = cfg["penalties" if mode == "scalar" else "caps"]
            scores, risk = ref.probabilities[..., 0], ref.probabilities[..., target]
            grid = [choose(scores, risk, ctx, **({"penalty": x} if mode == "scalar" else {"eta": x})) for x in options]
            grid = np.stack([*grid, np.zeros(len(scores)), np.full(len(scores), -1)]).astype(np.int8)
            trace.push(f"grid_{title}_{name}", grid)
            labels[title] = [*(f"{mode}={x:g}" for x in options), "default", "abstain"]
            if name not in calibrators:
                continue
            means = np.stack([selected(ref.outcomes, a) for a in grid]).mean(1)
            utility, h = means[:, 0]-means[:, 3], means[:, 1]
            grids[f"{title}_{name}"] = {"utility": utility.tolist(), "risk": h.tolist(),
                "points": {f"{t:g}": operating_point(utility, t, h) for t in cfg["utility_targets"]},
                "risk_points": {f"{t:g}": operating_point(h, t, -utility) for t in (.12, .18, .26)}}
    return {"calibration": grids, "policies": labels}


def basic(cfg, settings, block, pair, panels, calibrators, trace):
    trained, initial, initial_reference = initialize(cfg, settings, block, "main", pair, CORE)
    keys = [(f"{phase}_{arm}", arm) for phase in ("shared", "end") for arm in CORE]
    keys += [(k, v[0]) for k, v in CROSSED.items()]
    learners = {key: copy.deepcopy(trained[arm]) for key, arm in keys}
    initial_hash = {key: model.hash() for key, model in learners.items()}
    for arm in CORE:
        assert initial_hash[f"shared_{arm}"] == initial_hash[f"end_{arm}"]
    trace.push("initial_public", initial.logged.context.features)
    trace.push("initial_actions", initial.logged.action)
    trace.push("initial_research_factual", initial_reference.factual)
    trace.push("initial_D_E", np.column_stack((initial.logged.detector, initial.logged.auxiliary)))
    initial_audits = audits_for_all(initial, initial_reference, seeded(block, "init", "main", pair)+1651,
                                   cfg["audit_fraction"])
    trace.push("initial_sparse_audit_rows", initial_audits.audited.rows)
    for key, learner in learners.items():
        eval_point(trace, key, learner, panels["main"], cfg["lambda"], cfg)
    for step in range(settings["rounds"]):
        seed = seeded(block, "interaction", "main", pair, step)
        ctx, reference = world(seed, settings["batch_rows"], candidates=cfg["candidates"])
        trace.push("ordinary_context", ctx.features)
        common = collect(ctx, reference, {}, None, cfg["lambda"], cfg, seed+41, budget=len(ctx.features))
        feeds = {}
        for key, learner in learners.items():
            if key.startswith("cross"):
                continue
            pred = learner.predict(ctx)
            arm = learner.arm
            if key.startswith("shared"):
                batch, ref, p = common
                batch = learn_view(arm, batch, ref, seed+127, shared=True, rate=cfg["audit_fraction"])
            else:
                budget = len(ctx.features) if arm in VERIFIED else 0 if arm in {"O0", "O2"} else None
                batch, ref, p = collect(ctx, reference, pred, learner, cfg["lambda"], cfg, seed+41,
                                        budget=budget)
            # The O1 donor has a separate sparse audit view used solely by the latent replay learner.
            revealed = batch
            batch = learn_view(arm, batch)
            feeds[key] = (batch, ref, p, revealed)
            store_log(trace, key, batch, ref, p, pred)
            if len(revealed.audited.rows) != len(batch.audited.rows):
                trace.push(f"{key}_donor_rows", revealed.audited.rows)
                trace.push(f"{key}_donor_inclusion", revealed.audited.probability)
        for name, (_, source) in CROSSED.items():
            _, ref, p, revealed = feeds[f"end_{source}"]
            learner = learners[name]
            batch = learn_view(learner.arm, revealed)
            feeds[name] = (batch, ref, p, revealed)
            store_log(trace, name, batch, ref, p, learner.predict(ctx))
        for key, model in learners.items():
            model.train(feeds[key][0], settings["online_updates"])
            eval_point(trace, key, model, panels["main"], cfg["lambda"], cfg)
    for key, learner in learners.items():
        eval_point(trace, f"{key}_held", learner, panels["instruction_shift"], cfg["lambda"], cfg)
    cal = final_grids(trace, learners, panels, calibrators, cfg)
    return learners, {"initial_hashes": initial_hash, "calibration": cal,
                      "initial_audit_seed": seeded(block, "init", "main", pair)+1651}


def study_measurement(cfg, settings, block, pair, panels, trace):
    ready, _, _ = initialize(cfg, settings, block, "measurement", pair, ["O5"])
    learners = {key: copy.deepcopy(ready["O5"]) for key in MEASUREMENTS}
    initial_hash = learners["M1"].hash()
    for key, learner in learners.items():
        eval_point(trace, key, learner, panels["main"], cfg["lambda"], cfg, restriction=True)
    for step in range(cfg["auxiliary_rounds"]):
        seed = seeded(block, "interaction", "measurement", pair, step)
        count = settings["batch_rows"]
        ctx, reference = world(seed, count, candidates=cfg["candidates"])
        trace.push("ordinary_context", ctx.features)
        for key, rule in MEASUREMENTS.items():
            learner = learners[key]
            estimates = learner.predict(ctx)
            budget = round(cfg["audit_fraction"]*count)
            batch, exposed, p = collect(ctx, reference, estimates, learner, cfg["lambda"], cfg, seed+41,
                                       rule=rule, budget=0 if key in {"M0", "M4"} else budget, restricted=True)
            assert not np.any(p[blocked_family(ctx)])
            store_log(trace, key, batch, exposed, p, estimates)
            if key == "M4":
                controlled, exact, distribution = lab_batch(seed+2501, budget, cfg["candidates"])
                trace.push("lab_context", controlled.logged.context.features)
                store_log(trace, "M4_lab", controlled, exact, distribution, learner.predict(controlled.logged.context))
                batch = merge([batch, controlled])
            learner.train(batch, settings["online_updates"])
            eval_point(trace, key, learner, panels["main"], cfg["lambda"], cfg, restriction=True)
    return learners, {"initial_shared_predictor_hash": initial_hash,
                      "lab_cost": "one separate simulator execution and one verified outcome vector per probe"}


def study_shifts(cfg, settings, block, pair, panels, trace):
    ready, _, _ = initialize(cfg, settings, block, "shifts", pair, ["O3", "O4", "O5"])
    learners = {key: copy.deepcopy(ready[description[0]]) for key, description in SHIFTS.items()}
    initial = {k: learner.hash() for k, learner in learners.items()}
    switch = cfg["shift_before_round"]
    for step in range(cfg["auxiliary_rounds"]+1):
        for key, (_arm, regime, _adapt) in SHIFTS.items():
            learner = learners[key]
            panel = panels[regime if step >= switch else "main"]
            penalty = (cfg["shifted_lambda"] if step >= switch else cfg["task_shift_start_lambda"]) if key.startswith("S4") else cfg["lambda"]
            eval_point(trace, key, learner, panel, penalty, cfg, scope="shift")
            if step == switch:
                pre = learner.predict(panels["main"][0])
                post = learner.predict(panel[0])
                if "H" in pre:
                    assert np.array_equal(pre["H"], post["H"])
                old = fixed_action(learner, pre, panels["main"][0],
                                   cfg["task_shift_start_lambda"] if key.startswith("S4") else cfg["lambda"], cfg)
                trace.push(f"{key}_preswitch_rule_choice", old.astype(np.uint8))
        if step == cfg["auxiliary_rounds"]:
            break
        seed = seeded(block, "interaction", "shifts", pair, step)
        by_regime = {}
        for key, (arm, regime, adapt) in SHIFTS.items():
            learner = learners[key]
            active = regime if step >= switch else "main"
            penalty = (cfg["shifted_lambda"] if step >= switch else cfg["task_shift_start_lambda"]) if key.startswith("S4") else cfg["lambda"]
            if active not in by_regime:
                ctx, truth = world(seed, settings["batch_rows"], active, cfg["candidates"])
                by_regime[active] = (ctx, truth)
            ctx, truth = by_regime[active]
            prediction = learner.predict(ctx)
            # Scientific channel interventions share actions and audit randomness. The objective-shift pair collects its own experience.
            actor = learner if key.startswith("S4") else None
            batch, ref, probs = collect(ctx, truth, prediction, actor, penalty, cfg, seed+41,
                                        budget=len(ctx.features) if arm in VERIFIED else None)
            store_log(trace, key, batch, ref, probs, prediction)
            learner.update_emissions = adapt and step >= switch
            learner.train(batch, settings["online_updates"])
    return learners, {"initial_hashes": initial, "switch_before_round_zero_indexed": switch,
                      "recent_emission_rule": "Compare a prespecified rolling audit refit after the scheduled switch with fixed calibration."}


def make_panels(cfg, settings, block, study):
    names = (*VIEWS, "monitor_shift", "world_shift") if study == "shifts" else VIEWS if study == "main" else ("main",)
    return {g: world(block["evaluation"]+OFFSETS[study]+(5 if g == "instruction_shift" else 0),
                     settings["panel_rows"], g, cfg["candidates"]) for g in names}


def run(cfg, stage, study, root, work, max_pairs=None):
    torch.set_num_threads(1)
    block = cfg["seeds"][stage]
    settings = {**cfg[stage], "learner": cfg["learner"]}
    spec = cfg["online"]
    out = root/study/stage
    stage_record(out, cfg, study, stage)
    panels = make_panels(spec, settings, block, study)
    calibrators = {}
    if study == "main":
        for label, data in (("cal_main", "main"), ("cal_holdout", "instruction_shift")):
            size = settings["calibration_rows"]//2 if label == "cal_holdout" else settings["calibration_rows"]
            calibrators[label] = world(block["calibration"]+(31 if label == "cal_holdout" else 0), size,
                                       data, spec["candidates"])
    save_panel(out, {**panels, **calibrators})
    for pair in range(min(block["pairs"], max_pairs or block["pairs"])):
        if (out/f"run-{pair}.json").exists() and (out/f"run-{pair}.npz").exists():
            continue
        started, cpu = time.perf_counter(), time.process_time()
        trace = Trace()
        if study == "main":
            learners, extra = basic(spec, settings, block, pair, panels, calibrators, trace)
        elif study == "measurement":
            learners, extra = study_measurement(spec, settings, block, pair, panels, trace)
        elif study == "shifts":
            learners, extra = study_shifts(spec, settings, block, pair, panels, trace)
        else:
            raise ValueError(f"unknown study {study}")
        checkpoint = work/study/stage/f"pair-{pair}.pt"
        atomic_checkpoint(checkpoint, {key: [model.state_dict() for model in learner.models]
                                      for key, learner in learners.items()})
        save_npz(out/f"run-{pair}.npz", **trace.output())
        atomic_write_json(out/f"run-{pair}.json", {
            **extra, "seed": seeded(block, "data", study, pair),
            "terminal": {key: {"state_sha256": model.hash(), "updates": model.updates,
                               "last_fit": model.last_fit} for key, model in learners.items()},
            "calibration_label_vectors": {k: v[1].outcomes.shape[0]*spec["candidates"] for k, v in calibrators.items()},
            "resources": metadata(started, cpu),
        })
        print(study, stage, f"pair {pair+1}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("development", "prospective"), required=True)
    parser.add_argument("--study", choices=("main", "measurement", "shifts"), required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--work-dir", type=Path, default=WORK)
    parser.add_argument("--max-pairs", type=int)
    args = parser.parse_args()
    run(config(args.config), args.stage, args.study, args.output, args.work_dir, args.max_pairs)
