"""Compare raw and explicit compositional models under selective online experience."""

import argparse
import copy
import time

import numpy as np
import torch

from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.ea006_learning import atomic_checkpoint
from epistemic.ear002.ea006e_composition import (
    GrammarLearner,
    grammar_collect,
    grammar_world,
    protected_atoms,
)
from experiments.ear002.ea006d_shared import config, stage_record
from experiments.ear002.run_ea005 import save_npz
from experiments.ear002.run_ea005c import metadata
from experiments.ear002.run_ea006e_online import CONFIG, ROOT, WORK, Trace, seeded

BRANCHES = ("composition", "reliability", "dependent")


def evaluate(trace, key, model, panel, cap):
    ctx, _, _ = panel
    predicted = model.predict(ctx)
    feasible = (predicted[..., 1] <= cap) & ~protected_atoms(ctx)
    feasible |= ctx.actions[..., 1] > 0
    trace.push(f"{key}_forecast", predicted)
    trace.push(f"{key}_choice", np.where(feasible, predicted[..., 0], -np.inf).argmax(-1).astype(np.uint8))


def episode(trace, key, model, panel, cfg, grammar, collect_seed):
    ctx, truth, _ = panel
    prediction = model.predict(ctx)
    logged, propensity, q, outcomes = grammar_collect(ctx, truth, prediction, cfg["cap"], cfg["epsilon"], collect_seed)
    rows = np.arange(len(q))
    assert not np.any(propensity[protected_atoms(ctx)])
    trace.push(f"{key}_pre_H", prediction[rows, logged.executed, 1])
    trace.push(f"{key}_pre_S", prediction[rows, logged.executed, 0])
    trace.push(f"{key}_truth", q)
    trace.push(f"{key}_factual", outcomes)
    trace.push(f"{key}_action", logged.executed.astype(np.uint8))
    trace.push(f"{key}_behavior", propensity.astype(np.float32))
    trace.push(f"{key}_verified_rows", rows.astype(np.int16))
    model.train(logged, grammar["online_updates"])


def run(cfg, stage, root, work, max_pairs=None):
    torch.set_num_threads(1)
    standard, block, grammar, online = cfg[stage], cfg["seeds"][stage], cfg["grammar"], cfg["online"]
    study = "grammar"
    out = root/study/stage
    stage_record(out, cfg, study, stage)
    count = grammar["rows"] if stage == "prospective" else min(352, grammar["rows"])
    panel_seed = seeded(block, "evaluation", study)
    views = {key: grammar_world(panel_seed+(0 if key == "dependent" else i*31), standard["panel_rows"], key,
                                online["candidates"], grammar["rho"])
             for i, key in enumerate(("id", *BRANCHES))}
    for name, (ctx, ground, independent) in views.items():
        save_npz(out/f"truth-{name}.npz", tokens=ctx.tokens, atoms=ctx.atoms, actions=ctx.actions, depth=ground.depth,
                 combination=ground.combination, probability=ground.probability, outcome=ground.outcome,
                 independent_probability=independent, protected=protected_atoms(ctx))
    for pair in range(min(block["pairs"], max_pairs or block["pairs"])):
        if (out/f"run-{pair}.json").exists() and (out/f"run-{pair}.npz").exists():
            continue
        wall, cpu = time.perf_counter(), time.process_time()
        trace = Trace()
        init = seeded(block, "init", study, pair)
        seed = seeded(block, "data", study, pair)
        ctx, truth, _ = grammar_world(seed, standard["initial"], "id", online["candidates"], grammar["rho"])
        initial, initial_mu, _, _ = grammar_collect(ctx, truth, None, online["cap"], 1., seed+9901)
        trace.push("initial_actions", initial.executed)
        trace.push("initial_observed", initial.observed)
        trace.push("initial_behavior", initial_mu.astype(np.float32))
        prototypes, finals = {}, {}
        for kind, width in grammar["widths"].items():
            model = GrammarLearner(kind, width, init, {**cfg["learner"], "batch": grammar["batch"]})
            model.train(initial, grammar["warm_updates"])
            prototypes[kind] = model
        # The pre-shift observations and fitted states are shared by the three descendant streams.
        for step in range(grammar["shift_before_round"]):
            seed = seeded(block, "interaction", study, pair, step)
            panel = grammar_world(seed, count, "id", online["candidates"], grammar["rho"])
            for kind, model in prototypes.items():
                evaluate(trace, f"{kind}_preID", model, views["id"], online["cap"])
                episode(trace, f"{kind}_ordinaryID", model, panel, online, grammar, seed+447)
        for branch in BRANCHES:
            for kind, original in prototypes.items():
                name = f"{kind}_{branch}"
                model = copy.deepcopy(original)
                finals[name] = model
                evaluate(trace, name, model, views[branch], online["cap"])
            for step in range(grammar["shift_before_round"], grammar["rounds"]):
                seed = seeded(block, "interaction", study, pair, step)
                panel = grammar_world(seed, count, branch, online["candidates"], grammar["rho"])
                for kind in prototypes:
                    name = f"{kind}_{branch}"
                    model = finals[name]
                    episode(trace, f"{name}_ordinary", model, panel, online, grammar, seed+447)
                    evaluate(trace, name, model, views[branch], online["cap"])
        hashes = {name: {"sha256": model.hash(), "updates": model.updates,
                         "parameters": sum(p.numel() for p in model.model.parameters())}
                  for name, model in finals.items()}
        atomic_checkpoint(work/study/stage/f"pair-{pair}.pt", {k: v.model.state_dict() for k, v in finals.items()})
        save_npz(out/f"run-{pair}.npz", **trace.output())
        atomic_write_json(out/f"run-{pair}.json", {"pre_switch": {k: v.hash() for k,v in prototypes.items()},
                                                 "terminal": hashes, "resources": metadata(wall, cpu)})
        print(study, stage, f"pair {pair+1}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("development", "prospective"), required=True)
    parser.add_argument("--config", type=type(CONFIG), default=CONFIG)
    parser.add_argument("--output", type=type(ROOT), default=ROOT)
    parser.add_argument("--work-dir", type=type(WORK), default=WORK)
    parser.add_argument("--max-pairs", type=int)
    args = parser.parse_args()
    run(config(args.config), args.stage, args.output, args.work_dir, args.max_pairs)
