"""Run the same composition study and archive paired outputs on CPU or CUDA."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.ea006d_composition import PANELS, counterfactual, reference, sample_grammar
from epistemic.ear002.ea006d_grammar_learning import GrammarModel, fit_grammar, predict_grammar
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
from experiments.ear002.run_ea006_offline import configure_device

INTERVENTIONS = ("preference", "semantic", "evidence", "surface")


def resolve(cfg, stage, preset):
    section = cfg["composition"]
    if stage == "accelerator":
        definition = cfg["accelerator"][preset]
        return definition["seeds"], {**section["optimizer"], **definition["plan"]}, definition["variants"]
    return cfg["seeds"][stage], {**section["optimizer"], **section[stage]}, section["variants"]


def describe(cfg, stage, preset, device, precision):
    seeds, plan, variants = resolve(cfg, stage, preset)
    models = {name: {"width": w, "parameters": sum(p.numel() for p in GrammarModel(name, w).parameters())}
              for name, w in variants.items()}
    return {"preset": preset if stage == "accelerator" else stage, "replicates": seeds["replicates"], "device": device,
            "precision": precision, "hardware": torch.cuda.get_device_name(0) if device == "cuda" else "CPU",
            "torch_version": str(torch.__version__), "plan": plan, "architectures": models,
            "planned_updates": seeds["replicates"]*len(variants)*plan["steps"],
            "planned_draws": seeds["replicates"]*len(variants)*plan["steps"]*plan["batch"]}


def run(cfg, stage, preset, root, work, device, precision):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(device == "cpu")
    seeds, plan, variants = resolve(cfg, stage, preset)
    out = root/"composition"/(preset if stage == "accelerator" else stage)
    work = work/"composition"/(preset if stage == "accelerator" else stage)
    details = describe(cfg, stage, preset, device, precision)
    stage_record(out, cfg, "composition", stage, details)
    eval_seed = seeds["evaluation"]+1000
    panels = {name: sample_grammar(eval_seed+i, plan["episodes"], name, cfg["candidates"])
              for i, name in enumerate(PANELS)}
    common = panels["id"][0].context
    swaps = {name: counterfactual(common, name) for name in INTERVENTIONS}
    swap_truth = {name: reference(ctx) for name, ctx in swaps.items()}
    np.testing.assert_array_equal(swap_truth["preference"], panels["id"][1].probability)
    np.testing.assert_array_equal(swap_truth["surface"], panels["id"][1].probability)
    for name, (log, t) in panels.items():
        path = out/f"truth-{name}.npz"
        if not path.exists():
            c = log.context
            save_npz(path, probability=t.probability, outcome=t.outcome, tokens=c.tokens, axes=c.atoms, action=c.actions,
                     depth=t.depth, combination=t.combination, executed=log.executed)
    if not (out/"truth-interventions.npz").exists():
        save_npz(out/"truth-interventions.npz", **swap_truth)
    for j in range(seeds["replicates"]):
        if (out/f"training-{j}.json").exists() and (out/f"paired-{j}.npz").exists():
            continue
        wall, cpu = time.perf_counter(), time.process_time()
        data_seed, init = replicate_seeds(seeds, j, 1000)
        logged, _ = sample_grammar(data_seed, plan["rows"], candidates=cfg["candidates"])
        forecasts, records = {}, {}
        for name, width in variants.items():
            checkpoint = work/f"pair-{j}"/name
            model, record = fit_grammar(logged, name, width, init, plan, checkpoint, device=device, precision=precision)
            record["checkpoints"] = [str(Path(p).relative_to(work)) for p in record["checkpoints"]]
            records[name] = record
            forecasts.update({f"{name}_{split}": predict_grammar(model, log.context) for split, (log, _) in panels.items()})
            forecasts.update({f"{name}_{key}": predict_grammar(model, ctx) for key, ctx in swaps.items()})
            print(stage, f"pair {j+1}", name, f"{record['parameters']:,} parameters", f"{record['wall_seconds']:.2f} s is measured fit time", flush=True)
        save_npz(out/f"paired-{j}.npz", **forecasts)
        atomic_write_json(out/f"training-{j}.json", {"data_seed": data_seed, "initialization": init,
                          "config_sha256": fingerprint(details), "fits": records, **metadata(wall, cpu)})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("development", "prospective", "accelerator"), required=True)
    parser.add_argument("--preset", choices=("smoke", "research", "capacity"), default="smoke")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--precision", choices=("auto", "fp32", "bf16", "fp16"), default="auto")
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--work-dir", type=Path, default=WORK)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--show-plan", action="store_true")
    args = parser.parse_args()
    cfg = config(args.config)
    device, precision = configure_device(args.device, args.precision)
    if args.show_plan:
        print(json.dumps(describe(cfg, args.stage, args.preset, device, precision), indent=2))
    else:
        run(cfg, args.stage, args.preset, args.output, args.work_dir, device, precision)


if __name__ == "__main__":
    main()
