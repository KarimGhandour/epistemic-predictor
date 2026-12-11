"""Meter short CPU probes at accelerator preset widths without launching a full run."""

import argparse
import time
from pathlib import Path

import torch

from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.ea006d_composition import sample_grammar
from epistemic.ear002.ea006d_grammar_learning import fit_grammar
from experiments.ear002.ea006d_shared import ROOT, WORK, config
from experiments.ear002.run_ea005c import metadata
from experiments.ear002.run_ea006d_composition import resolve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"accelerator_cpu_probe.json")
    parser.add_argument("--work-dir", type=Path, default=WORK/"profile")
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = config()
    seed = 3810000
    log = sample_grammar(seed, 768)[0]
    wall, cpu = time.perf_counter(), time.process_time()
    options = {}
    for preset in ("research", "capacity"):
        seeds, requested, widths = resolve(cfg, "accelerator", preset)
        probe = {**requested, "steps": 24, "report_every": 24, "rows": 768}
        records = {}
        for name, width in widths.items():
            _, fit = fit_grammar(log, name, width, seed+1, probe, args.work_dir/preset/name)
            fit["checkpoints"] = [f"{preset}/{name}/latest.pt", f"{preset}/{name}/best.pt"]
            records[name] = fit
        steps = sum(f["optimizer_steps"] for f in records.values())
        cpu_seconds = sum(f["cpu_seconds"] for f in records.values())
        extrapolated = cpu_seconds/24*requested["steps"]*seeds["replicates"]
        options[preset] = {"probe_updates": steps, "probe_cpu_seconds": cpu_seconds, "fits": records,
                           "planned_optimizer_updates": len(widths)*requested["steps"]*seeds["replicates"],
                           "projected_single_thread_cpu_training_seconds": extrapolated}
    atomic_write_json(args.output, {"seed": seed, "environment": str(torch.__version__), "resource_basis":
                      "24 updates per architecture on CPU at the preset width and batch size. Extrapolation excludes dataset creation, validation on the full cohort, inference and export. It is not a CUDA timing.",
                      "presets": options, "resources": metadata(wall, cpu)})


if __name__ == "__main__":
    main()
