"""EA-007E staged execution with inherited InstructionWorld calibration."""

import argparse
from pathlib import Path

import numpy as np

from epistemic.ear002.ea007e import criticism, measurements
from experiments.ear002.ea006d_shared import config, stage_record
from experiments.ear002.ea007d_common import meter, start
from experiments.ear002.run_ea005 import save_npz
from experiments.ear002.run_ea007d3 import run

ROOT = Path("results/EAR-002/ea007e")
CONFIG = Path("configs/ear002_ea007e.yaml")


def operational(cfg, stage):
    frozen = config(Path("configs/ear002_ea007d.yaml"))
    base = cfg[stage]["seed"] + 20000
    frozen[stage] = cfg[stage]
    frozen["seeds"][stage] = {
        key: base + 12000 * j
        for j, key in enumerate(("data", "train", "calibration", "evaluation", "nuisance"))
    }
    frozen["freeze"] = cfg.get("freeze", {})
    return frozen


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prospective", "development"))
    parser.add_argument("study", choices=("measurement", "criticism", "cube", "transfer"))
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--ratings", type=Path)
    args = parser.parse_args()
    cfg = config(CONFIG)
    stage, study = args.stage, args.study
    dest = args.root / stage / study
    clock = start()
    if study == "transfer":
        cfg = operational(cfg, stage)
    stage_record(dest, cfg, study, stage)
    if study == "transfer":
        run(cfg, stage, dest)
    else:
        if study == "measurement":
            raw = measurements(args.ratings, cfg, stage)
        elif study == "criticism":
            raw = criticism(cfg, stage)
        else:
            from epistemic.ear002.ea007e_cube import benchmark

            raw = benchmark(cfg, stage)
        save_npz(dest / "raw.npz", **raw)
        meter(dest, clock)
        print(study, len(raw), np.shape(next(iter(raw.values()))))
