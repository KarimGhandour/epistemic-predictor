"""Stage paths, deterministic seed offsets and metering for the EA-007 experiments."""

import argparse
import time
from pathlib import Path

from epistemic.ear001.state_manager import atomic_write_json
from experiments.ear002.ea006d_shared import config, stage_record
from experiments.ear002.run_ea005c import metadata

CONFIG = Path("configs/ear002_ea007.yaml")
ROOT = Path("results/EAR-002/ea007")
OFFSETS = {"decision_geometry": 0, "identification": 2000, "investigation": 4000, "transfer": 6000}


def seed(cfg, stage, kind, study, pair=0, variant=0):
    return cfg["seeds"][stage][kind] + OFFSETS[study] + pair*151 + variant


def stage_args(study, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--stage", choices=("development", "prospective"), required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    cfg = config(args.config)
    out = args.root / args.stage / study
    stage_record(out, cfg, study, args.stage)
    return cfg, args.stage, out


def timer():
    return time.perf_counter(), time.process_time()


def save_resources(out, started):
    value = metadata(*started)
    atomic_write_json(out / "resources.json", value)
    return value
