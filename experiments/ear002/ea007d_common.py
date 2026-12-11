"""Shared EA-007D stage provenance and deterministic seed allocation."""

import argparse
import time
from pathlib import Path

from epistemic.ear001.state_manager import atomic_write_json
from experiments.ear002.ea006d_shared import config, stage_record
from experiments.ear002.run_ea005c import metadata

ROOT = Path("results/EAR-002/ea007d")
CONFIG = Path("configs/ear002_ea007d.yaml")
OFFSETS = {"investigation": 0, "tail": 12000, "transfer": 24000, "external": 36000}


def seed(cfg, stage, lane, study, pair=0, variant=0):
    return cfg["seeds"][stage][lane]+OFFSETS[study]+pair*257+variant


def parse(study, description, *, external=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--stage", choices=("development", "prospective"), required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=CONFIG)
    if external:
        parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()
    cfg = config(args.config)
    dest = args.root/args.stage/study
    stage_record(dest,cfg,study,args.stage)
    return cfg,args.stage,dest,args


def start():
    return time.perf_counter(),time.process_time()


def meter(dest,clock):
    info = metadata(*clock)
    atomic_write_json(dest/"resources.json",info)
    return info
