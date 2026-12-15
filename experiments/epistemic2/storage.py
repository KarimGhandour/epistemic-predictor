"""Atomic CPU/GPU training receipts, checksums, random streams and local reservations."""

import hashlib
import json
import os
import random
import resource
import time
from pathlib import Path

import numpy as np
import torch

from .features import digest


def atomic(path, writer):
    """Single writer, replace within directory. No partially written active pointer."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.partial")
    with temp.open("wb") as fp:
        writer(fp)
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(temp, path)


def put(path, obj):
    atomic(
        path,
        lambda fp: fp.write((json.dumps(obj, sort_keys=True, allow_nan=False) + "\n").encode()),
    )


def save(directory, record, status):
    """Keep the previous verified generation intact until a new receipt is installed."""
    key = directory / "active.json"
    prev = json.loads(key.read_text())["slot"] if key.exists() else 1
    slot = 1 - prev
    path = directory / f"state-{slot}.pt"
    atomic(path, lambda fp: torch.save(record, fp))
    receipt = dict(
        slot=slot, sha256=digest(path), status=status, step=record["step"], id=record["id"]
    )
    put(key, receipt)
    return receipt


def restore(directory, run_id):
    ref = json.loads((directory / "active.json").read_text())
    if ref["id"] != run_id or ref["slot"] not in (0, 1):
        raise ValueError("checkpoint identity")
    file = directory / f"state-{ref['slot']}.pt"
    if digest(file) != ref["sha256"]:
        raise ValueError("checkpoint digest")
    raw = torch.load(file, weights_only=True, map_location="cpu")
    if raw["id"] != run_id or raw["step"] != ref["step"]:
        raise ValueError("checkpoint mismatch")
    return raw


def tensor_hash(tensors):
    h = hashlib.sha256()
    for k, v in sorted(tensors):
        t = v.detach().contiguous().cpu()
        h.update(json.dumps((k, str(t.dtype), list(t.shape))).encode())
        h.update(memoryview(t.reshape(-1).view(torch.uint8).numpy()))
    return h.hexdigest()


def source_hash():
    root = Path(__file__).parent
    return hashlib.sha256(
        "".join(
            n + digest(root / n)
            for n in (
                "engine.py",
                "storage.py",
                "objectives.py",
                "panels.py",
                "worlds.py",
                "decoding.py",
                "features.py",
                "symbolic.py",
            )
        ).encode()
    ).hexdigest()


def seeded(seed, device="cpu"):
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    if torch.device(device).type == "cuda":
        torch.cuda.manual_seed_all(seed)


class Streams:
    """Keep context order paired when the objective changes sampling or replay."""

    def __init__(self, seed, device):
        self.device = torch.device(device)
        self.context = np.random.default_rng(seed + 30)
        self.memory = random.Random(seed + 31)
        self.sampling = torch.Generator(device=self.device).manual_seed(seed + 32)

    def get(self):
        name, arr, *other = np.random.get_state()
        return dict(
            context=self.context.bit_generator.state,
            memory=self.memory.getstate(),
            sampling=self.sampling.get_state(),
            python=random.getstate(),
            cpu=torch.get_rng_state(),
            numpy=(name, arr.tolist(), *other),
            cuda=torch.cuda.get_rng_state_all() if self.device.type == "cuda" else [],
        )

    def set(self, st):
        self.context.bit_generator.state = st["context"]
        self.memory.setstate(st["memory"])
        self.sampling.set_state(st["sampling"])
        random.setstate(st["python"])
        torch.set_rng_state(st["cpu"])
        name, arr, *other = st["numpy"]
        np.random.set_state((name, np.asarray(arr, dtype=np.uint32), *other))
        if self.device.type == "cuda":
            if len(st["cuda"]) != torch.cuda.device_count():
                raise ValueError("device count changed")
            torch.cuda.set_rng_state_all(st["cuda"])


class Halt(RuntimeError):
    """Safe stop before further training work."""


class Meter:
    def __init__(self, device):
        self.device = torch.device(device)
        self.synchronize()
        self.start = time.monotonic()
        self.tick = time.process_time()
        self.prior = {}

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def current(self):
        gpu = self.device.type == "cuda"
        self.synchronize()
        elapsed = time.monotonic() - self.start
        updates = dict(
            wall_s=elapsed,
            cpu_s=time.process_time() - self.tick,
            gpu_wall_s=elapsed if gpu else 0.0,
        )
        peaks = dict(
            peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            cuda_allocated_MiB=torch.cuda.max_memory_allocated(self.device) / 2**20 if gpu else 0.0,
            cuda_reserved_MiB=torch.cuda.max_memory_reserved(self.device) / 2**20 if gpu else 0.0,
        )
        return {
            **{k: self.prior.get(k, 0.0) + v for k, v in updates.items()},
            **{k: max(self.prior.get(k, 0.0), v) for k, v in peaks.items()},
        }
