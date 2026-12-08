"""Append-only experiment tracking registry and reproducible environment capture."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import scipy
import torch


def get_git_commit_hash(repo_root: Path | None = None) -> str:
    cwd = repo_root or Path.cwd()
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def get_environment_snapshot() -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "mps_available": bool(
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ),
    }


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve PyTorch compute device with cloud-first priority: cuda > mps > cpu."""
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def append_experiment_record(
    experiment_id: str,
    status: str,
    epistemic_label: str,
    config: dict[str, Any],
    dataset_manifests: dict[str, Any],
    aggregate_metrics: dict[str, Any],
    runtime_seconds: float,
    seed: int | list[int],
    parameter_counts: dict[str, int] | None = None,
    artifacts: dict[str, str] | None = None,
    registry_path: str | Path = "results/registry.jsonl",
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Append an immutable experiment record to results/registry.jsonl."""
    record: dict[str, Any] = {
        "experiment_id": experiment_id,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "status": status,
        "epistemic_label": epistemic_label,
        "git_commit": get_git_commit_hash(repo_root),
        "seed": seed,
        "runtime_seconds": round(float(runtime_seconds), 4),
        "environment": get_environment_snapshot(),
        "config": config,
        "dataset_manifests": dataset_manifests,
        "parameter_counts": parameter_counts or {},
        "aggregate_metrics": aggregate_metrics,
        "artifacts": artifacts or {},
    }
    p = Path(registry_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")
    return record
