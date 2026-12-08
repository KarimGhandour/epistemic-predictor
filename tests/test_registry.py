"""Tests for append-only experiment registry and environment utilities."""

from __future__ import annotations

import json
from pathlib import Path

from epistemic.evaluation.registry import (
    append_experiment_record,
    get_environment_snapshot,
    resolve_device,
)


def test_append_only_registry_and_env(tmp_path: Path) -> None:
    reg = tmp_path / "registry.jsonl"
    append_experiment_record(
        experiment_id="TEST-001",
        status="PASSED",
        epistemic_label="PRELIMINARY RESULT",
        config={"a": 1},
        dataset_manifests={"dev": "abc"},
        aggregate_metrics={"brier": 0.12},
        runtime_seconds=1.23,
        seed=0,
        registry_path=reg,
    )
    append_experiment_record(
        experiment_id="TEST-002",
        status="FAILED",
        epistemic_label="EXPLORATORY OBSERVATION",
        config={"a": 2},
        dataset_manifests={"dev": "def"},
        aggregate_metrics={},
        runtime_seconds=0.5,
        seed=[0, 1],
        registry_path=reg,
    )
    lines = reg.read_text().strip().splitlines()
    assert len(lines) == 2
    rec1 = json.loads(lines[0])
    rec2 = json.loads(lines[1])
    assert rec1["experiment_id"] == "TEST-001"
    assert rec2["status"] == "FAILED"

    snap = get_environment_snapshot()
    assert "python" in snap and "torch" in snap
    assert str(resolve_device("cpu")) == "cpu"
