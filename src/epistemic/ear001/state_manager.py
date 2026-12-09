"""Persistent, atomic research-state management for EAR-001 autonomous discovery.

Maintains all seven mandated state artifacts under `research/autonomous/`:
  - RESEARCH_STATE.md
  - hypothesis_registry.jsonl
  - experiment_queue.json
  - evidence_ledger.jsonl
  - resource_ledger.json
  - decision_log.jsonl
  - continuation_manifest.json
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
AUTO_DIR = REPO_ROOT / "research" / "autonomous"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, sort_keys=False) + "\n")


def append_jsonl(path: Path, record: dict[str, Any], dedup_key: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    if dedup_key is not None and dedup_key in record:
        rows = [r for r in rows if r.get(dedup_key) != record[dedup_key]]
    rows.append(record)
    atomic_write_text(path, "".join(json.dumps(r) + "\n" for r in rows))


def compute_priority_score(scores: dict[str, float]) -> float:
    """Section 13 deterministic heuristic priority formula."""
    return float(
        3.0 * scores["information_gain"]
        + 3.0 * scores["scientist_ai_relevance"]
        + 2.0 * scores["safety_relevance"]
        + 2.0 * scores["novelty"]
        + 2.0 * scores["transferability"]
        + 2.0 * scores["feasibility"]
        - 2.0 * scores["redundancy"]
        - 2.0 * scores["confounding_risk"]
        - 1.0 * scores["computational_cost"]
    )


def sort_experiment_queue(candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort candidates with exact Section 13 score + deterministic tie-breaking."""
    enriched = []
    for c in candidates:
        c2 = dict(c)
        c2["priority_score"] = compute_priority_score(c["scores"])
        enriched.append(c2)
    enriched.sort(
        key=lambda c: (
            -c["priority_score"],
            -c["scores"]["information_gain"],
            -c["scores"].get("falsification_power", c["scores"]["information_gain"]),
            c["scores"]["computational_cost"],
            str(c["experiment_id"]),
        )
    )
    return enriched


def init_resource_ledger(max_core_hours: float = 16.0, vcpus: int = 2) -> dict[str, Any]:
    path = AUTO_DIR / "resource_ledger.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    ledger = {
        "campaign": "EAR-001",
        "initialized_utc": utc_now(),
        "vcpus": vcpus,
        "max_cpu_core_hours": max_core_hours,
        "directed_budget_core_hours": round(max_core_hours * 0.70, 4),
        "autonomous_budget_core_hours": round(max_core_hours * 0.30, 4),
        "used_wall_seconds": 0.0,
        "used_cpu_core_hours": 0.0,
        "directed_core_hours": 0.0,
        "autonomous_core_hours": 0.0,
        "peak_rss_mb": 0.0,
        "entries": [],
    }
    atomic_write_json(path, ledger)
    return ledger


def log_resource_usage(
    unit_id: str,
    phase: str,
    wall_seconds: float,
    peak_rss_mb: float = 0.0,
    vcpus: int = 2,
    notes: str = "",
) -> dict[str, Any]:
    ledger = init_resource_ledger(vcpus=vcpus)
    core_hours = (wall_seconds * vcpus) / 3600.0
    # Replace if same unit_id already recorded to stay idempotent
    ledger["entries"] = [e for e in ledger["entries"] if e.get("unit_id") != unit_id]
    ledger["entries"].append(
        {
            "unit_id": unit_id,
            "phase": phase,
            "timestamp_utc": utc_now(),
            "wall_seconds": round(wall_seconds, 3),
            "cpu_core_hours": round(core_hours, 6),
            "peak_rss_mb": round(peak_rss_mb, 2),
            "notes": notes,
        }
    )
    ledger["used_wall_seconds"] = round(sum(e["wall_seconds"] for e in ledger["entries"]), 3)
    ledger["used_cpu_core_hours"] = round(sum(e["cpu_core_hours"] for e in ledger["entries"]), 6)
    ledger["directed_core_hours"] = round(
        sum(e["cpu_core_hours"] for e in ledger["entries"] if e["phase"] == "directed"), 6
    )
    ledger["autonomous_core_hours"] = round(
        sum(e["cpu_core_hours"] for e in ledger["entries"] if e["phase"] == "autonomous"), 6
    )
    ledger["peak_rss_mb"] = round(max((e["peak_rss_mb"] for e in ledger["entries"]), default=0.0), 2)
    atomic_write_json(AUTO_DIR / "resource_ledger.json", ledger)
    return ledger


def update_continuation_manifest(
    completed_units: list[str],
    next_unit: str | None,
    status: str = "IN_PROGRESS",
    notes: str = "",
) -> dict[str, Any]:
    manifest = {
        "campaign": "EAR-001",
        "updated_utc": utc_now(),
        "status": status,
        "completed_units": completed_units,
        "next_unit": next_unit,
        "notes": notes,
    }
    atomic_write_json(AUTO_DIR / "continuation_manifest.json", manifest)
    return manifest


class UnitTimer:
    """Context manager recording wall-clock seconds and peak RSS."""

    def __init__(self) -> None:
        self.t0 = 0.0
        self.elapsed = 0.0
        self.peak_rss_mb = 0.0

    def __enter__(self) -> UnitTimer:
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        import resource

        self.elapsed = time.perf_counter() - self.t0
        self.peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
