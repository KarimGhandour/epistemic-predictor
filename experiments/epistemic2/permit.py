"""Operator safeguards. An approval file is a receipt, not a cryptographic credential."""

import datetime as dt
import fcntl
import json
import math
import re
import time
from pathlib import Path

import torch

from .features import digest
from .panels import identity
from .storage import Halt, put

LIMITS = {"profile": 600, "integration": 7200, "development": 36000}
RESERVE = 120
MARGIN = 30


def approval(path, plan, root, protocol=None):
    if path is None or not path.is_file():
        raise PermissionError("external PI authorization required")
    a = json.loads(path.read_text())
    stage = plan["stage"]
    if stage not in LIMITS or plan["mode"] not in ("C", "D"):
        raise ValueError("bad GPU stage")
    # License, gates and budget are independent approvals. No arbitrary runtime overrides.
    if any(a.get(i) is not True for i in ("gpu_authorized", "gates_reviewed", "license_reviewed")):
        raise PermissionError("missing resource or scientific sign-off")
    if not re.fullmatch(r"[a-zA-Z0-9_-]{6,80}", a.get("grant", "")):
        raise PermissionError("invalid approval id")
    if a.get("campaign") != "EPISTEMIC2-LH001" or a.get("plan_sha256") != identity(plan):
        raise PermissionError("wrong campaign or matrix")
    if a.get("output") != str(root.resolve()):
        raise PermissionError("approval is tied to this exact persistent directory")
    if a.get("mode") != plan["mode"]:
        raise PermissionError("wrong mode")
    if stage != "profile" and a.get("profile_reviewed") is not True:
        raise PermissionError("profile not reviewed")
    if plan["mode"] == "D":
        if stage != "development" or a.get("integration_reviewed") is not True:
            raise PermissionError("integration review required")
        source = plan.get("freeze")
        if (
            not source
            or not re.fullmatch("[a-f0-9]{40}", source)
            or source != a.get("approved_freeze")
        ):
            raise PermissionError("frozen scientific protocol required")
        if not protocol or not protocol.is_file() or digest(protocol) != a.get("protocol_sha256"):
            raise PermissionError("need the approved protocol file")
        locked = json.loads(protocol.read_text())
        if (
            locked.get("matrix_sha256") != identity({**plan, "freeze": None})
            or locked.get("status") != "frozen-development"
        ):
            raise PermissionError("protocol design mismatch")
        for k in (
            "primary_contrast",
            "primary_metric",
            "analysis",
            "sampling_unit",
            "stopping_rule",
        ):
            if not isinstance(locked.get(k), str) or not locked[k].strip():
                raise PermissionError("protocol missing " + k)
    elif stage == "development":
        raise PermissionError("Mode D only")
    if type(a.get("seconds")) is not int or not 2 * MARGIN < a["seconds"] <= LIMITS[stage]:
        raise PermissionError("invalid cumulative wall allowance")
    if type(a.get("memory_MiB")) is not int or not 1024 <= a["memory_MiB"] <= 12288:
        raise PermissionError("invalid memory cap")
    expires = dt.datetime.fromisoformat(a["expires_utc"])
    if expires.tzinfo is None or expires.timestamp() <= time.time() + MARGIN:
        raise PermissionError("missing timezone or stale grant")
    return a


class Reservation:
    """Charge a forward time block before work. An abrupt restart forfeits unused time."""

    def __init__(self, root, grant, clock=time.monotonic):
        self.path = Path(root) / "resource-ledger.json"
        self.grant = grant
        self.now = clock
        self.started = self.now()
        self.ledger = {"id": identity(grant), "charged_s": 0.0, "attempts": []}
        if self.path.exists():
            old = json.loads(self.path.read_text())
            if old.get("id") != self.ledger["id"]:
                raise PermissionError("ledger is bound to another authorization")
            self.ledger = old
        self.ledger.update(cap_MiB=grant.get("memory_MiB"), allowance_s=grant["seconds"])
        self.previous = self.ledger["charged_s"]
        if not math.isfinite(self.previous) or self.previous < 0:
            raise ValueError("ledger")
        self.row = dict(
            previous_s=self.previous,
            started_utc=dt.datetime.now(dt.UTC).isoformat(),
            charged_to_s=self.previous,
            outcome="open",
        )
        self.ledger["attempts"].append(self.row)
        self.remaining = grant["seconds"] - self.previous
        self.reserved = 0.0
        self.check()

    def check(self):
        used = self.now() - self.started
        if used + MARGIN >= self.remaining:
            raise Halt("resource guard")
        if self.reserved - used <= MARGIN:
            self.reserved = min(self.remaining, used + RESERVE)
            self.ledger["charged_s"] = self.previous + self.reserved
            self.row["charged_to_s"] = self.ledger["charged_s"]
            put(self.path, self.ledger)

    def close(self, reason, diagnostics):
        used = self.now() - self.started
        self.row.update(elapsed_s=used, outcome=reason, **diagnostics)
        self.ledger["charged_s"] = self.previous + used
        put(self.path, self.ledger)


class Session:
    """Single-worker aggregate guard. The GPU must be explicitly authorized before discovery."""

    approved = False

    def __init__(self, plan, path, root, protocol=None):
        self.plan = plan
        self.root = Path(root)
        self.grant = approval(path, plan, self.root, protocol)
        self.expires = dt.datetime.fromisoformat(self.grant["expires_utc"]).timestamp()
        self.cap = self.grant["memory_MiB"]
        self.diag = {}
        self.approved = False

    def __enter__(self):
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = (self.root / ".exclusive").open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.reservation = Reservation(self.root, self.grant)
        except BaseException:
            self.lock.close()
            raise
        try:
            if not torch.cuda.is_available():
                raise Halt("no CUDA runtime")
            if torch.cuda.device_count() != 1:
                raise Halt("single GPU contract")
            total = torch.cuda.get_device_properties(0).total_memory / 2**20
            self.diag.update(device=torch.cuda.get_device_name(0), total_MiB=total)
            if total < self.cap + 512:
                raise Halt("insufficient device headroom")
            torch.cuda.set_per_process_memory_fraction(self.cap / total, 0)
            torch.cuda.reset_peak_memory_stats(0)
            self.approved = True
            self.check()
        except BaseException as exc:
            self.close(type(exc).__name__)
            raise
        return self

    def check(self):
        if not self.approved:
            raise PermissionError("no active session")
        self.reservation.check()
        if time.time() + MARGIN >= self.expires:
            raise Halt("authorization expiring")
        self.diag.update(
            allocated_peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
            reserved_peak_MiB=torch.cuda.max_memory_reserved() / 2**20,
        )
        if self.diag["reserved_peak_MiB"] >= self.cap:
            raise Halt("GPU memory guard")

    def close(self, reason):
        try:
            if self.approved:
                torch.cuda.synchronize()
                self.diag.update(
                    allocated_peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
                    reserved_peak_MiB=torch.cuda.max_memory_reserved() / 2**20,
                )
        finally:
            self.approved = False
            self.reservation.close(reason, self.diag)
            self.lock.close()

    def __exit__(self, exc_type, exc, tb):
        self.close(exc_type.__name__ if exc_type else "complete")


class CpuLimit:
    """An opt-in smoke test remains bounded even with a misconfigured input."""

    def __init__(self, seconds):
        self.deadline = time.monotonic() + seconds

    def check(self):
        if time.monotonic() >= self.deadline:
            raise Halt("CPU validation time limit")
