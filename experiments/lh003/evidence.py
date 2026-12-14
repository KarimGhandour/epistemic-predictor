"""Append-safe receipts for the new finite and simulation experiments."""

import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("LH003_RESULTS", "results/AIWILD27-LH003"))


def clean(v):
    if isinstance(v, (np.ndarray, np.generic)):
        return v.tolist()
    if isinstance(v, Path):
        return str(v)
    raise TypeError(type(v))


def dump(path, obj):
    s = json.dumps(obj, indent=2, allow_nan=False, default=clean, sort_keys=True)
    with path.open("x") as f:
        f.write(s + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def array_digest(a):
    f = hashlib.sha256()
    for x in (str(a.shape).encode(), a.dtype.str.encode(), a.tobytes()):
        f.update(x)
    return f.hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


@contextmanager
def receipt(path, description):
    path.mkdir(parents=True, exist_ok=True)
    mark = path / "receipt.json"
    if mark.exists():
        raise FileExistsError(mark)
    cpu = time.process_time()
    clock = time.perf_counter()
    meta = dict(
        work=description,
        started=datetime.now(UTC).isoformat(),
        args=sys.argv,
        python=platform.python_version(),
        numpy=np.__version__,
        head=git("rev-parse", "HEAD"),
        tracked_changes=git("status", "--porcelain", "--untracked-files=no").splitlines(),
        gpu_s=0,
    )
    yield path
    meta.update(
        cpu_s=time.process_time() - cpu,
        wall_s=time.perf_counter() - clock,
        maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        sha256={str(f.relative_to(path)): sha(f) for f in sorted(path.rglob("*")) if f.is_file()},
    )
    dump(mark, meta)
