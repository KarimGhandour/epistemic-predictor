"""Run in an export of 761afc3. Never replace the historical arrays."""

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np


def replay(worker, root, external, dest):
    from experiments.ear002.lh2 import a1, a2
    from experiments.ear002.lh_aux import a3
    from experiments.ear002.lh_checks import reset

    start = time.monotonic()
    diff = {}
    for idx in range(worker, 48, 4):
        part, i = divmod(idx, 12)
        for name, base, fn, location in [
            ("a1", 13000000, a1, f"A{part}/a1-{i}"),
            ("reset", 13000000, reset, f"diagnostics/reset-{idx}"),
            ("a2", 13100000, a2, f"A{part}/a2-{i}"),
        ]:
            with np.load(root / (location + ".npz")) as saved:
                computed = fn(base + idx * 100)
                assert set(computed) == set(saved.files)
                for k, v in computed.items():
                    np.testing.assert_allclose(v, saved[k], rtol=1e-10, atol=1e-12, equal_nan=True)
                    diff[f"{name}/{idx}/{k}"] = float(np.nanmax(np.abs(saved[k] - v)))
        print(idx, flush=True)
    if worker == 0:
        with np.load(root / "external/external-0.npz") as saved:
            for k, v in a3(external).items():
                np.testing.assert_allclose(v, saved[k], rtol=1e-10, atol=1e-12)
                diff["external/" + k] = float(np.max(np.abs(saved[k] - v)))
    data = dict(
        max_abs_diff=diff,
        cpu_seconds=time.process_time(),
        wall_seconds=time.monotonic() - start,
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    (dest / f"worker_{worker}.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("worker", type=int, choices=range(4))
    cli.add_argument("external", type=Path)
    cli.add_argument("dest", type=Path)
    arg = cli.parse_args()
    replay(arg.worker, Path("results/OPEN-WORLD-001"), arg.external, arg.dest)
