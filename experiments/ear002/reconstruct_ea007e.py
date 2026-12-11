"""Compare regenerated arrays and non-timing metadata to the research archive."""

import json
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

from epistemic.ear002.ea007e import CHECKS, alarms
from epistemic.ear002.ea007e_cube import SPECS
from experiments.ear002.ea006d_shared import fingerprint
from experiments.ear002.run_ea007e import ROOT


def chronology(root):
    total = 0
    with np.load(root / "cube/raw.npz") as ar:
        for key in ar.files:
            if key.split("_")[0] not in SPECS or "dual" in key:
                continue
            actions = ar[key][:, :3]
            assert np.all((actions >= -1) & (actions <= 10))
            for j in (1, 2):
                active = actions[:, j] >= 0
                assert np.all(actions[active, j - 1] >= 0)
                assert not (actions[active, :j] == actions[active, j, None]).any()
            total += len(actions)
    with np.load(root / "criticism/raw.npz") as ar:
        for k in range(11):
            samples = np.unpackbits(ar[f"K{k}_checks"], axis=2).astype(bool)
            ordinary, directed = map(alarms, samples)
            i = CHECKS.index("active")
            ordinary[i : i + 3] = directed[[i, CHECKS.index("goodness"), i + 2]]
            np.testing.assert_array_equal(ordinary, ar[f"K{k}_delay"])
            actions = ar[f"K{k}_actions"]
            j, b = np.where(ordinary > 64)
            assert (actions[j, :, b] == actions[j, :1, b]).all()
    return total


def verify(other):
    digests = {}
    count = 0
    for sub in ("history", "prospective", "figures"):
        for a in sorted((ROOT / sub).rglob("*")):
            if not a.is_file() or a.name == "resources.json":
                continue
            name = str(a.relative_to(ROOT))
            b = other / name
            if a.suffix == ".npz":
                with np.load(a) as left, np.load(b) as right:
                    assert set(left.files) == set(right.files)
                    for key in left.files:
                        np.testing.assert_array_equal(left[key], right[key], strict=True)
                        count += 1
            elif a.name.startswith("pair-") or a.name == "protocol.json":
                x, y = json.loads(a.read_text()), json.loads(b.read_text())
                for obj in (x, y):
                    obj.pop("resources", None)
                    if a.name == "protocol.json":
                        obj.pop("implementation_revision")
                        assert obj.pop("sha256") == fingerprint(obj)
                assert x == y
            else:
                assert a.read_bytes() == b.read_bytes(), name
            digests[name] = sha256(a.read_bytes()).hexdigest()
    record = dict(
        verified_arrays=count,
        checked_cube_paths=chronology(other / "prospective"),
        archived_sha256=digests,
    )
    (ROOT / "reconstruction.json").write_text(json.dumps(record, indent=2) + "\n")
    print(len(digests), count, record["checked_cube_paths"])


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
