"""Stage snapshots for the Colab companion. The frozen runner is unchanged."""

import hashlib
import json
import os
import shutil
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(root):
    return {
        p.relative_to(root).as_posix(): digest(p) for p in sorted(root.rglob("*")) if p.is_file()
    }


def check_pool(pool, idx, mode, cfg_hash, config, device):
    """Metadata and container integrity only. No individual forecasts or scores read."""
    import zipfile

    cfg = config["dev_smoke" if mode == "dev-smoke" else "confirmatory"]
    seeds = (cfg if mode == "dev-smoke" else config["locked_release_guard"])["pool_seeds"]
    meta = json.loads((pool / "pool_metadata.json").read_text())
    expected = dict(
        status="completed",
        pool_idx=idx,
        pool_seed=seeds[idx],
        config_sha256=cfg_hash,
        mode=mode,
        device=device,
        **{k: cfg[k] for k in ["n_train", "n_cal", "n_eval", "n_small", "seeds"]},
    )
    if any(meta.get(k) != v for k, v in expected.items()):
        raise RuntimeError("Unrecognized pool identity, device or protocol. Stop for review.")
    with zipfile.ZipFile(pool / "predictions.npz") as container:
        if not container.namelist() or container.testzip() is not None:
            raise RuntimeError("Pool archive incomplete")


class StageStore:
    """Each stage is immutable. A running marker without a receipt needs human recovery."""

    def __init__(self, folder, work, identity):
        self.base = Path(folder)
        self.work = Path(work)
        self.identity = identity
        self.base.mkdir(parents=True, exist_ok=True)
        self.index = self.base / "receipt.json"
        self.active = self.base / "pending.json"
        self.state = {"identity": identity, "stages": {}}
        if self.active.exists():
            raise RuntimeError("Interrupted stage. Preserve files. Do not regenerate a pool.")
        if self.index.exists():
            self.state = json.loads(self.index.read_text())
            if self.state["identity"] != identity:
                raise RuntimeError(
                    "Resume identity differs. Review hardware, dependencies and pins."
                )
            # Only restore the most recent cumulative snapshot after checking hashes.
            snap = self.base / self.state["last"]
            if not snap.is_dir() or inventory(snap) != self.state["files"]:
                raise RuntimeError("Missing or modified checkpoint. No automatic rerun.")
            if self.work.exists() and inventory(self.work):
                raise RuntimeError("Restore requires a fresh results directory")
            shutil.copytree(snap, self.work, dirs_exist_ok=True)
            if inventory(self.work) != self.state["files"]:
                raise RuntimeError("Restore verification failed")
        elif any(self.base.iterdir()):
            raise RuntimeError("Unindexed files. Do not restart without review.")

    def begin(self, name):
        if name in self.state["stages"]:
            return False
        with self.active.open("x") as h:
            json.dump({"stage": name, "identity": self.identity}, h)
        return True

    def finish(self, name, seconds, timestamp):
        if json.loads(self.active.read_text())["stage"] != name:
            raise RuntimeError("Stage mismatch")
        self.work.mkdir(exist_ok=True)
        dest = self.base / name
        manifest = inventory(self.work)
        shutil.copytree(self.work, dest)
        if inventory(dest) != manifest:
            raise RuntimeError("Checkpoint copy incomplete. Do not re-execute.")
        self.state["stages"][name] = dict(status="PASSED", seconds=seconds, timestamp_utc=timestamp)
        self.state.update(last=name, files=manifest)
        tmp = self.base / "receipt.new"
        tmp.write_text(json.dumps(self.state, sort_keys=True, indent=2) + "\n")
        os.replace(tmp, self.index)
        if json.loads(self.index.read_text()) != self.state:
            raise RuntimeError("Checkpoint metadata mismatch")
        self.active.unlink()
