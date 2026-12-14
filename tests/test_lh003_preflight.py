import json

import pytest

from experiments.lh003.history import population
from experiments.lh003.receipt import StageStore, check_pool


def test_stage_restore_and_corruption(tmp_path):
    ckpt = tmp_path / "drive"
    work = tmp_path / "fresh"
    store = StageStore(ckpt, work, {"id": "dev"})
    assert store.begin("smoke")
    work.mkdir()
    (work / "item").write_text("data")
    store.finish("smoke", 1, "test")
    restored = StageStore(ckpt, tmp_path / "resume", {"id": "dev"})
    assert not restored.begin("smoke")
    assert (tmp_path / "resume/item").read_text() == "data"
    with pytest.raises(RuntimeError, match="identity"):
        StageStore(ckpt, tmp_path / "bad", {"id": "other"})
    (ckpt / "smoke/item").write_text("changed")
    with pytest.raises(RuntimeError, match="modified"):
        StageStore(ckpt, tmp_path / "retry", {"id": "dev"})


def test_incomplete_never_reexecutes(tmp_path):
    store = StageStore(tmp_path / "dev", tmp_path / "work", {})
    store.begin("stage")
    with pytest.raises(RuntimeError, match="Interrupted"):
        StageStore(tmp_path / "dev", tmp_path / "restore", {})


def test_wrong_metadata_fails_before_payload(tmp_path):
    (tmp_path / "pool_metadata.json").write_text(json.dumps({"status": "completed"}))
    cfg = {"dev_smoke": dict(pool_seeds=[301], n_train=3, n_cal=4, n_eval=2, n_small=1, seeds=[0])}
    with pytest.raises(RuntimeError, match="identity"):
        check_pool(tmp_path, 0, "dev-smoke", "dev", cfg, "cpu")


def test_consensus_capture_population():
    assert population()["reliability"][0] == pytest.approx(0.98)
    x = population(alpha=0.02)
    assert x["fit"] > x["read"] > population()["fit"]
