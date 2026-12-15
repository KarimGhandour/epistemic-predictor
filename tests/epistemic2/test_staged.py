import json
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from experiments.epistemic2 import staged as s
from experiments.epistemic2.panels import identity
from experiments.epistemic2.worlds import create_splits


def test_evidence_gate_and_plans():
    a, b, c, strong = (s.plan(stage) for stage in ("A", "B", "C", "PLUS"))
    assert [j["fit"]["arm"] for j in b["jobs"]] == ["frozen", "distill", "distill"]
    assert {j["fit"]["arm"] for j in c["jobs"]} == {
        "risk",
        "hellinger",
        "entropy",
        "vargrad",
        "grpo",
    }
    for key in ("data", "revision", "rank", "layers", "dtype", "software"):
        assert a[key] == b[key] == c[key] == strong[key]
    assert b["jobs"][-1]["scores"] == c["jobs"][1]["scores"]
    assert all(j["fit"]["batch"] == 2 and j["fit"]["group"] == 8 for j in a["jobs"])
    assert all(s.gate(0.7, 0.35, 0.34, 0.32, 0.025, 0.01).values())
    for f in [
        (0.7, 0.35, 0.34, 0.34, 0.025, 0.01),
        (0.7, 0.35, 0.34, 0.32, 0.0, 0.0),
        (0.7, 0.35, 0.34, 0.32, 0.025, -0.01),
    ]:
        assert not all(s.gate(*f).values())
    worlds = create_splits()["dev"]
    lp = np.array([s.benchmarks.scalar_joint(w) for w in worlds])
    lp -= np.logaddexp.reduce(lp, axis=1, keepdims=True)
    perfect = s.diagnostic(lp, lp, worlds)
    assert perfect["tv"] < 1e-12 and perfect["fixed_gain"] > 0
    constant = s.diagnostic(lp, np.broadcast_to(lp[0], lp.shape), worlds)
    assert abs(constant["fixed_gain"]) < 1e-12


def test_stages_refuse_without_prerequisites(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("GPU discovery"))
    for stage in s.BUDGET:
        with pytest.raises(ValueError):
            s.bounds(stage, s.BUDGET[stage] + 1, 1024)
        with pytest.raises(PermissionError):
            s.authorize(tmp_path, tmp_path, stage, "bf16", 120, 2048, "")
    with pytest.raises(FileNotFoundError):
        s.previous(tmp_path, "B", "bf16")
    monkeypatch.setattr(s, "analyze", lambda *a: {"passed": False})
    s.put(tmp_path / "B/resource-ledger.json", {})
    with pytest.raises(PermissionError, match="stop after stage B"):
        s.previous(tmp_path, "C", "bf16")


def test_bound_operator_approval(tmp_path):
    s.put(tmp_path / "qwen-preflight.json", {})
    args = (tmp_path, "A", "bf16", 240, 4000)
    text = "AUTHORIZE A " + identity(s.describe(*args))[:16]
    p = s.authorize(tmp_path, tmp_path, *args[1:], text)
    assert p.is_file()
    assert s.authorize(tmp_path, tmp_path, *args[1:], text, resume=True) == p
    with pytest.raises(PermissionError):
        s.authorize(tmp_path, tmp_path, "A", "bf16", 241, 4000, text, resume=True)
    s.put(tmp_path / "qwen-preflight.json", {"different": True})
    with pytest.raises(PermissionError):
        s.authorize(tmp_path, tmp_path, *args[1:], text, resume=True)


def test_standalone_export_and_rescore(tmp_path):
    pytest.importorskip("transformers")
    from safetensors.torch import load_file

    root = tmp_path / "A"
    design = s.campaign.make_plan("A", arms=["frozen", "distill", "hellinger", "risk"])
    s.campaign.execute(design, root, tmp_path / "cache")
    report = s.analyze(root, design, "A")
    assert report["passed"]
    package = s.summarize(tmp_path)
    with ZipFile(package) as z:
        assert z.testzip() is None
        assert {"curves.png", "A/targets.json", "comparison.csv", "A/analysis.json"} <= set(
            z.namelist()
        )
        assert not any("approval" in name for name in z.namelist())
        rows = json.loads(z.read("A/completed.json"))
        assert len(rows) == 4
        p = root / rows[1]["path"]
        assert (
            s.tensor_hash(load_file(p / "adapter.safetensors").items()) == rows[1]["model_sha256"]
        )
        assert len(s.read(p / "results.json")["evaluation"]["dev"]["rows"][0]["logq"]) == 16
    s.put(p / "evidence.json", {})
    with pytest.raises(ValueError, match="modified file"):
        s.analyze(root, design, "A")
