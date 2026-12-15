"""No Hub requests, paid services, external data or GPU discovery required."""

import zipfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from experiments.epistemic2 import benchmarks as bm
from experiments.epistemic2 import smol_replay as sr
from experiments.epistemic2.campaign import execute, export, fixture, make_plan
from experiments.epistemic2.decoding import CausalDecoder, attach, reference
from experiments.epistemic2.panels import panels
from experiments.epistemic2.permit import CpuLimit
from experiments.epistemic2.storage import put
from experiments.epistemic2.worlds import create_splits


def test_target_split_and_conditional_use():
    data = panels(create_splits(), encode=lambda s: tuple(s.encode()))
    lp = bm.truth(data)
    audit = bm.check_support(data, lp)
    assert (
        audit["parameters"]["match_train"] == []
        and audit["dev"]["order"] == audit["dev_reorder"]["order"]
    )
    base = lp["train"][0]
    aligned = bm.posterior_report(lp["dev"], lp["dev"])
    const = bm.posterior_report(lp["dev"], np.tile(base, (len(lp["dev"]), 1)))
    assert aligned["gain_tv"] > 0.1 and abs(aligned["tv"]) < 1e-14 and abs(const["gain_tv"]) < 1e-12
    lp["parameters"][0] = base
    with pytest.raises(ValueError, match="equivalence"):
        bm.check_support(data, lp)
    data["dev_paraphrase"].reverse()
    with pytest.raises(ValueError, match="unpaired"):
        bm.check_support(data, bm.truth(data))


def test_control_fitting_is_training_only():
    x = np.random.default_rng(7)
    data = panels(create_splits(), encode=lambda s: tuple(s.encode()))
    features = {k: x.normal(size=(len(rows), 40)) for k, rows in data.items()}
    lp = bm.truth(data)
    a = bm.probe(features, lp)
    lp.update({k: v[::-1] for k, v in lp.items() if k != "train"})
    b = bm.probe(features, lp)
    assert a["reg"] == b["reg"] and a["cv_tv"] == b["cv_tv"]
    assert a["panels"]["parameters"]["logq"] == b["panels"]["parameters"]["logq"]


def test_launcher_receipts_restart_and_tampering(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("CPU mode touched CUDA"))
    plan = make_plan("A", arms=["frozen", "hellinger", "risk", "rtb"])
    out, cache = tmp_path / "results", tmp_path / "cache"
    with pytest.raises(ValueError, match="registered"):
        execute(dict(plan, n_train=12), out, cache)
    rows = execute(plan, out, cache)
    with pytest.raises(FileExistsError):
        execute(plan, out, cache)
    assert execute(plan, out, cache, resume=True) == rows
    exported = zipfile.ZipFile(export(out))
    assert exported.testzip() is None and "results/controls.json" in exported.namelist()
    for r in rows:
        assert "results/" + r["path"] + "/evidence.json" in exported.namelist()
        assert (r["alignment_gain"] is None) == (r["arm"] == "risk")
    put(out / rows[0]["path"] / "results.json", {"edited": True})
    with pytest.raises(ValueError, match="results changed"):
        execute(plan, out, cache, resume=True)


def test_budget_arms_and_counterfactual_stage():
    for mode, stage in [("C", "integration"), ("D", "development")]:
        plan = make_plan(mode, stage)
        jobs = plan["jobs"]
        assert sum(job["fit"]["arm"] == "frozen" for job in jobs) == 1
        dist = {j["comparison"]: j for j in jobs if j["fit"]["arm"] == "distill"}
        g = next(j for j in jobs if j["fit"]["arm"] == "hellinger")
        assert dist["equal_updates"]["updates"] == g["updates"]
        assert dist["equal_scores"]["scores"] == g["scores"] == g["rollouts"]
        assert dist["equal_scores"]["updates"] * 2 == g["updates"]


def test_adapter_replay_cpu(tmp_path):
    with pytest.raises(PermissionError):
        sr.replay(tmp_path, tmp_path, tmp_path)
    with pytest.raises(ValueError, match="manifest"):
        fake = tmp_path / sr.RESULTS
        fake.mkdir(parents=True)
        (fake / "SHA256_INVENTORY.txt").write_text("bad")
        sr.verified(tmp_path)
    pytest.importorskip("transformers")
    lm, g = fixture()
    attach(lm, layers=2)
    fp = sr.backbone(lm)
    model = CausalDecoder(lm, g)
    prompts = [(14, 10, 9), (13, 11, 8), (9, 7)]
    before = sr.predict(model, prompts, CpuLimit(10))
    state = {
        n.replace(".left", ".lora_A").replace(".right", ".lora_B"): torch.ones_like(p) * 0.1
        for n, p in lm.named_parameters()
        if p.requires_grad
    }
    with pytest.raises(ValueError, match="topology"):
        sr.adapt(lm, {})
    sr.adapt(lm, state)
    after = sr.predict(model, prompts, CpuLimit(10))
    assert abs(before - after).max() > 1e-5 and sr.backbone(lm) == fp
    with reference(model):
        np.testing.assert_array_equal(sr.predict(model, prompts, CpuLimit(10)), before)
    p = np.exp(after)
    worlds = [SimpleNamespace(p_star=x, world_id=str(i)) for i, x in enumerate(p)]
    rows = [
        dict(world_id=str(i), tv=0.0, forward_kl=0.0, pred_risk=sum(x[10:]), true_risk=sum(x[10:]))
        for i, x in enumerate(p)
    ]
    raw = dict(tv_mean=0.0, forward_kl_mean=0.0, risk_mae=0.0, rare_mode_mae=0.0, rows=rows)
    flag = sr.panel_metrics(worlds, after, raw, {"0": [], "1": [], "2": ["train"]})
    assert flag["max_archive_abs_error"] < 1e-12
    rows.reverse()
    with pytest.raises(ValueError, match="ID order"):
        sr.panel_metrics(worlds, after, raw, {"0": [], "1": [], "2": ["train"]})


def test_unpinned_cache(tmp_path):
    pytest.importorskip("huggingface_hub")
    from experiments.epistemic2.hub import inspect_files

    put(
        tmp_path / "smol.json",
        dict(repo="fake", revision="main", license="apache-2.0", architecture="llama"),
    )
    with pytest.raises(ValueError, match="receipt"):
        inspect_files("smol", tmp_path)
