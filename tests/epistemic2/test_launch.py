import datetime as dt
import hashlib
import zipfile
from types import SimpleNamespace

import pytest
import torch
from experiments.epistemic2 import hub
from experiments.epistemic2.campaign import execute, export, make_plan
from experiments.epistemic2.features import digest
from experiments.epistemic2.panels import identity
from experiments.epistemic2.permit import Halt, Reservation, Session, approval
from experiments.epistemic2.storage import put
from experiments.epistemic2.worlds import create_splits, render


def template(plan, root):
    # Synthetic approval used only in pure validation and simulated ledger tests.
    return dict(
        campaign="EPISTEMIC2-LH001",
        gpu_authorized=True,
        gates_reviewed=True,
        license_reviewed=True,
        grant="fixture-grant",
        plan_sha256=identity(plan),
        output=str(root.resolve()),
        mode=plan["mode"],
        seconds=350,
        memory_MiB=8000,
        expires_utc=(dt.datetime.now(dt.UTC) + dt.timedelta(minutes=10)).isoformat(),
    )


def test_approval_gates(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("touched GPU"))
    with pytest.raises(PermissionError):
        execute(make_plan("B"), tmp_path, tmp_path)
    for m in ("C", "D"):
        p = make_plan(m)
        with pytest.raises(PermissionError):
            execute(p, tmp_path, tmp_path)
    c = make_plan("C")
    file = tmp_path / "artificial-fixture.json"
    a = template(c, tmp_path)
    put(file, a)
    assert approval(file, c, tmp_path) == a
    assert not Session(c, file, tmp_path).approved
    for bad in (
        {"seconds": 601},
        {"seconds": 0},
        {"memory_MiB": 99999},
        {"license_reviewed": False},
        {"gpu_authorized": "true"},
        {"expires_utc": "2020-01-01T00:00:00+00:00"},
        {"mode": "D"},
    ):
        put(file, {**a, **bad})
        with pytest.raises(PermissionError):
            approval(file, c, tmp_path)
    put(file, a)
    with pytest.raises(PermissionError):
        approval(file, make_plan("C", dtype="fp16"), tmp_path)
    with pytest.raises(PermissionError):
        approval(file, c, tmp_path / "other")
    d = make_plan("D", freeze="f" * 40)
    b = template(d, tmp_path)
    put(file, b)
    with pytest.raises(PermissionError):
        approval(file, d, tmp_path)
    put(file, dict(**b, profile_reviewed=True, integration_reviewed=True, approved_freeze="f" * 40))
    with pytest.raises(PermissionError, match="protocol"):
        approval(file, d, tmp_path)
    proto = tmp_path / "protocol.json"
    put(
        proto,
        dict(
            matrix_sha256=identity({**d, "freeze": None}),
            status="frozen-development",
            primary_metric="TV",
            sampling_unit="paired seed",
            analysis="fixed paired",
            primary_contrast="vs supervised",
            stopping_rule="fixed",
        ),
    )
    receipt = dict(
        **b,
        profile_reviewed=True,
        integration_reviewed=True,
        approved_freeze="f" * 40,
        protocol_sha256=digest(proto),
    )
    put(file, receipt)
    assert approval(file, d, tmp_path, proto)["mode"] == "D"
    put(proto, {"status": "corrupted"})
    with pytest.raises(PermissionError, match="protocol"):
        approval(file, d, tmp_path, proto)
    put(file, dict(receipt, protocol_sha256=digest(proto)))
    with pytest.raises(PermissionError, match="design"):
        approval(file, d, tmp_path, proto)
    with pytest.raises(ValueError):
        make_plan("D", arms=["hellinger"])
    with pytest.raises(ValueError):
        make_plan("C", stage="development")
    with pytest.raises(ValueError):
        make_plan("B", key="qwen")
    assert {v["fit"]["arm"] for v in make_plan("C", stage="integration")["jobs"]} == {
        "distill",
        "risk",
        "hellinger",
        "vargrad",
        "grpo",
        "entropy",
        "frozen",
    }


def test_time_reservation(tmp_path):
    a = template(make_plan("C"), tmp_path)
    t = [0.0]

    def now():
        return t[0]

    r = Reservation(tmp_path, a, clock=now)
    t[0] = 110
    r.check()
    assert r.reserved == 230
    t[0] = 114
    r.close("pause", {})
    # Next attempt dies before releasing its reserved time.
    r = Reservation(tmp_path, a, clock=now)
    assert r.previous == 114
    t[0] = 115
    r = Reservation(tmp_path, a, clock=now)
    assert r.previous == 234
    t[0] += 89
    with pytest.raises(Halt):
        r.check()
    with pytest.raises(PermissionError):
        Reservation(tmp_path, {**a, "seconds": 600}, clock=now)


def test_sharded_outputs(tmp_path):
    (tmp_path / "approval.json").write_text("{}")
    (tmp_path / "model.safetensors").write_text("")
    d = tmp_path / "fit"
    d.mkdir()
    (d / "results.json").write_text("{}")
    assert zipfile.ZipFile(export(tmp_path)).namelist() == [f"{tmp_path.name}/fit/results.json"]


def test_license_checks():
    for info in (
        SimpleNamespace(id="different", sha="a", gated=False, card_data={}),
        SimpleNamespace(id="good", sha="a", gated=False, card_data={"license": "other"}),
        SimpleNamespace(id="good", sha="b", gated=False, card_data={"license": "apache-2.0"}),
    ):
        with pytest.raises(ValueError):
            hub.inspect_license("good", "a", info)


def offline_snapshot(tmp_path, monkeypatch, layers=1):
    from experiments.epistemic2.features import STYLES

    pytest.importorskip("tokenizers")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tr = pytest.importorskip("transformers")
    name, rev = "Fixture/test-qwen", "c" * 40
    monkeypatch.setitem(hub.PINS, "qwen", (name, rev, "qwen2"))
    path = tmp_path / "models--Fixture--test-qwen" / "snapshots" / rev
    path.mkdir(parents=True)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    cs = create_splits()
    tok.train_from_iterator(
        [render(c, st) for st in STYLES for group in cs.values() for c in group]
        + [" benign drift corrupt critical low high direct shared A B C D X Y"] * 3,
        trainers.BpeTrainer(special_tokens=["<pad>", "<eos>"], vocab_size=512, show_progress=False),
    )
    wrapped = tr.PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<eos>", pad_token="<pad>")
    wrapped.save_pretrained(path)
    net = tr.Qwen2ForCausalLM(
        tr.Qwen2Config(
            vocab_size=len(wrapped),
            hidden_size=32,
            num_hidden_layers=layers,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=64,
        )
    )
    net.save_pretrained(path)
    (path / "README.md").write_text("license: apache-2.0")
    files = {}
    for p in path.iterdir():
        if p.is_file() and p.name in hub.ALLOWED:
            n = p.stat().st_size
            files[p.name] = dict(
                bytes=n,
                sha256=digest(p),
                lfs=digest(p) if p.name.endswith("safetensors") else None,
                blob_id=hashlib.sha1(f"blob {n}\0".encode() + p.read_bytes()).hexdigest(),
            )
    put(
        tmp_path / "qwen.json",
        dict(repo=name, revision=rev, architecture="qwen2", license="apache-2.0", files=files),
    )
    return path


def test_real_offline_resolver(tmp_path, monkeypatch):
    p = offline_snapshot(tmp_path, monkeypatch)
    net, tok, rec = hub.load("qwen", tmp_path)
    assert (
        rec["resolved_snapshots"]["model.safetensors"] == rec["tokenizer"]["revision"] == "c" * 40
    )
    g = hub.grammar(tok)
    assert g.size == 16
    assert hub.check_prompt(tok, g, render(create_splits()["train"][0], "plain"))
    (p / "tokenizer.json").write_bytes(b"x")
    with pytest.raises(ValueError, match="size"):
        hub.load("qwen", tmp_path)


def test_cpu_preflight_before_gpu_contact(tmp_path, monkeypatch):
    from experiments.epistemic2 import preflight

    cache = tmp_path / "cache"
    path = offline_snapshot(cache, monkeypatch, 8)
    with pytest.raises(PermissionError):
        preflight.check("qwen", cache)
    ready = preflight.check("qwen", cache, offline=True, opt_in=True)
    assert ready["trainable_qv"] > 0 and ready["steps"] == 0 and ready["cases"]["train"] == 64
    grant = dict(cpu_preflight_sha256=digest(cache / "qwen-preflight.json"))
    assert ready == preflight.check_receipt("qwen", cache, grant)
    plan = make_plan("C")
    file = tmp_path / "receipt.json"
    root = tmp_path / "out"
    put(file, template(plan, root))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("premature CUDA contact"))
    with pytest.raises(PermissionError, match="compatibility"):
        execute(plan, root, cache, authorization=file)
    put(file, dict(template(plan, root), **grant))
    (path / "tokenizer.json").write_text("changed")
    with pytest.raises(ValueError, match="size"):
        execute(plan, root, cache, authorization=file)
    assert not root.exists()
