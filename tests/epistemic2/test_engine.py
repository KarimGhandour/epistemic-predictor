import copy
import json
import random
from dataclasses import replace

import numpy as np
import pytest
import torch
from experiments.epistemic2.decoding import Grammar
from experiments.epistemic2.engine import Fit, Train
from experiments.epistemic2.features import FeatureDecoder
from experiments.epistemic2.objectives import ARMS
from experiments.epistemic2.panels import Input
from experiments.epistemic2.storage import Halt, restore, seeded
from experiments.epistemic2.symbolic import Symbolic, tables
from experiments.epistemic2.worlds import create_splits


def factory(tmp, arm="hellinger", seed=14, config=None, device="cpu", guard=None, symbolic=False):
    seeded(seed, device)
    splits = create_splits(n=5, m=3)
    splits = {k: v for k, v in splits.items() if k in ("dev", "train")}
    if symbolic:
        net = Symbolic()
        data = tables(splits)
    else:
        net = FeatureDecoder(
            dict(
                grammar=Grammar(((3, 4, 5, 6), (7, 8), (9, 10)), 1, 0),
                features=torch.randn(8, 13, 15),
                output=torch.randn(8, 15),
            ),
            rank=3,
        )
        data = {
            k: [Input(c, i + (0 if k == "dev" else 3), "test") for i, c in enumerate(cs)]
            for k, cs in splits.items()
        }
    mod = arm in ("vargrad", "hellinger", "tb", "forward", "rtb")
    cfg = config or Fit(
        arm,
        seed=seed,
        batch=4,
        accum=2,
        steps=1 if arm == "frozen" else 7,
        group=6,
        replay=2 if mod else 0,
        temp=1.2 if mod else 1.0,
        eps=0.05 if mod else 0.0,
        eval_every=3,
        save_every=2,
        trace=True,
    )
    return Train(net, data, cfg, dict(model="test"), tmp, guard=guard)


def equal(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            equal(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        for x, y in zip(a, b, strict=True):
            equal(x, y)
    elif torch.is_tensor(a):
        assert torch.equal(a, b)
    else:
        assert a == b


@pytest.mark.parametrize("arm", ARMS)
def test_resume(arm, tmp_path):
    a = factory(tmp_path / "run", arm)
    one = a.run()
    before = restore(a.directory, a.id)
    events = [random.random(), np.random.rand(), torch.rand(1)]
    b = factory(tmp_path / "resume", arm)
    if arm != "frozen":
        assert b.run(pause_at=4)["step"] == 4
    else:
        b.run()
    c = factory(tmp_path / "resume", arm)
    random.random()
    torch.rand(5)
    np.random.rand()
    other = c.run(resume=True)
    after = restore(c.directory, c.id)
    equal(events, [random.random(), np.random.rand(), torch.rand(1)])
    for k in (
        "params",
        "opt",
        "scheduler",
        "scaler",
        "rng",
        "trace",
        "history",
        "buffer",
        "seen",
        "test",
        "ref",
    ):
        equal(before[k], after[k])
    assert one["trained_sha256"] == other["trained_sha256"]
    for k, x in one["counters"].items():
        if k not in ("train_s", "eval_s"):
            assert x == other["counters"][k]
    if b.cfg.replay:
        assert b.buffer[0] and other["counters"]["replay"] > 0
    if arm == "frozen":
        assert one["counters"]["scores"] == 0
    elif arm in ("distill", "risk"):
        assert one["counters"]["scores"] == 16 * 7 * 4 * 2
    else:
        assert one["counters"]["scores"] == 6 * 7 * 4 * 2
    assert after["resources"]["wall_s"] >= b.meter.prior.get("wall_s", 0)


def test_paired_updates(tmp_path):
    a = factory(tmp_path / "a", "entropy")
    b = factory(tmp_path / "b", "vargrad", config=replace(a.cfg, arm="vargrad"))
    x = a.run()
    y = b.run()
    assert [r["visits"] for r in x["history"]] == [r["visits"] for r in y["history"]]
    assert x["metadata"]["init"] == y["metadata"]["init"]
    z = factory(tmp_path / "z", "risk", symbolic=True).run()
    assert "tv" not in z["evaluation"]["dev"]
    with pytest.raises(ValueError):
        Fit("grpo", eps=0.01)
    with pytest.raises(ValueError):
        Fit("entropy", replay=1)
    with pytest.raises(ValueError):
        Fit("entropy", temp=1.3)


def test_resume_identity(tmp_path):
    train = factory(tmp_path)
    train.run(pause_at=2)
    with pytest.raises(FileExistsError):
        factory(tmp_path).run()
    with pytest.raises(ValueError):
        factory(tmp_path, seed=15).run(resume=True)
    with pytest.raises(ValueError):
        factory(tmp_path, config=replace(train.cfg, lr=0.02)).run(resume=True)
    data = copy.deepcopy(train.data)
    data["train"].reverse()
    with pytest.raises(ValueError):
        Train(train.model, data, train.cfg, dict(model="test"), tmp_path).run(resume=True)
    pointer = json.loads((tmp_path / "active.json").read_text())
    (tmp_path / f"state-{pointer['slot']}.pt").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="digest"):
        factory(tmp_path).run(resume=True)


@pytest.mark.parametrize("issue", ["oom", "guard", "nonfinite", "interrupt"])
def test_stops(tmp_path, issue):
    a = factory(tmp_path)
    step = a.advance

    def injected():
        step()
        if a.step < 3:
            return
        if issue == "oom":
            raise torch.OutOfMemoryError()
        if issue == "guard":
            raise Halt()
        if issue == "interrupt":
            raise KeyboardInterrupt
        if issue == "nonfinite":
            a.active["readout.left"].data.fill_(float("nan"))

    a.advance = injected
    with pytest.raises((KeyboardInterrupt, Halt, torch.OutOfMemoryError, FloatingPointError)):
        a.run()
    report = json.loads(next(tmp_path.glob("stop-*.json")).read_text())
    assert report["reason"] == issue and report["last_valid"]["step"] in (2, 3)
    recovered = factory(tmp_path).run(resume=True)
    assert recovered["resources"]["wall_s"] > report["resources"]["wall_s"]
    assert recovered["trained_sha256"] == factory(tmp_path / "separate").run()["trained_sha256"]
