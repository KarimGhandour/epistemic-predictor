import json

import pytest
import torch
from experiments.epistemic2 import campaign, staged
from experiments.epistemic2.decoding import CausalDecoder, PrefixDecoder, attach
from experiments.epistemic2.engine import Fit, Train
from experiments.epistemic2.panels import Input
from experiments.epistemic2.parity import qualify
from experiments.epistemic2.storage import seeded, tensor_hash
from experiments.epistemic2.worlds import create_splits


def setup(dtype):
    pytest.importorskip("transformers")
    base, grammar = campaign.fixture()
    seeded(715101)
    model = PrefixDecoder(attach(base.to(dtype), layers=2), grammar).eval()
    data = {
        k: [Input(c, campaign.codes(c), "fixture") for c in create_splits()[k][:n]]
        for k, n in [("train", 16), ("dev", 4)]
    }
    cfg = Fit(**staged.plan("A")["jobs"][2]["fit"])
    return model, data, cfg


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float16])
def test_prefix(dtype, tmp_path):
    model, data, cfg = setup(dtype)
    info = qualify(model, data, cfg, lambda: None, tmp_path / "probe.json", "local-fixture")
    assert info["passed"] and info["indices"] == [1, 13] and info["updates"] == 0
    assert info["max_fp32_dense_difference"] < 5e-5
    assert info["prefix"]["target"] == info["prefix"]["behavior"]
    assert len(info["prefix"]["digits"][0]) == 8
    ctx = [[2, 5], [3, 8, 9, 20, 7]]
    ids = torch.arange(16).expand(2, -1)
    q, b = model.score(ctx, ids, 1.25, 0.2)
    assert not torch.equal(q, b)
    h, lq, lb = model.sample(ctx, 32, torch.Generator().manual_seed(715133), 1.25, 0.2)
    for full, fresh in [(q, lq), (b, lb)]:
        assert full.requires_grad and not fresh.requires_grad
        torch.testing.assert_close(full.exp().sum(-1), torch.ones(2))
        torch.testing.assert_close(full.gather(1, h), fresh, atol=5e-5, rtol=0)
    before = tensor_hash((n, p) for n, p in model.named_parameters() if not p.requires_grad)
    train = Train(model, data, cfg, {}, tmp_path)
    train.advance()
    train.verify()
    assert train.history[0]["grad"] > 0
    assert before == tensor_hash((n, p) for n, p in model.named_parameters() if not p.requires_grad)
    assert json.loads(next(tmp_path.glob("parity-batch-*")).read_text())["contexts"] == [1, 13]


def test_gradient_and_order():
    model, data, cfg = setup(torch.float32)
    standard = CausalDecoder(model.lm, model.grammar)
    ids = torch.tensor([[0, 15, 5, 0], [7, 3, 1, 15]])
    ctx = [[1, 9, 10], [4, 7]]
    args = [p for p in model.lm.parameters() if p.requires_grad]

    def gradients(m):
        return torch.autograd.grad(m.score(ctx, ids)[0].sum(), args)

    for a, b in zip(gradients(standard), gradients(model), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-6)


def test_cancelled_slot_error_stops(tmp_path, monkeypatch):
    model, data, cfg = setup(torch.bfloat16)
    original = model.score
    train = Train(model, data, cfg, {}, tmp_path)

    def altered(*args, **kwargs):
        result = original(*args, **kwargs)
        trace = kwargs["trace"]
        trace[0] = (trace[0][0] + 0.12, trace[0][1])
        trace[1] = (trace[1][0] - 0.12, trace[1][1])
        return result

    monkeypatch.setattr(model, "score", altered)
    with pytest.raises(FloatingPointError, match="token mismatch"):
        train.advance()
    assert train.step == 0


def test_probe_separation(tmp_path):
    assert staged.plan("P")["jobs"] == []
    assert staged.describe(tmp_path, "P", "bf16", 180, 10000)["updates"] == 0
    with pytest.raises(ValueError):
        staged.describe(tmp_path, "P", "bf16", 181, 10000)
    with pytest.raises(PermissionError):
        staged.authorize(tmp_path, tmp_path, "A", "bf16", 180, 10000, "AUTHORIZE P")
