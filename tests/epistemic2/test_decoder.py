import pytest
import torch
from experiments.epistemic2.decoding import Adapter, CausalDecoder, Grammar, attach, reference
from experiments.epistemic2.objectives import loss


def test_placement_and_reference():
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        base = torch.nn.Linear(5, 8, device="meta", dtype=dtype)
        a = Adapter(base, 2, 4)
        assert {x.device.type for x in a.parameters()} == {"meta"}
        assert a.left.dtype == a.right.dtype == torch.float32
        assert not base.weight.requires_grad
    a = Adapter(torch.nn.Linear(4, 3), 2, 4)
    with pytest.raises(RuntimeError), reference(a):
        assert not a.enabled
        raise RuntimeError
    assert a.enabled


def tiny(family, dtype):
    t = pytest.importorskip("transformers")
    cfg, model = (
        (t.Qwen2Config, t.Qwen2ForCausalLM)
        if family == "qwen2"
        else (t.LlamaConfig, t.LlamaForCausalLM)
    )
    torch.manual_seed(70)
    conf = cfg(
        vocab_size=40,
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        pad_token_id=1,
        eos_token_id=1,
        attention_dropout=0.0,
    )
    lm = model(conf).to(dtype=dtype)
    attach(lm, rank=4, alpha=8, layers=2)
    return CausalDecoder(lm, Grammar(((21, 5, 18, 7), (3, 23), (20, 12)), 1, 1))


@pytest.mark.parametrize("family", ["llama", "qwen2"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_probability_train(family, dtype):
    d = tiny(family, dtype)
    ctx = [[8, 9, 10, 11], [4, 9]]
    all_h = torch.arange(16).repeat(2, 1)
    q, b = d.score(ctx, all_h, 1.4, 0.15)
    torch.testing.assert_close(q.exp().sum(-1), torch.ones(2))
    torch.testing.assert_close(b.exp().sum(-1), torch.ones(2))
    assert not torch.allclose(q, b)
    # Independent verification with the entire vocab, one unpadded prompt at a time.
    g = d.grammar
    tol = {torch.float32: 1e-5, torch.float16: 0.004, torch.bfloat16: 0.02}[dtype]
    for i, prompt in enumerate(ctx):
        idx = g.unpack(all_h[i])
        seq = torch.cat(
            [torch.tensor([prompt] * 16), g.encode(idx), torch.ones(16, 1, dtype=torch.long)],
            dim=-1,
        )
        logits = d.lm(
            input_ids=seq, attention_mask=torch.ones_like(seq), use_cache=False
        ).logits.float()
        check = 0
        for j, ids in enumerate([*g.slots, (g.eos,)]):
            look = logits[:, len(prompt) + j - 1, list(ids)].log_softmax(-1)
            check = check + look[torch.arange(16), idx[:, j] if j < 3 else 0]
        torch.testing.assert_close(q[i], check, atol=tol, rtol=0)
    h, lp, lb = d.sample(ctx, 63, torch.Generator().manual_seed(231), 1.4, 0.15)
    torch.testing.assert_close(q.gather(1, h), lp, atol=tol, rtol=0)
    torch.testing.assert_close(b.gather(1, h), lb, atol=tol, rtol=0)
    assert lp.dtype == torch.float32
    params = [p for p in d.lm.parameters() if p.requires_grad]
    before = {k: v.clone() for k, v in d.lm.named_parameters() if not v.requires_grad}
    opt = torch.optim.AdamW(params, lr=0.02)
    for _k in range(3):
        fresh = d.score(ctx, h)[0]
        x = loss("hellinger", fresh, joint=-h.double() * 1.6).mean()
        opt.zero_grad()
        x.backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in params)
        assert sum(p.grad.norm() for p in params) > 0
        opt.step()
    assert all(torch.equal(before[k], p) for k, p in d.lm.named_parameters() if k in before)
    assert not torch.equal(q, d.score(ctx, all_h)[0])
    with reference(d):
        torch.testing.assert_close(q, d.score(ctx, all_h)[0], atol=0, rtol=0)
