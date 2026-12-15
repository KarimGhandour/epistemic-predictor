"""Final GPT-1 attention sensitivity with frozen lower layers. CPU development only."""

import argparse
import copy
import json
import resource
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .decoding import Adapter
from .features import GPT, STYLES, FeatureDecoder, digest, load, packed_prefixes, read_cache
from .storage import put
from .worlds import create_splits, render


class LastLayer(nn.Module):
    """Q/V adapters in GPT's twelfth layer, frozen K and frozen MLP/output."""

    def __init__(self, base, rank):
        super().__init__()
        # Conv1D in OpenAI GPT uses (input,output) rather than (output,input).
        proj = base.attn.c_attn
        for j, name in enumerate(("q", "k", "v")):
            start = j * 768
            layer = nn.Linear(768, 768)
            layer.weight.data.copy_(proj.weight[:, start : start + 768].T)
            layer.bias.data.copy_(proj.bias[start : start + 768])
            layer.requires_grad_(False)
            setattr(self, name, layer if name == "k" else Adapter(layer, rank, 2 * rank))
        self.o = copy.deepcopy(base.attn.c_proj).requires_grad_(False)
        self.n1 = copy.deepcopy(base.ln_1).requires_grad_(False)
        self.n2 = copy.deepcopy(base.ln_2).requires_grad_(False)
        self.mlp = copy.deepcopy(base.mlp).requires_grad_(False)

    def forward(self, x, mask, nodes):
        b = len(x)

        def split(t):
            return t.reshape(b, -1, 12, 64).transpose(1, 2)

        selection = x[:, -13:][:, :nodes]
        q, k, v = split(self.q(selection)), split(self.k(x)), split(self.v(x))
        result = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, :nodes])
        a = self.n1(selection + self.o(result.transpose(1, 2).reshape_as(selection)))
        return self.n2(a + self.mlp(a))


class AttentionDecoder(FeatureDecoder):
    def __init__(self, pack, rank=8):
        nn.Module.__init__(self)
        self.grammar = pack["grammar"]
        self.features = pack["lower"]
        self.register_buffer("keep", pack["mask"])
        self.register_buffer("weights", pack["output"])
        self.lm = LastLayer(pack["layer"], rank)
        self.risk_head = nn.Linear(768, 1)

    def hidden(self, contexts, nodes):
        return self.lm(self.features[contexts], self.keep[contexts], nodes)

    def logits(self, contexts, prefix):
        b, g, n = prefix.shape
        states = self.hidden(contexts, (1, 5, 13)[n])
        nodes = [prefix.new_zeros((b, g))]
        if n:
            nodes.append(1 + prefix[..., 0])
        if n == 2:
            nodes.append(5 + 2 * prefix[..., 0] + prefix[..., 1])
        rows = F.linear(states, self.weights)
        return [
            rows[torch.arange(b)[:, None], ix, part]
            for ix, part in zip(
                nodes, (slice(0, 4), slice(4, 6), slice(6, 8))[: n + 1], strict=True
            )
        ]

    def risk(self, contexts):
        return self.risk_head(self.hidden(contexts, 1)[:, 0]).flatten()


@torch.no_grad()
def parity(frozen, pack, decoder, idx):
    """Materialize the learned updates in a private scratch model, then restore base."""
    proj = frozen.h[-1].attn.c_attn
    before = proj.weight.detach().clone()
    m, s, _ = pack["grammar"].slots
    prompt = pack["ids"][idx]
    inp = torch.tensor([prompt + [a, b] for a in m for b in s])
    try:
        for start, mod in ((0, decoder.lm.q), (1536, decoder.lm.v)):
            proj.weight[:, start : start + 768].add_((mod.right @ mod.left).T * mod.scale)
        ref = frozen(input_ids=inp).last_hidden_state[:, -3:]
        ref = torch.cat([ref[:1, 0], ref[::2, 1], ref[:, 2]])
        cur = decoder.hidden([idx], 13)[0]
        torch.testing.assert_close(cur, ref, atol=2e-4, rtol=0.0003)
        return float((cur - ref).abs().max())
    finally:
        proj.weight.copy_(before)


def data_from(cache, kind):
    raw = read_cache(cache / (kind + ".npz"), create_splits())
    path = cache / (kind + "-attention.pt")
    receipt = json.loads(path.with_suffix(".json").read_text())
    if digest(path) != receipt["sha256"]:
        raise ValueError("prefix cache changed")
    aux = torch.load(path, weights_only=True, map_location="cpu")
    if aux.pop("keys") != list(raw["keys"]):
        raise ValueError("key alignment")
    from transformers import OpenAIGPTConfig
    from transformers.models.openai.modeling_openai import Block

    layer = Block(
        512,
        OpenAIGPTConfig(n_positions=512, n_embd=768, n_head=12, n_layer=12, afn="gelu"),
        scale=True,
    )
    layer.load_state_dict(aux.pop("layer"))
    return {**raw, **aux, "layer": layer.eval().requires_grad_(False)}, receipt


@torch.no_grad()
def prepare(root, cache, kind):
    start = time.perf_counter()
    cpu = time.process_time()
    raw = read_cache(cache / (kind + ".npz"), create_splits())
    if raw["random"] != (kind == "random"):
        raise ValueError("wrong cache")
    frozen, grammar, encode = load(root, raw["random"])
    assert grammar == raw["grammar"]
    texts = {
        c.key + "-" + st: encode(render(c, st))
        for k, v in create_splits().items()
        for c in v
        for st in STYLES
        if k == "dev" or st in STYLES[:2]
    }
    ids = [texts[k] for k in raw["keys"]]
    width = max(map(len, ids)) + 12
    lower = torch.zeros(len(ids), width, 768)
    keep = torch.zeros(len(ids), 13, width, dtype=torch.bool)
    mean_embedding = torch.zeros(len(ids), 768)
    for i, words in enumerate(ids):
        keep[i, :, width - 12 - len(words) : width - 12] = True
        for j in range(12):
            keep[i, 1 + j, width - 12 + j] = True
        for j in range(8):
            keep[i, 5 + j, width - 12 + j // 2] = True
        mean_embedding[i] = frozen.tokens_embed(torch.tensor(words)).mean(0)
    captured = []

    def hook(m, inputs):
        captured.append(inputs[0])

    base = frozen.h[-1]
    handle = base.attn.c_attn.register_forward_pre_hook(hook)
    try:
        for i in range(0, len(ids), 12):
            state = packed_prefixes(frozen, ids[i : i + 12], grammar.slots)
            torch.testing.assert_close(state, raw["features"][i : i + 12], rtol=3e-4, atol=2e-4)
            x = captured.pop()
            lower[i : i + len(x), -x.shape[1] :] = x
    finally:
        handle.remove()
    path = cache / (kind + "-attention.pt")
    pack = dict(
        lower=lower, mask=keep, bag=mean_embedding, ids=ids, keys=list(map(str, raw["keys"]))
    )
    with path.open("xb") as f:
        torch.save({**pack, "layer": base.state_dict()}, f)
    active = {**raw, **pack, "layer": base}
    decoder = AttentionDecoder(active).eval()
    zero = []
    for i in range(0, len(ids), 16):
        observed = decoder.hidden(list(range(i, min(len(ids), i + 16))), 13)
        desired = raw["features"][i : i + 16]
        torch.testing.assert_close(observed, desired, rtol=3e-4, atol=2e-4)
        zero.append(float((observed - desired).abs().max()))
    for mod in [decoder.lm.q, decoder.lm.v]:
        mod.right.normal_(0, 0.007)
    errors = [parity(frozen, active, decoder, i) for i in (0, 100, 200, 300, 367)]
    info = dict(
        kind=kind,
        revision=GPT,
        sha256=digest(path),
        zero_init_error=max(zero),
        nonzero_error=max(errors),
        shape=list(lower.shape),
        wall_s=time.perf_counter() - start,
        cpu_s=time.process_time() - cpu,
        rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    put(path.with_suffix(".json"), info)
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("kind", choices=["pre", "random"])
    args = parser.parse_args()
    prepare(args.model, args.cache, args.kind)
