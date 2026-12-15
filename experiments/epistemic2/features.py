"""Frozen GPT-1 prefix features for a CPU readout study, no downloaded code execution."""

import argparse
import hashlib
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .decoding import Adapter, Decoder, Grammar
from .worlds import create_splits, fingerprint, render

GPT = "a69b5c43b0452462890bca8ff92fb75dee9290cf"
STYLES = ("compact", "plain", "paraphrase", "reorder", "framing")
WORDS = (("normal", "change", "unusual", "rare"), ("low", "high"), ("direct", "shared"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(root, random):
    from tokenizers.models import BPE
    from transformers import OpenAIGPTConfig, OpenAIGPTModel

    manifest = json.loads(Path(__file__).with_name("gpt1.json").read_text())
    for name, expected in manifest.items():
        if digest(root / name) != expected:
            raise ValueError(f"unverified {name}")
    # Inputs are restricted to space-separated lowercase ASCII words, digits and punctuation.
    bpe = BPE.from_file(
        str(root / "encoder_bpe_40000.json"),
        str(root / "vocab_40000.bpe"),
        end_of_word_suffix="</w>",
    )

    def encode(text):
        ids = []
        for word in text.split():
            units = bpe.tokenize(word)
            if "".join(u.value for u in units) != word + "</w>":
                raise ValueError(f"unrecognized input {word}")
            ids.extend(u.id for u in units)
        return ids

    slots = tuple(tuple(encode(w)[0] for w in row) for row in WORDS)
    if any(len(encode(w)) != 1 for row in WORDS for w in row):
        raise ValueError("grammar")
    grammar = Grammar(slots, encode("end")[0], 0)
    torch.manual_seed(87142)
    lm = OpenAIGPTModel(
        OpenAIGPTConfig(
            vocab_size=40478,
            n_positions=512,
            n_layer=12,
            n_head=12,
            n_embd=768,
            afn="gelu",  # Original 2018 tanh approximation.
            layer_norm_epsilon=1e-5,
        )
    )
    lm.eval().requires_grad_(False)
    if not random:
        shapes = json.loads((root / "params_shapes.json").read_text())
        packed = np.concatenate(
            [np.load(root / f"params_{i}.npy", allow_pickle=False) for i in range(10)]
        )
        params = [lm.positions_embed.weight, lm.tokens_embed.weight]
        for block in lm.h:
            for module in [
                block.attn.c_attn,
                block.attn.c_proj,
                block.ln_1,
                block.mlp.c_fc,
                block.mlp.c_proj,
                block.ln_2,
            ]:
                params.extend([module.weight, module.bias])
        pos = 0
        for w, shape in zip(params, shapes, strict=True):
            k = int(np.prod(shape))
            val = torch.from_numpy(packed[pos : pos + k].reshape(shape).squeeze())
            if val.shape != w.shape:
                raise ValueError("tensor alignment")
            w.copy_(val)
            pos += k
        if pos != packed.size or pos != 116534784:
            raise ValueError("unexpected tensor file")
    return lm, grammar, encode


def packed_prefixes(lm, prompts, slots):
    """Same-position siblings attend to their own ancestors only. No hypothesis scores here."""
    first, second, _ = slots
    extra = list(first) + list(second) * 4
    p = max(map(len, prompts))
    width = p + len(extra)
    ids = torch.zeros(len(prompts), width, dtype=torch.long)
    positions = torch.arange(width).repeat(len(prompts), 1)
    keep = torch.zeros(len(prompts), width, width, dtype=torch.bool)
    for row, prompt in enumerate(prompts):
        n = len(prompt)
        ids[row, p - n :] = torch.tensor(prompt + extra)
        positions[row, p - n : p] = torch.arange(n)
        positions[row, p : p + 4] = n
        positions[row, p + 4 :] = n + 1
        keep[row].fill_diagonal_(True)
        keep[row, p - n : p, p - n : p] = torch.ones(n, n, dtype=torch.bool).tril()
        keep[row, p:, p - n : p] = True
        for j in range(8):
            keep[row, p + 4 + j, p + j // 2] = True
    h = lm.tokens_embed(ids) + lm.positions_embed(positions)
    for layer in lm.h:
        q, k, v = [
            x.view(len(prompts), width, 12, 64).transpose(1, 2)
            for x in layer.attn.c_attn(h).chunk(3, dim=-1)
        ]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=keep[:, None])
        a = layer.ln_1(h + layer.attn.c_proj(y.transpose(1, 2).reshape_as(h)))
        h = layer.ln_2(a + layer.mlp(a))
    return h[:, p - 1 :].contiguous()


def check_tree(lm, prompt, tree, grammar):
    inp = [prompt + [m, s] for m in grammar.slots[0] for s in grammar.slots[1]]
    standard = lm(input_ids=torch.tensor(inp)).last_hidden_state[:, -3:]
    ref = torch.cat([standard[:1, 0], standard[::2, 1], standard[:, 2]])
    err = float((ref - tree).abs().max())
    torch.testing.assert_close(tree, ref, rtol=3e-4, atol=2e-4)
    return err


class FeatureDecoder(Decoder):
    """Rank-r update to the permitted output rows. Frozen input embeddings stay tied to base."""

    def __init__(self, bundle, rank=8, neutral=False):
        super().__init__()
        self.grammar = bundle["grammar"]
        self.features = bundle["features"]
        rows = bundle["output"]
        base = nn.Linear(rows.shape[1], 8, bias=False)
        base.weight.data.copy_(torch.zeros_like(rows) if neutral else rows)
        self.readout = Adapter(base, rank, 2 * rank)
        self.risk_head = nn.Linear(rows.shape[1], 1)

    def logits(self, contexts, prefix):
        b, g, n = prefix.shape
        indices = [prefix.new_zeros((b, g))]
        if n:
            indices.append(1 + prefix[..., 0])
        if n > 1:
            indices.append(5 + 2 * prefix[..., 0] + prefix[..., 1])
        x = self.features[torch.tensor(contexts)[:, None, None], torch.stack(indices, -1)]
        out = self.readout(x)
        return [
            out[:, :, j, sl]
            for j, sl in enumerate((slice(0, 4), slice(4, 6), slice(6, 8))[: n + 1])
        ]

    def risk(self, contexts):
        return self.risk_head(self.features[contexts, 0]).flatten()


def read_cache(path, splits):
    if digest(path) != path.with_suffix(".sha256").read_text().strip():
        raise ValueError("cache changed")
    with np.load(path, allow_pickle=False) as z:
        if str(z["split"]) != fingerprint(splits):
            raise ValueError("split changed")
        slots = tuple(tuple(int(x) for x in row) for row in np.split(z["tokens"], [4, 6]))
        return {
            "grammar": Grammar(slots, int(z["eos"]), 0),
            "features": torch.tensor(z["features"]),
            "output": torch.tensor(z["output"]),
            "keys": list(z["keys"]),
            "random": bool(z["random"]),
        }


@torch.no_grad()
def extract(root, out, random=False):
    start = time.perf_counter()
    tick = time.process_time()
    lm, grammar, encode = load(root, random)
    splits = create_splits()
    inputs = {}
    for split, cs in splits.items():
        for style in STYLES:
            if style not in ("compact", "plain") and split != "dev":
                continue
            for c in cs:
                inputs[c.key + "-" + style] = encode(render(c, style))
    if len(set(map(tuple, inputs.values()))) != len(inputs):
        raise ValueError("token collision")
    keys = sorted(inputs, key=lambda k: len(inputs[k]))
    # Features are external scratch artifacts.
    data = []
    errors = []
    before = time.perf_counter()
    for i in range(0, len(keys), 12):
        prompts = [inputs[k] for k in keys[i : i + 12]]
        states = packed_prefixes(lm, prompts, grammar.slots)
        if i in (0, 120, 240, 360):
            errors.append(check_tree(lm, prompts[0], states[0], grammar))
        data.append(states)
    elapsed = time.perf_counter() - before
    tokens = sum(map(list, grammar.slots), [])
    merged = torch.cat(data).numpy()
    with out.open("xb") as f:
        np.savez(
            f,
            features=merged,
            output=lm.tokens_embed.weight[tokens].numpy(),
            keys=keys,
            tokens=tokens,
            eos=grammar.eos,
            split=fingerprint(splits),
            random=random,
        )
    out.with_suffix(".sha256").write_text(digest(out) + "\n")
    print(
        json.dumps(
            {
                "model": "random-gpt1" if random else "gpt1",
                "revision": GPT,
                "seed": 87142,
                "params": sum(p.numel() for p in lm.parameters()),
                "cache_shape": list(merged.shape),
                "cache_sha256": digest(out),
                "encoder_manifest_sha256": digest(Path(__file__).with_name("gpt1.json")),
                "features_sha256": hashlib.sha256(merged.tobytes()).hexdigest(),
                "slot_ids": tokens,
                "prompt_tokens": sum(map(len, inputs.values())),
                "contexts": len(keys),
                "sibling_reference_max_error": max(errors),
                "split": fingerprint(splits),
                "feature_seconds": elapsed,
                "wall_s": time.perf_counter() - start,
                "cpu_s": time.process_time() - tick,
                "peak_MiB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--random", action="store_true")
    a = p.parse_args()
    extract(a.root, a.output, a.random)
