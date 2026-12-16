"""Local shape stress test with seeded random Qwen2 weights and unequal prompt lengths."""

from pathlib import Path

import torch
from experiments.epistemic2 import campaign, staged
from experiments.epistemic2.decoding import Grammar, PrefixDecoder, attach
from experiments.epistemic2.engine import Fit
from experiments.epistemic2.panels import Input
from experiments.epistemic2.parity import qualify
from experiments.epistemic2.storage import seeded
from experiments.epistemic2.worlds import create_splits
from transformers import Qwen2Config, Qwen2ForCausalLM


def run():
    torch.use_deterministic_algorithms(True)
    seeded(715101)
    base = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=64,
            hidden_size=128,
            intermediate_size=384,
            num_hidden_layers=24,
            num_attention_heads=8,
            num_key_value_heads=2,
            pad_token_id=0,
            eos_token_id=1,
            attention_dropout=0.0,
        )
    ).to(torch.bfloat16)
    model = PrefixDecoder(
        attach(base), Grammar(((20, 21, 22, 23), (25, 26), (27, 28)), 1, 0)
    ).eval()
    rows = [
        Input(c, (2,) * (50 + i) + campaign.codes(c), "fixture")
        for i, c in enumerate(create_splits()["train"][:16])
    ]
    cfg = Fit(**staged.plan("A")["jobs"][2]["fit"])
    result = qualify(
        model, {"train": rows}, cfg, lambda: None, Path("cpu-fixture.json"), "random-Qwen2-128"
    )
    print(result["lengths"], result["max_fp32_dense_difference"])
    for k in ("legacy", "legacy_math", "prefix", "legacy_fp32_math", "prefix_fp32_math"):
        print(k, result[k]["target"]["max_abs"], result[k]["normalization_error"])


if __name__ == "__main__":
    run()
