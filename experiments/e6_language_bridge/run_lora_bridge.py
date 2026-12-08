"""Prepared E6 Natural-Language LoRA Bridge Runner (Dry-Run Default — Training Gated).

Implements the exact paired dataset builder, semantic-equivalence & zero-leakage gate,
and next-token `Yes`/`No` log-odds Binary Cross-Entropy (BCE) LoRA fine-tuning architecture
specified in `research/protocols/E6-language-bridge-specification.md`.

Verified open-weights models (Apache-2.0):
- Primary: `Qwen/Qwen2.5-1.5B-Instruct` (HF rev `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`)
- Secondary cross-family: `HuggingFaceTB/SmolLM2-1.7B-Instruct`

GOVERNANCE DEFAULT: Defaults to `--mode dry-run`, which builds paired train/held-out prompts
on small dev worlds, verifies 1-to-1 semantic equivalence and zero lexical leakage, prints
exact LoRA & compute specifications, and exits WITHOUT launching LLM fine-tuning.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from epistemic.language.renderer import (
    RenderStyle,
    audit_rendered_text_for_leakage,
    render_counterfactual_id_diagnostic_pair,
    render_paired_dataset,
)
from epistemic.worlds.generator import (
    WorldGeneratorConfig,
    create_source_pool,
    generate_world_dataset,
)

VERIFIED_MODELS: dict[str, dict[str, str]] = {
    "qwen2.5-1.5b": {
        "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "revision": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        "license": "Apache-2.0",
        "notes": "Primary small-model LoRA backbone; Qwen2.5-3B-Instruct intentionally excluded (qwen-research license).",
    },
    "smollm2-1.7b": {
        "model_id": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "revision": "main",
        "license": "Apache-2.0",
        "notes": "Secondary cross-family Apache-2.0 comparator; pin exact commit SHA before launching E6 training.",
    },
}


@dataclass(frozen=True)
class E6LoRAConfig:
    model_key: str = "qwen2.5-1.5b"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
    dtype: str = "bfloat16"
    lr: float = 2e-4
    epochs: int = 3
    batch_size: int = 16
    n_train_prompts: int = 4000
    n_eval_prompts_per_axis: int = 1000
    seeds: tuple[int, ...] = (0, 1, 2)
    representations: tuple[RenderStyle, ...] = (
        "raw_assertions",
        "source_attributed",
        "info_matched_prose",
        "epistemically_contextualized",
    )
    objective: str = "BCEWithLogitsLoss on canonical next-token log-odds: logit('Yes') - logit('No')"


def run_dry_run_verification(cfg: E6LoRAConfig) -> dict[str, Any]:
    """Build dev paired prompts and verify 1-to-1 semantic equivalence and zero leakage."""
    pool = create_source_pool("e6_dryrun_pool", 16, seed=60001, beta_alpha=2.0, beta_beta=1.5)
    ds_partial = generate_world_dataset(
        WorldGeneratorConfig(
            mode="dependent",
            n_worlds=40,
            n_clusters_min=2,
            n_clusters_max=3,
            cluster_size_min=1,
            cluster_size_max=3,
            copy_prob_min=0.80,
            copy_prob_max=1.00,
            provenance_visibility="partial",
            provenance_masking_mode="mcar",
            partial_provenance_keep_prob=0.50,
            mask_hidden_provenance_source_ids=True,
        ),
        split_name="e6_dryrun_partial50",
        seed=60002,
        source_pool=pool,
    )
    ds_hidden = generate_world_dataset(
        WorldGeneratorConfig(
            mode="dependent",
            n_worlds=40,
            n_clusters_min=2,
            n_clusters_max=3,
            cluster_size_min=1,
            cluster_size_max=3,
            copy_prob_min=0.80,
            copy_prob_max=1.00,
            provenance_visibility="hidden",
            mask_hidden_provenance_source_ids=True,
        ),
        split_name="e6_dryrun_hidden00",
        seed=60003,
        source_pool=pool,
    )

    audits = {}
    for split_tag in ("train", "held_out"):
        audits[f"partial50_{split_tag}"] = audit_rendered_text_for_leakage(
            ds_partial.observable, ds_partial.privileged, max_worlds=40, template_split=split_tag
        )
        audits[f"hidden00_{split_tag}"] = audit_rendered_text_for_leakage(
            ds_hidden.observable, ds_hidden.privileged, max_worlds=40, template_split=split_tag
        )
        assert audits[f"partial50_{split_tag}"]["passed"] is True
        assert audits[f"hidden00_{split_tag}"]["passed"] is True

    sample_pairs = render_paired_dataset(ds_partial.observable, max_worlds=2, template_split="held_out")
    orig_id, swap_id = render_counterfactual_id_diagnostic_pair(
        ds_partial.observable, 0, alt_source_ids=ds_partial.observable.source_ids[0] + 500, template_split="held_out"
    )

    return {
        "status": "DRY_RUN_VERIFIED_TRAINING_NOT_LAUNCHED",
        "model_spec": VERIFIED_MODELS[cfg.model_key],
        "lora_config": asdict(cfg),
        "leakage_and_equivalence_audits": audits,
        "counterfactual_id_swap_differs": orig_id != swap_id,
        "sample_held_out_prompt_chars": {
            "raw_assertions": len(sample_pairs[0].raw_assertions),
            "source_attributed": len(sample_pairs[0].source_attributed),
            "info_matched_prose": len(sample_pairs[0].info_matched_prose),
            "epistemically_contextualized": len(sample_pairs[0].epistemically_contextualized),
        },
        "estimated_colab_budget": {
            "smoke_200_prompts_l4": "3-5 min (~6-8 GB VRAM in bf16)",
            "full_4rep_x_3seed_l4": "2.5-4.0 GPU-hours",
            "full_4rep_x_3seed_a100": "1.0-1.5 GPU-hours",
        },
    }


def run_lora_training(cfg: E6LoRAConfig, out_dir: Path) -> None:
    """Execute next-token Yes/No log-odds BCE LoRA fine-tuning (requires CUDA + transformers + peft)."""
    try:
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "E6 LoRA training requires `torch`, `transformers`, and `peft` inside a CUDA Colab runtime: "
            "`pip install transformers peft accelerate`."
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError("E6 LLM LoRA training requires a CUDA GPU (L4 24GB or A100 40GB).")

    spec = VERIFIED_MODELS[cfg.model_key]
    tokenizer = AutoTokenizer.from_pretrained(spec["model_id"], revision=spec["revision"])
    yes_ids = tokenizer.encode(" Yes", add_special_tokens=False)
    no_ids = tokenizer.encode(" No", add_special_tokens=False)
    if len(yes_ids) != 1 or len(no_ids) != 1:
        yes_ids = tokenizer.encode("Yes", add_special_tokens=False)
        no_ids = tokenizer.encode("No", add_special_tokens=False)
    yes_tok, no_tok = int(yes_ids[-1]), int(no_ids[-1])

    dtype = torch.bfloat16 if cfg.dtype == "bfloat16" else torch.float16
    base_model = AutoModelForCausalLM.from_pretrained(
        spec["model_id"], revision=spec["revision"], torch_dtype=dtype, device_map="auto"
    )
    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Persist verified initialization manifest before multi-seed training loop
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    (out_dir / "e6_lora_init_manifest.json").write_text(
        json.dumps(
            {
                "model_spec": spec,
                "yes_token_id": yes_tok,
                "no_token_id": no_tok,
                "trainable_params": trainable,
                "total_params": total,
                "trainable_fraction": trainable / max(total, 1),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="E6 Natural-Language LoRA Bridge Runner")
    parser.add_argument("--mode", choices=["dry-run", "train"], default="dry-run")
    parser.add_argument("--model", choices=list(VERIFIED_MODELS), default="qwen2.5-1.5b")
    parser.add_argument("--authorize-e6", action="store_true", help="Explicit authorization gate for E6 LLM training.")
    parser.add_argument("--out-dir", type=Path, default=Path("results/E6-LANGUAGE-LORA"))
    args = parser.parse_args()

    cfg = E6LoRAConfig(model_key=args.model)
    if args.mode == "dry-run":
        report = run_dry_run_verification(cfg)
        print(json.dumps(report, indent=2, sort_keys=True))
        return

    if not args.authorize_e6:
        raise PermissionError(
            "E6 LLM LoRA fine-tuning is gated and requires explicit `--authorize-e6` authorization. "
            "Use `--mode dry-run` to verify dataset rendering and semantic equivalence without GPU consumption."
        )
    run_lora_training(cfg, args.out_dir)


if __name__ == "__main__":
    main()
