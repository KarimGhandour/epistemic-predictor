"""Unit, semantic-equivalence, and anti-leakage tests for the E6 natural-language renderer."""

from __future__ import annotations

import numpy as np

from epistemic.language.renderer import (
    _HELD_OUT_TEMPLATES,
    _TRAIN_TEMPLATES,
    audit_rendered_text_for_leakage,
    render_counterfactual_id_diagnostic_pair,
    render_observable_world,
    render_paired_dataset,
    verify_semantic_information_equivalence,
)
from epistemic.worlds.generator import (
    WorldGeneratorConfig,
    create_source_pool,
    generate_world_dataset,
)


def test_language_renderer_paired_formats_and_zero_leakage() -> None:
    pool = create_source_pool("lang_pool", 16, seed=101)
    ds_obs = generate_world_dataset(
        WorldGeneratorConfig(
            mode="dependent",
            n_worlds=50,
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
        split_name="lang_partial",
        seed=101,
        source_pool=pool,
    )
    ds_hid = generate_world_dataset(
        WorldGeneratorConfig(
            mode="dependent",
            n_worlds=50,
            n_clusters_min=2,
            n_clusters_max=3,
            cluster_size_min=1,
            cluster_size_max=3,
            provenance_visibility="hidden",
            mask_hidden_provenance_source_ids=True,
        ),
        split_name="lang_hidden",
        seed=102,
        source_pool=pool,
    )

    for tpl_split in ("train", "held_out"):
        audit_partial = audit_rendered_text_for_leakage(
            ds_obs.observable, ds_obs.privileged, max_worlds=50, template_split=tpl_split
        )
        audit_hidden = audit_rendered_text_for_leakage(
            ds_hid.observable, ds_hid.privileged, max_worlds=50, template_split=tpl_split
        )
        assert audit_partial["passed"] is True
        assert audit_hidden["passed"] is True
        assert audit_hidden["hidden_chain_leaks"] == 0
        assert audit_partial["semantic_equivalence_failures"] == 0

    pairs = render_paired_dataset(ds_obs.observable, max_worlds=5, template_split="train")
    assert len(pairs) == 5
    for pair in pairs:
        assert "[COMMUNICATION_ACTS]" in pair.epistemically_contextualized
        assert "Background prior probability" in pair.info_matched_prose
        assert "Source-" not in pair.raw_assertions
        assert "verified" not in pair.source_attributed


def test_language_renderer_held_out_templates_exact_vs_noisy_and_id_swap() -> None:
    """Verify disjoint held-out templates, exact vs noisy copy phrasing, and counterfactual ID swaps."""
    # Train and held-out template sets must be strictly disjoint
    assert set(_TRAIN_TEMPLATES).isdisjoint(set(_HELD_OUT_TEMPLATES))

    pool = create_source_pool("lang_diag", 16, seed=202)
    ds_exact = generate_world_dataset(
        WorldGeneratorConfig(
            mode="dependent", n_worlds=10, n_clusters_min=2, n_clusters_max=2,
            cluster_size_min=2, cluster_size_max=2, copy_prob_min=1.0, copy_prob_max=1.0,
            provenance_visibility="observed", mask_hidden_provenance_source_ids=True,
        ),
        split_name="exact_copy", seed=203, source_pool=pool,
    )
    ds_noisy = generate_world_dataset(
        WorldGeneratorConfig(
            mode="dependent", n_worlds=10, n_clusters_min=2, n_clusters_max=2,
            cluster_size_min=2, cluster_size_max=2, copy_prob_min=0.80, copy_prob_max=0.80,
            provenance_visibility="observed", mask_hidden_provenance_source_ids=True,
        ),
        split_name="noisy_copy", seed=204, source_pool=pool,
    )

    exact_ctx = render_observable_world(ds_exact.observable, 0, "epistemically_contextualized", "held_out")
    noisy_ctx = render_observable_world(ds_noisy.observable, 0, "epistemically_contextualized", "held_out")
    assert "transmission=exact_copy" in exact_ctx
    assert "transmission=noisy_copy" in noisy_ctx
    assert verify_semantic_information_equivalence(ds_exact.observable, 0, "held_out")["equivalent"]
    assert verify_semantic_information_equivalence(ds_noisy.observable, 0, "held_out")["equivalent"]

    # Counterfactual source-ID swap preserves claims/histories while changing only Source-XXXX labels
    orig_txt, swap_txt = render_counterfactual_id_diagnostic_pair(
        ds_exact.observable, 0, alt_source_ids=np.array([901, 902, 903, 904]), template_split="held_out"
    )
    assert orig_txt != swap_txt
    assert "Source-0901" in swap_txt
    assert "Source-0901" not in orig_txt
