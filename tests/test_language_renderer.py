"""Unit and anti-leakage tests for the E6 natural-language rendering prototype."""

from __future__ import annotations

from epistemic.language.renderer import audit_rendered_text_for_leakage, render_paired_dataset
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

    audit_partial = audit_rendered_text_for_leakage(ds_obs.observable, ds_obs.privileged, max_worlds=50)
    audit_hidden = audit_rendered_text_for_leakage(ds_hid.observable, ds_hid.privileged, max_worlds=50)
    assert audit_partial["passed"] is True
    assert audit_hidden["passed"] is True
    assert audit_hidden["hidden_chain_leaks"] == 0

    pairs = render_paired_dataset(ds_obs.observable, max_worlds=5)
    assert len(pairs) == 5
    for pair in pairs:
        assert "[COMMUNICATION_ACTS]" in pair.epistemically_contextualized
        assert "Background prior probability" in pair.info_matched_prose
        assert "Source-" not in pair.raw_assertions
        assert "verified" not in pair.source_attributed
