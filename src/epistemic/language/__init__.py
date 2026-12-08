"""E6 natural-language rendering prototype for synthetic epistemic worlds."""

from epistemic.language.renderer import (
    RenderedWorldPair,
    audit_rendered_text_for_leakage,
    render_observable_world,
    render_paired_dataset,
)

__all__ = [
    "RenderedWorldPair",
    "audit_rendered_text_for_leakage",
    "render_observable_world",
    "render_paired_dataset",
]
