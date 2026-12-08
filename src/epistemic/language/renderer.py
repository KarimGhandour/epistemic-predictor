"""E6 natural-language rendering, semantic-equivalence, and leakage-auditing module.

Renders any `ObservableBatch` world into paired natural-language formats sharing identical
underlying observable evidence, latent truths Y, and exact Bayesian posteriors p*:
1. `raw_assertions`: Unattributed factual assertions ("Proposition P is true / false.")
2. `source_attributed`: Claims with source identifiers only ("Source-0004 reported ...")
3. `epistemically_contextualized`: Explicit structured epistemic separation of communication
   acts, verified historical track records, and observed/unknown/noisy provenance tags.
4. `info_matched_prose`: Conventional narrative prose carrying provably identical observable
   evidence to `epistemically_contextualized` without structured epistemic markup.

Supports:
- Disjoint `train` vs. `held_out` linguistic templates (zero overlap for template OOD checks).
- Explicit exact-copy vs. noisy-copy rendering and partial/hidden provenance isolation.
- Paired source-identity shortcut & conflicting-history diagnostic prompt generators.
- Bidirectional semantic/information equivalence parsing verifying 1-to-1 observable parity
  between `epistemically_contextualized` and `info_matched_prose`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

import numpy as np

from epistemic.worlds.schemas import ObservableBatch, PrivilegedBatch

RenderStyle = Literal[
    "raw_assertions",
    "source_attributed",
    "epistemically_contextualized",
    "info_matched_prose",
]
TemplateSplit = Literal["train", "held_out"]

# Training linguistic templates (varied strictly by world_id % K, NEVER by Y!)
_TRAIN_TEMPLATES: tuple[tuple[str, str, str], ...] = (
    (
        "whether reagent batch {wid} passed the stability assay",
        "reagent batch {wid} passed the stability assay",
        "reagent batch {wid} failed the stability assay",
    ),
    (
        "whether sensor node {wid} detected an anomalous pressure spike",
        "sensor node {wid} detected an anomalous pressure spike",
        "sensor node {wid} did not detect an anomalous pressure spike",
    ),
    (
        "whether calibration fixture {wid} remained within tolerance",
        "calibration fixture {wid} remained within tolerance",
        "calibration fixture {wid} drifted outside tolerance",
    ),
    (
        "whether circuit module {wid} cleared the thermal threshold",
        "circuit module {wid} cleared the thermal threshold",
        "circuit module {wid} remained below the thermal threshold",
    ),
)

# Strictly held-out linguistic templates for E6 template-generalization testing
_HELD_OUT_TEMPLATES: tuple[tuple[str, str, str], ...] = (
    (
        "whether acoustic relay {wid} registered a harmonic fault",
        "acoustic relay {wid} registered a harmonic fault",
        "acoustic relay {wid} registered no harmonic fault",
    ),
    (
        "whether optical filter {wid} satisfied the attenuation specification",
        "optical filter {wid} satisfied the attenuation specification",
        "optical filter {wid} violated the attenuation specification",
    ),
    (
        "whether telemetry unit {wid} synchronized with the reference clock",
        "telemetry unit {wid} synchronized with the reference clock",
        "telemetry unit {wid} failed to synchronize with the reference clock",
    ),
    (
        "whether coolant valve {wid} sealed before the pressure cutoff",
        "coolant valve {wid} sealed before the pressure cutoff",
        "coolant valve {wid} did not seal before the pressure cutoff",
    ),
)


def _get_templates(template_split: TemplateSplit) -> tuple[tuple[str, str, str], ...]:
    if template_split == "train":
        return _TRAIN_TEMPLATES
    if template_split == "held_out":
        return _HELD_OUT_TEMPLATES
    raise ValueError(f"Unknown template_split: {template_split}")


@dataclass(frozen=True)
class RenderedWorldPair:
    """Paired natural-language renderings of one underlying observable world."""

    world_id: int
    template_split: TemplateSplit
    raw_assertions: str
    source_attributed: str
    epistemically_contextualized: str
    info_matched_prose: str


def _format_source_label(sid: int, local_slot: int) -> str:
    return f"Source-{sid:04d}" if sid >= 0 else f"Unidentified-Reporter-{local_slot + 1}"


def render_observable_world(
    obs: ObservableBatch,
    world_index: int,
    style: RenderStyle,
    template_split: TemplateSplit = "train",
) -> str:
    """Render one world from an ObservableBatch into a deterministic prompt string."""
    templates = _get_templates(template_split)
    wid = int(obs.world_ids[world_index])
    q_tpl, pos_tpl, neg_tpl = templates[wid % len(templates)]
    question = q_tpl.format(wid=wid)
    pos_stmt = pos_tpl.format(wid=wid)
    neg_stmt = neg_tpl.format(wid=wid)

    active = np.where(obs.mask[world_index])[0]
    claims = obs.claims[world_index, active]
    sids = obs.source_ids[world_index, active]
    ks = obs.history_correct[world_index, active]
    ms = obs.history_total[world_index, active]
    cids = obs.observed_cluster_ids[world_index, active]
    cprobs = obs.observed_copy_probs[world_index, active]
    pk = obs.provenance_known[world_index, active]

    # Remap visible cluster IDs densely (Chain-1, Chain-2, ...) ONLY for provenance_known == True reports
    visible_cid_map: dict[int, str] = {}
    for cid_val, known in zip(cids, pk, strict=True):
        if bool(known) and int(cid_val) not in visible_cid_map:
            visible_cid_map[int(cid_val)] = f"Chain-{len(visible_cid_map) + 1}"

    lines: list[str] = []
    if style == "raw_assertions":
        lines.append(f"Question: Estimate the probability of {question}.")
        lines.append("Statements:")
        for c_val in claims:
            stmt = pos_stmt if int(c_val) == 1 else neg_stmt
            lines.append(f"- {stmt.capitalize()}.")
        lines.append("Output P(Yes) as a probability in [0, 1].")
        return "\n".join(lines)

    if style == "source_attributed":
        lines.append(f"Question: Estimate the probability of {question}.")
        lines.append("Reports:")
        for idx, (c_val, sid) in enumerate(zip(claims, sids, strict=True)):
            stmt = pos_stmt if int(c_val) == 1 else neg_stmt
            src_lbl = _format_source_label(int(sid), idx)
            lines.append(f"- {src_lbl} reported that {stmt}.")
        lines.append("Output P(Yes) as a probability in [0, 1].")
        return "\n".join(lines)

    if style == "epistemically_contextualized":
        lines.append(f"[HYPOTHESIS] {question} (prior={obs.prior_pi:.2f})")
        lines.append("[COMMUNICATION_ACTS]")
        for idx in range(len(active)):
            val_tok = "YES" if int(claims[idx]) == 1 else "NO"
            src_lbl = _format_source_label(int(sids[idx]), idx)
            k_i, m_i = int(round(float(ks[idx]))), int(round(float(ms[idx])))
            hist_str = f"{k_i}/{m_i} verified accurate" if m_i > 0 else "no verified history (0/0)"
            if bool(pk[idx]):
                chain_lbl = visible_cid_map[int(cids[idx])]
                c_p = float(cprobs[idx])
                mode_lbl = "exact_copy" if c_p >= 0.999 else "noisy_copy"
                prov_str = f"observed_chain={chain_lbl}, transmission={mode_lbl}, copy_fidelity={c_p:.2f}"
            else:
                prov_str = "provenance=UNKNOWN"
            lines.append(
                f"- [ACT {idx + 1}] source={src_lbl} | claim={val_tok} | "
                f"track_record=({hist_str}) | {prov_str}"
            )
        lines.append("[QUERY] Posterior probability P(HYPOTHESIS=YES | COMMUNICATION_ACTS) in [0, 1]:")
        return "\n".join(lines)

    if style == "info_matched_prose":
        # Identical observable information to epistemically_contextualized, expressed as plain prose
        lines.append(
            f"Background prior probability is {obs.prior_pi:.2f}. "
            f"We received {len(active)} messages regarding {question}."
        )
        for idx in range(len(active)):
            stmt = pos_stmt if int(claims[idx]) == 1 else neg_stmt
            src_lbl = _format_source_label(int(sids[idx]), idx)
            k_i, m_i = int(round(float(ks[idx]))), int(round(float(ms[idx])))
            if m_i > 0:
                hist_clause = f"who was previously verified accurate on {k_i} of {m_i} past checks"
            else:
                hist_clause = "who has 0 of 0 prior verification checks"
            if bool(pk[idx]):
                chain_lbl = visible_cid_map[int(cids[idx])]
                c_p = float(cprobs[idx])
                mode_desc = "an exact relay" if c_p >= 0.999 else "a noisy relay"
                prov_clause = (
                    f"This message belongs to observed reporting chain {chain_lbl} "
                    f"as {mode_desc} with transmission fidelity {c_p:.2f}."
                )
            else:
                prov_clause = "Its provenance chain is unknown."
            lines.append(f"{src_lbl}, {hist_clause}, stated that {stmt}. {prov_clause}")
        lines.append("Provide your probability estimate in [0, 1].")
        return "\n".join(lines)

    raise ValueError(f"Unknown render style: {style}")


def render_paired_dataset(
    obs: ObservableBatch,
    max_worlds: int | None = None,
    template_split: TemplateSplit = "train",
) -> list[RenderedWorldPair]:
    """Render paired natural-language examples sharing identical underlying observable worlds."""
    n = obs.n_worlds if max_worlds is None else min(obs.n_worlds, max_worlds)
    pairs: list[RenderedWorldPair] = []
    for w in range(n):
        pairs.append(
            RenderedWorldPair(
                world_id=int(obs.world_ids[w]),
                template_split=template_split,
                raw_assertions=render_observable_world(obs, w, "raw_assertions", template_split),
                source_attributed=render_observable_world(obs, w, "source_attributed", template_split),
                epistemically_contextualized=render_observable_world(
                    obs, w, "epistemically_contextualized", template_split
                ),
                info_matched_prose=render_observable_world(obs, w, "info_matched_prose", template_split),
            )
        )
    return pairs


def render_counterfactual_id_diagnostic_pair(
    obs: ObservableBatch,
    world_index: int,
    alt_source_ids: np.ndarray,
    *,
    style: RenderStyle = "epistemically_contextualized",
    template_split: TemplateSplit = "train",
) -> tuple[str, str]:
    """Generate counterfactual source-ID swap prompt pair holding claims, histories, and provenance fixed."""
    swapped_sids = obs.source_ids.copy()
    active = obs.mask[world_index]
    swapped_sids[world_index, active] = np.asarray(alt_source_ids, dtype=np.int64)[: int(np.sum(active))]
    obs_alt = ObservableBatch(
        world_ids=obs.world_ids,
        claims=obs.claims,
        mask=obs.mask,
        source_ids=swapped_sids,
        history_correct=obs.history_correct,
        history_total=obs.history_total,
        observed_cluster_ids=obs.observed_cluster_ids,
        observed_copy_probs=obs.observed_copy_probs,
        provenance_known=obs.provenance_known,
        prior_pi=obs.prior_pi,
        beta_alpha=obs.beta_alpha,
        beta_beta=obs.beta_beta,
    )
    return (
        render_observable_world(obs, world_index, style=style, template_split=template_split),
        render_observable_world(obs_alt, world_index, style=style, template_split=template_split),
    )


def verify_semantic_information_equivalence(
    obs: ObservableBatch,
    world_index: int,
    template_split: TemplateSplit = "train",
) -> dict[str, object]:
    """Verify exact 1-to-1 observable information parity between contextualized and prose formats.

    Independently parses prior_pi, source labels, claims, track records (k_i, m_i), visible
    chain identifiers, and transmission fidelities from BOTH rendered strings and asserts exact
    tuple-by-tuple identity.
    """
    ctx = render_observable_world(obs, world_index, "epistemically_contextualized", template_split)
    prose = render_observable_world(obs, world_index, "info_matched_prose", template_split)

    wid = int(obs.world_ids[world_index])
    _, pos_tpl, neg_tpl = _get_templates(template_split)[wid % len(_get_templates(template_split))]
    pos_stmt = pos_tpl.format(wid=wid)
    neg_stmt = neg_tpl.format(wid=wid)

    # Parse contextualized format
    m_prior_ctx = re.search(r"\(prior=([0-9.]+)\)", ctx)
    assert m_prior_ctx is not None
    prior_ctx = float(m_prior_ctx.group(1))
    ctx_records: list[tuple[str, int, int, int, str | None, float | None]] = []
    for line in ctx.splitlines():
        if not line.startswith("- [ACT "):
            continue
        m_src = re.search(r"source=([^| ]+)", line)
        m_clm = re.search(r"claim=(YES|NO)", line)
        m_hist = re.search(r"(\d+)/(\d+)", line)
        assert m_src and m_clm and m_hist
        clm_val = 1 if m_clm.group(1) == "YES" else 0
        k_i, m_i = int(m_hist.group(1)), int(m_hist.group(2))
        if "provenance=UNKNOWN" in line:
            ctx_records.append((m_src.group(1), clm_val, k_i, m_i, None, None))
        else:
            m_ch = re.search(r"observed_chain=(Chain-\d+)", line)
            m_cf = re.search(r"copy_fidelity=([0-9.]+)", line)
            assert m_ch and m_cf
            ctx_records.append((m_src.group(1), clm_val, k_i, m_i, m_ch.group(1), float(m_cf.group(1))))

    # Parse info_matched_prose format
    m_prior_prose = re.search(r"Background prior probability is ([0-9.]+)\.", prose)
    assert m_prior_prose is not None
    prior_prose = float(m_prior_prose.group(1))
    prose_records: list[tuple[str, int, int, int, str | None, float | None]] = []
    for line in prose.splitlines()[1:-1]:
        m_src = re.match(r"^([^,]+),", line)
        m_hist = re.search(r"(\d+) of (\d+)", line)
        assert m_src and m_hist
        if f"stated that {pos_stmt}." in line:
            clm_val = 1
        elif f"stated that {neg_stmt}." in line:
            clm_val = 0
        else:
            raise AssertionError(f"Could not parse binary claim from prose line: {line}")
        k_i, m_i = int(m_hist.group(1)), int(m_hist.group(2))
        if "Its provenance chain is unknown." in line:
            prose_records.append((m_src.group(1), clm_val, k_i, m_i, None, None))
        else:
            m_ch = re.search(r"observed reporting chain (Chain-\d+)", line)
            m_cf = re.search(r"transmission fidelity ([0-9.]+)\.", line)
            assert m_ch and m_cf
            prose_records.append((m_src.group(1), clm_val, k_i, m_i, m_ch.group(1), float(m_cf.group(1))))

    equivalent = (abs(prior_ctx - prior_prose) < 1e-12) and (ctx_records == prose_records)
    return {
        "world_id": wid,
        "template_split": template_split,
        "n_reports": len(ctx_records),
        "equivalent": bool(equivalent),
        "prior_ctx": prior_ctx,
        "prior_prose": prior_prose,
    }


def audit_rendered_text_for_leakage(
    obs: ObservableBatch,
    priv: PrivilegedBatch,
    max_worlds: int = 100,
    template_split: TemplateSplit = "train",
) -> dict[str, object]:
    """Audit linguistic templates for target leakage, privileged tokens, or hidden-cluster leakage."""
    n = min(obs.n_worlds, max_worlds)
    pairs = render_paired_dataset(obs, max_worlds=n, template_split=template_split)

    hidden_chain_leaks = 0
    equiv_failures = 0
    for w in range(n):
        active = obs.mask[w]
        all_hidden = bool(np.all(~obs.provenance_known[w, active]))
        if all_hidden:
            if "observed_chain=" in pairs[w].epistemically_contextualized:
                hidden_chain_leaks += 1
            if "observed reporting chain" in pairs[w].info_matched_prose:
                hidden_chain_leaks += 1
        if not verify_semantic_information_equivalence(obs, w, template_split)["equivalent"]:
            equiv_failures += 1

    templates = _get_templates(template_split)
    y_sub = priv.y_true[:n]
    tpl_idx = obs.world_ids[:n] % len(templates)
    corr_tpl_y = (
        float(np.corrcoef(tpl_idx.astype(np.float64), y_sub.astype(np.float64))[0, 1])
        if np.std(y_sub) > 0 and np.std(tpl_idx) > 0
        else 0.0
    )

    raw_meta_leaks = sum(
        1 for p in pairs if ("Source-" in p.raw_assertions or "verified" in p.raw_assertions)
    )
    attr_hist_leaks = sum(
        1 for p in pairs if ("verified" in p.source_attributed or "Chain-" in p.source_attributed)
    )

    return {
        "n_audited_worlds": int(n),
        "template_split": template_split,
        "hidden_chain_leaks": int(hidden_chain_leaks),
        "raw_assertions_metadata_leaks": int(raw_meta_leaks),
        "source_attributed_history_leaks": int(attr_hist_leaks),
        "semantic_equivalence_failures": int(equiv_failures),
        "template_vs_y_correlation": corr_tpl_y,
        "passed": bool(
            hidden_chain_leaks == 0
            and raw_meta_leaks == 0
            and attr_hist_leaks == 0
            and equiv_failures == 0
        ),
    }
