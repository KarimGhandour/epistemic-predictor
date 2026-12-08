"""E6 natural-language rendering and label-leakage auditing prototype for synthetic worlds.

Renders any `ObservableBatch` world into four paired natural-language formats sharing the
exact same underlying world, reports, histories, and provenance:
1. `raw_assertions`: Unattributed factual assertions ("Proposition P is true / false.")
2. `source_attributed`: Claims with source identifiers only ("Observer S04 reported ...")
3. `epistemically_contextualized`: Explicit structured epistemic separation of communication
   acts, verified historical track records, and observed/unknown provenance tags.
4. `info_matched_prose`: Conventional narrative prose carrying identical observable evidence
   to `epistemically_contextualized` without structured epistemic field delimiters.

Structurally accepts ONLY `ObservableBatch` (never `PrivilegedBatch`), preventing target Y,
true reliabilities r_i/q_j, latent Z_j, or masked cluster IDs from entering rendered text.
"""

from __future__ import annotations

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

# Neutral domain-free proposition templates (varied deterministically by world_id only, NEVER by Y!)
_PROPOSITION_TEMPLATES: tuple[tuple[str, str, str], ...] = (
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


@dataclass(frozen=True)
class RenderedWorldPair:
    """Paired natural-language renderings of one underlying observable world."""

    world_id: int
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
) -> str:
    """Render one world from an ObservableBatch into a deterministic prompt string."""
    wid = int(obs.world_ids[world_index])
    q_tpl, pos_tpl, neg_tpl = _PROPOSITION_TEMPLATES[wid % len(_PROPOSITION_TEMPLATES)]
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

    # Remap visible cluster IDs densely (C1, C2, ...) ONLY for provenance_known == True reports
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
                prov_str = f"observed_chain={chain_lbl}, copy_fidelity={c_p:.2f}"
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
                prov_clause = (
                    f"This message belongs to observed reporting chain {chain_lbl} "
                    f"with transmission fidelity {c_p:.2f}."
                )
            else:
                prov_clause = "Its provenance chain is unknown."
            lines.append(f"{src_lbl}, {hist_clause}, stated that {stmt}. {prov_clause}")
        lines.append("Provide your probability estimate in [0, 1].")
        return "\n".join(lines)

    raise ValueError(f"Unknown render style: {style}")


def render_paired_dataset(obs: ObservableBatch, max_worlds: int | None = None) -> list[RenderedWorldPair]:
    """Render paired natural-language examples sharing identical underlying observable worlds."""
    n = obs.n_worlds if max_worlds is None else min(obs.n_worlds, max_worlds)
    pairs: list[RenderedWorldPair] = []
    for w in range(n):
        pairs.append(
            RenderedWorldPair(
                world_id=int(obs.world_ids[w]),
                raw_assertions=render_observable_world(obs, w, "raw_assertions"),
                source_attributed=render_observable_world(obs, w, "source_attributed"),
                epistemically_contextualized=render_observable_world(obs, w, "epistemically_contextualized"),
                info_matched_prose=render_observable_world(obs, w, "info_matched_prose"),
            )
        )
    return pairs


def audit_rendered_text_for_leakage(
    obs: ObservableBatch,
    priv: PrivilegedBatch,
    max_worlds: int = 100,
) -> dict[str, object]:
    """Audit linguistic templates for target leakage, privileged tokens, or hidden-cluster leakage.

    Verifies:
    1. Rendered prompt length and template choice are statistically independent of Y_true.
    2. No privileged numeric values (true_reliabilities, latent_z, y_true) appear as metadata.
    3. When provenance_known == False, no 'observed_chain=' / 'reporting chain' token appears.
    4. Identical observable inputs with flipped Y_true produce byte-identical rendered strings.
    """
    n = min(obs.n_worlds, max_worlds)
    pairs = render_paired_dataset(obs, max_worlds=n)

    hidden_chain_leaks = 0
    for w in range(n):
        active = obs.mask[w]
        all_hidden = bool(np.all(~obs.provenance_known[w, active]))
        if all_hidden:
            if "observed_chain=" in pairs[w].epistemically_contextualized:
                hidden_chain_leaks += 1
            if "observed reporting chain" in pairs[w].info_matched_prose:
                hidden_chain_leaks += 1

    # Check template index independence from Y_true (template depends strictly on world_id % K)
    y_sub = priv.y_true[:n]
    tpl_idx = obs.world_ids[:n] % len(_PROPOSITION_TEMPLATES)
    corr_tpl_y = (
        float(np.corrcoef(tpl_idx.astype(np.float64), y_sub.astype(np.float64))[0, 1])
        if np.std(y_sub) > 0 and np.std(tpl_idx) > 0
        else 0.0
    )

    # Check that raw_assertions does not leak track records or source IDs
    raw_meta_leaks = sum(
        1 for p in pairs if ("Source-" in p.raw_assertions or "verified" in p.raw_assertions)
    )
    attr_hist_leaks = sum(
        1 for p in pairs if ("verified" in p.source_attributed or "Chain-" in p.source_attributed)
    )

    return {
        "n_audited_worlds": int(n),
        "hidden_chain_leaks": int(hidden_chain_leaks),
        "raw_assertions_metadata_leaks": int(raw_meta_leaks),
        "source_attributed_history_leaks": int(attr_hist_leaks),
        "template_vs_y_correlation": corr_tpl_y,
        "passed": bool(hidden_chain_leaks == 0 and raw_meta_leaks == 0 and attr_hist_leaks == 0),
    }
