# E6 Experiment Specification — Natural-Language Bridge for Epistemic Contextualization

> **Status:** `PROTOTYPE READY / NOT YET EXECUTED AT LLM SCALE`. The deterministic paired rendering and lexical leakage-auditing prototype is implemented and unit-tested in `src/epistemic/language/renderer.py` and `tests/test_language_renderer.py`. Full LLM fine-tuning awaits GPU budget authorization after confirmatory E1/E2 and E4.

---

## 1. Scientific Purpose

Structured numerical worlds (E0–E2) isolate Bayesian inference and representation error with exact analytical references. To connect these findings to LawZero's public "truthification" agenda for language models, **E6** renders the exact same underlying `ObservableBatch` worlds into four **paired natural-language formats** sharing identical latent ground truths $Y$ and exact Bayesian posteriors $p^*$:

1. **`raw_assertions`:** Unattributed factual statements (analogous to standard uncontextualized pretraining text; mirrors `B1`).
2. **`source_attributed`:** Reports attributed to `Source-XXXX` identifiers without track records or provenance (mirrors `B2`).
3. **`epistemically_contextualized`:** Structured epistemic markup separating `[HYPOTHESIS]`, `[COMMUNICATION_ACTS]`, explicit source attribution, verified historical track records `(k/m)`, and observed vs. unknown provenance chains (`observed_chain=Chain-1, copy_fidelity=0.80` vs. `provenance=UNKNOWN`).
4. **`info_matched_prose`:** Conventional narrative prose encoding the **exact same observable information** as `epistemically_contextualized` without structured epistemic tags—providing an **information-matched representation control** for language models.

---

## 2. Anti-Leakage Guarantees (Verified in `tests/test_language_renderer.py`)

- **Structural signature:** `render_observable_world(obs, world_index, style)` accepts strictly `ObservableBatch` and never imports or reads `PrivilegedBatch`.
- **Template neutrality:** Domain-neutral proposition templates (stability assay, sensor pressure, calibration tolerance, thermal threshold) are indexed deterministically by `world_id % 4`, strictly independent of $Y$.
- **Hidden-provenance isolation:** When `provenance_known == False`, rendered text emits `provenance=UNKNOWN` (or *"Its provenance chain is unknown."*), never exposes latent cluster IDs, and replaces masked `source_id == -1` with slot-local labels `Unidentified-Reporter-j`.
- **Automated lexical audit:** `audit_rendered_text_for_leakage` verifies zero hidden-chain leaks, zero metadata leaks into `raw_assertions` or `source_attributed`, and zero correlation between template selection and $Y$.

---

## 3. Proposed E6 Development Dataset & Model-Selection Plan

- **Development Dataset Size:** 4,000 paired training worlds (2,000 independent + 2,000 dependent across observed, 50% MCAR partial, and hidden provenance) and 1,000 paired development worlds per shift axis (seen sources, unseen sources, noisy copying $k=16$, hidden provenance).
- **Target Open-Weight Models (Colab A100 40/80 GB):**
  - *Primary lightweight model:* `Qwen2.5-3B-Instruct` or `Llama-3.2-3B-Instruct` (fits comfortably in 4-bit QLoRA / bf16 LoRA on a single L4 24 GB or A100 40 GB GPU; fast iteration for 3–5 seeds).
  - *Scaling verification:* `Qwen2.5-7B-Instruct` or `Llama-3.1-8B-Instruct` (bf16 LoRA on A100 40/80 GB).
- **Probabilistic Output Extraction (Proper Scoring Discipline):** Rather than relying solely on unconstrained free-text parsing, extract calibrated binary probabilities from the normalized log-probabilities of canonical next tokens (`Yes` vs. `No`) OR a lightweight linear probability head trained with BCE loss on the final prompt hidden state, evaluated directly against exact `O2` / `O3` / `O4` posteriors ($D_{\mathrm{KL}}(p^* \Vert p_\theta)$, Brier, NLL, $\mathrm{HCER}_{0.90}$, and matched-coverage risk).
- **Colab Fine-Tuning Recipe (LoRA):** Rank $r = 16$, $\alpha = 32$, target modules `q_proj, k_proj, v_proj, o_proj`, learning rate $2 \times 10^{-4}$ cosine schedule, 2 epochs on 4,000 paired prompts (~25–40 min per condition on 1× A100 40 GB; smoke test on 200 prompts ≈ 3–5 min on 1× T4/L4).
- **Evaluation Discipline:** All LLM runs must be compared directly against exact tabular classical baselines (`B3_EB`, `B5_classical_cluster_bayes`) on the identical underlying worlds so any neural or LLM approximation gap is reported transparently.
