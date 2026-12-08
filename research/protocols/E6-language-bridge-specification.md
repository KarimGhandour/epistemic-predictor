# E6 Experiment Specification — Natural-Language Bridge for Epistemic Contextualization

> **Status:** `READY FOR POST-CONFIRMATORY EXECUTION / NOT YET TRAINED AT LLM SCALE`. The deterministic paired rendering, held-out template split, counterfactual source-ID diagnostic generator, and bidirectional semantic-equivalence / leakage-auditing module are implemented and verified in `src/epistemic/language/renderer.py` and `tests/test_language_renderer.py`. Full LLM LoRA fine-tuning awaits confirmatory E1/E2 completion and explicit GPU authorization.

---

## 1. Scientific Question & Bridge to Numerical Predictors

E6 directly tests whether the three epistemic failure modes characterized in controlled numerical predictors (`E1`–`E2`) transfer to pretrained language models:
1. **Source-identity shortcuts (C1):** Do fine-tuned LLMs memorize persistent `Source-XXXX` tokens over verified track records, and does source-ID dropout / randomization in text restore zero-shot generalization on unseen sources and conflicting histories?
2. **Uncertain & correlated provenance (C2):** Do LLMs double-count verbatim (`exact_copy`) and noisy (`noisy_copy`) copies under observed vs. partial vs. hidden provenance, and does explicit epistemic contextualization beat information-matched conventional prose?
3. **Average calibration vs. tail risk (C3):** Do fine-tuned LLMs with low average posterior KL exhibit threshold-crossing overconfidence ($\tau = 0.90$) under OOD noisy copying (`k = 16`) and held-out linguistic templates?

---

## 2. Paired Natural-Language Representations & Verified Controls

Implemented in `src/epistemic/language/renderer.py` (structurally accepting `ObservableBatch` ONLY):

1. **`raw_assertions`:** Unattributed factual statements (analogous to standard pretraining prose; mirrors `B1`).
2. **`source_attributed`:** Reports attributed to `Source-XXXX` identifiers without track records or provenance (mirrors `B2`).
3. **`epistemically_contextualized`:** Structured epistemic markup separating `[HYPOTHESIS]`, `[COMMUNICATION_ACTS]`, source attribution, verified historical track records `(k/m)`, explicit `exact_copy` vs. `noisy_copy` transmission fidelity, and `observed_chain=Chain-j` vs. `provenance=UNKNOWN`.
4. **`info_matched_prose`:** Conventional narrative prose encoding the **exact same observable information** as `epistemically_contextualized` without structured delimiters.
5. **Held-Out Linguistic Templates (`template_split="held_out"`):** Four strictly disjoint evaluation domains (acoustic relay, optical filter, telemetry clock, coolant valve) never seen during training (`set(_TRAIN_TEMPLATES).isdisjoint(set(_HELD_OUT_TEMPLATES))`).
6. **Counterfactual Source-ID & Conflicting-History Diagnostics (`render_counterfactual_id_diagnostic_pair`):** Swaps `Source-XXXX` identifiers while holding claims, track records, and provenance fixed to measure textual identity sensitivity $`D_{\mathrm{id}}^{\mathrm{LLM}}`$.
7. **Automated Semantic Equivalence & Anti-Leakage Verification (`verify_semantic_information_equivalence`, `audit_rendered_text_for_leakage`):** Parses all numeric observables (`prior_pi`, source labels, binary claims, `(k_i, m_i)`, visible chains, copy fidelities) independently from both `epistemically_contextualized` and `info_matched_prose`, verifying exact 1-to-1 tuple parity and zero hidden-chain or target-label leakage across both `train` and `held_out` template splits.

---

## 3. Verified Small-Model LoRA Experimental Design (Colab L4 / A100)

| Parameter | Verified Specification |
| :--- | :--- |
| **Primary Base Model** | `Qwen/Qwen2.5-1.5B-Instruct` (1.54B params, 28 layers, RoPE/GQA) |
| **Verified HF Revision** | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| **Verified License** | **`Apache-2.0`** *(note: `Qwen2.5-3B-Instruct` intentionally excluded because it carries the non-commercial `qwen-research` license)* |
| **Secondary Cross-Family Comparator** | `HuggingFaceTB/SmolLM2-1.7B-Instruct` (1.7B params, verified **`Apache-2.0`**) |
| **Adapter Configuration** | LoRA rank $r = 16$, $\alpha = 32$, dropout `0.05`, target modules `q_proj, k_proj, v_proj, o_proj` (~4.4M trainable params, `<0.3%` of base) in `bf16` |
| **Proper Probabilistic Objective** | **Exact Binary Cross-Entropy (BCE) on canonical `Yes`/`No` next-token log-odds:** $`p_\theta(Y = 1 \mid \text{prompt}) = \sigma(\ell_\theta(\text{"Yes"}) - \ell_\theta(\text{"No"}))`$, trained directly with `BCEWithLogitsLoss` against latent world truth $Y \in \{0, 1\}$ (proper scoring rule; avoids brittle regex parsing of verbalized numbers) |
| **Dataset Budget** | 4,000 paired training prompts (2,000 independent + 2,000 dependent across observed, 50% MCAR, and hidden provenance) + 1,000 paired evaluation prompts per shift axis (seen, unseen, conflicting history, exact vs. noisy $k=16$, partial/hidden provenance, held-out templates) |
| **Tabular Reference Anchor** | Every LLM condition is evaluated on the **identical underlying `ObservableBatch` worlds** alongside exact `O2`/`O3`/`O4` oracles and 3–4 parameter classical baselines (`B3_EB`, `B5_classical_cluster_bayes`, `B5_approx_partition_is128`) |
| **Estimated Colab Accelerator Budget** | **1× Colab L4 (24 GB VRAM) or A100 (40 GB VRAM):** ~6–8 GB VRAM in `bf16` LoRA; smoke check (200 prompts) ≈ 3–5 min; full 4-representation × 3-seed paired matrix ≈ **2.5–4.0 GPU-hours** on L4 (or **1.0–1.5 GPU-hours** on A100) — **NOT authorized for execution in this commission** |
