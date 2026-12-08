# Campaign State — `EPISTEMIC-LOCKED-EVALUATION-004`

> Maintained continuously at every milestone to guarantee quota resilience and reproducible handoff.

- **Active Campaign:** `EPISTEMIC-LOCKED-EVALUATION-004` (Authorized Locked Confirmatory Campaign V4.0)
- **Foundation Tag:** `foundation-001` → `01260aa5e9e045763d73a46fd2ec06a4fd7a225e` (immutable, 9/9 SHA-256 verified)
- **Accepted Audit Tag:** `audit-002` → `00780daa563f3b8f97064abc2627477ffc9a715f` (PR #1 merged cleanly into `main`, 22/22 SHA-256 verified)
- **Recoverable Pre-V4 Freeze Tag:** `confirmatory-v3-freeze-pre-v4` → `1b4224ecd721ce7e6428addde04182ad45b705a3`
- **Confirmatory Branch:** `research/epistemic-confirmatory-003` (private repo `KarimGhandour/epistemic-predictor`)
- **Pre-Release Corrected Implementation Commit:** `358e46f35007ac522df3f9e5f5d4132a90723270`
- **Final Pre-Release Tag:** `confirmatory-v3-release` (tagged on v3.1 preregistration freeze commit)
- **Final Frozen Config SHA-256 (`configs/confirmatory_v3.yaml`):** `ca4a0fff7b874c9c3e720bed9573ee13c6054c387a965efd034bd8f0f0661e3f`
- **Completed Milestones in `EPISTEMIC-LOCKED-EVALUATION-004`:**
  - **R1 (P5 Semantics):** Exact four-way P5 decision rule (`SUPERIORITY_ESTABLISHED`, `NONINFERIORITY_ESTABLISHED`, `INFERIORITY_ESTABLISHED`, `INCONCLUSIVE`) under 8-test Holm–Bonferroni FWER control.
  - **R2 (P6 Semantics):** Exact three-way P6 decision rule (`MEANINGFUL_EXCESS_TAIL_RISK_ESTABLISHED`, `MEANINGFUL_EXCESS_TAIL_RISK_RULED_OUT`, `INCONCLUSIVE`) at `N_train=20,000` with explicit non-causal scale caveat.
  - **R3 (Unknown-Source Embedding Audit):** Verified `padding_idx=0` zero-gradient UNK accounts for ~25% of `M1_id_dropout_00` unseen KL (`0.3094 -> 0.2335` nats) while leaving a 22× shortcut gap vs `M1_id_dropout_50` (`0.0105`); upgraded principal `P1` comparator to `M1_id_dropout_00_marg_unk` and preserved original zero-UNK as `S5_R3_orig_zero_unk` (`results/PREFLIGHT-R3-R4-001/summary.json`).
  - **R4 (CRP-IS & Analyzer Verification):** Verified exact conditional CRP proposal (`0` violations, `TV=0.00572`), $O(M^{-1})$ KL convergence & ESS across `M ∈ {32, 128, 512}` (retaining frozen `M=128`), exact multinomial Owen crossed bootstrap, Hall–Wilson null-centered p-values, explicit unadjusted vs simultaneous CI separation, and NaN/incomplete-run blocking.
  - **Device Benchmark & E4/E6 Recipes:** Fixed state-matched CPU-vs-CUDA compatibility test (`0.0` clone diff), updated Colab runner pinned to `confirmatory-v3-release`, and prepared dry-run-verified E4 (`experiments/e4_guardrails/run_guardrail_campaign.py`) and E6 LoRA (`experiments/e6_language_bridge/run_lora_bridge.py`) runners.
  - **Pre-Release Verification Gate:** `ruff` 0 warnings, `52/52` pytest passed (`0` warnings), E0/E1/E2 smoke passed, foundation/audit SHA-256s verified.
- **Next Active Step:** Tag `confirmatory-v3-release`, verify CI green, and execute authorized locked confirmatory Pools `0`, `1`, `2` (`N_train=20,000, N_cal=2,000, N_eval=5,000, S=10`) pool-by-pool with durable checkpointing.
