# Campaign State — `EPISTEMIC-AUDIT-002`

> Maintained incrementally at every completed phase to guarantee quota resilience and reproducible handoff.

- **Active Campaign:** `EPISTEMIC-AUDIT-002` (Methodological Hardening, Epistemic Failure Modes, and Confirmatory Readiness)
- **Foundation Reference:** `01260aa5e9e045763d73a46fd2ec06a4fd7a225e` (immutable tag `foundation-001`)
- **Audit Branch:** `research/epistemic-audit-002` (private repo `KarimGhandour/epistemic-predictor`)
- **Current Phase:** Phases P0–P7 completed and empirically verified on development splits; proceeding to Phase P8 (separate GitHub LaTeX math-rendering repair, concise README restructure, docs math-lint regression test, draft PR creation, and final CI verification).
- **Completed Experiment IDs (Append-Only in `results/registry.jsonl`):**
  - Preserved `FOUNDATION-001`: `E0-ORACLE-001`, `E1-PILOT-001`, `E1-PILOT-002`, `E2-PILOT-001`, `E2-PILOT-002`
  - Completed `AUDIT-002`:
    - `AUDIT-002-REPLAY-001` (exact `0.0` numerical match on isolated checkout of `01260aa`)
    - `E1-SOURCE-DROPOUT-003` (repaired O1–O4 hierarchy, excess Brier $z_{\mathrm{cross}}$, 5-seed dropout grid `{0..100%}`, history-gated, randomized ID, counterfactual $D_{\mathrm{id}}$, `B6_robust_shift`)
    - `E2-PROVENANCE-003` (MCAR `{100,75,50,25,0%}` + MNAR + 20% misattributed, `B5` exact & fitted-copy, `B5_fallback_hybrid`, `M2_mixed_provenance`, `M3_set_attention`, strong-vs-weak bloc)
    - `E2-LATENT-GRAPH-001` (exact latent-partition marginalization on $n \le 6$ worlds, $H(G \mid E)$)
    - `E2-TAIL-RISK-003` ($N=500$ & $N=2000$ multi-threshold Wilson CIs, matched-coverage risk, Pinsker bridge & counterexample, stratified error audit)
    - `E2-MITIGATION-001` (5 development-only mitigation baselines: temp scaling, ensemble5, mixed-provenance, `B6_robust_shift`, conservative abstention)
- **Known Blockers:**
  - Native VM lacks GPU/TPU (2 vCPUs, 7.8 GiB RAM); live GPU execution of `notebooks/epistemic_colab_gpu_runner.ipynb` requires manual PI Colab session (not falsely claimed).
- **Authorization Limits Still in Effect:**
  - Keep repository `PRIVATE`. Do **NOT** access locked confirmatory splits (`test_id_locked`, `test_ood_locked`). Do **NOT** merge the draft PR.
- **Exact Continuation Commands:**
  ```bash
  git checkout research/epistemic-audit-002
  uv sync --frozen && make lint && make test && make smoke
  ```
