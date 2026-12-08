# Campaign State — `EPISTEMIC-AUDIT-002`

> Maintained incrementally at every completed phase to guarantee quota resilience and reproducible handoff.

- **Active Campaign:** `EPISTEMIC-AUDIT-002` (Methodological Hardening, Epistemic Failure Modes, and Confirmatory Readiness)
- **Foundation Reference:** `01260aa5e9e045763d73a46fd2ec06a4fd7a225e` (immutable tag `foundation-001`)
- **Audit Branch:** `research/epistemic-audit-002` (private repo `KarimGhandour/epistemic-predictor`)
- **Current Phase:** Completed Phase P0 (Foundation Recovery, Clean Replay, Leakage Audit) and implemented Phase P1–P4/P6/P7 core modules & tests; proceeding to execute `E1-SOURCE-DROPOUT-003`, `E2-PROVENANCE-003`, `E2-LATENT-GRAPH-001`, `E2-TAIL-RISK-003`, `E2-MITIGATION-001`, and Phase P8 GitHub documentation polish.
- **Last Verified Commit:** `01260aa5e9e045763d73a46fd2ec06a4fd7a225e` (about to commit P0 + P1–P4 core & tests).
- **Completed Experiment IDs:**
  - Preserved `FOUNDATION-001`: `E0-ORACLE-001`, `E1-PILOT-001`, `E1-PILOT-002`, `E2-PILOT-001`, `E2-PILOT-002`
  - New `AUDIT-002`: `AUDIT-002-REPLAY-001` (exact 0.0 numerical match across all 3 foundation pipelines)
- **Known Blockers:**
  - Native cloud VM has 2 vCPUs, 7.8 GiB RAM, and **0 GPUs / 0 TPUs**; live Colab GPU validation requires manual PI session execution via `notebooks/epistemic_colab_gpu_runner.ipynb`.
- **Authorization Limits Still in Effect:**
  - Keep repository `PRIVATE`.
  - Do **NOT** generate or access locked confirmatory test splits (`test_id_locked`, `test_ood_locked`).
  - Do **NOT** launch full confirmatory sweeps, GFlowNets, or full E3/E4/E6/E7/E8 runs.
- **Exact Continuation Commands:**
  ```bash
  git checkout research/epistemic-audit-002
  uv sync --frozen
  uv run ruff check src tests experiments && uv run pytest -v
  uv run python -m experiments.e1_contextualization.run_source_dropout
  uv run python -m experiments.e2_source_dependence.run_provenance_audit
  uv run python -m experiments.e2_source_dependence.run_tail_risk_and_mitigation
  ```
