# Campaign State — `EPISTEMIC-CONFIRMATORY-003`

> Maintained continuously at every milestone to guarantee quota resilience and reproducible handoff.

- **Active Campaign:** `EPISTEMIC-CONFIRMATORY-003` (Confirmatory Epistemic Failure-Mode Evaluation and Conservative Guardrail Readiness)
- **Foundation Tag:** `foundation-001` → `01260aa5e9e045763d73a46fd2ec06a4fd7a225e` (immutable)
- **Accepted Audit Tag:** `audit-002` → `00780daa563f3b8f97064abc2627477ffc9a715f` (PR #1 merged cleanly into `main`, integrating `9fbb4e6` + Phase P0 preflight)
- **Confirmatory Branch:** `research/epistemic-confirmatory-003` (private repo `KarimGhandour/epistemic-predictor`)
- **Frozen Confirmatory Implementation Commit:** `cb6809115d5904c7b685106c51d4bc5dda228f38`
- **Frozen Config SHA-256 (`configs/confirmatory_v3.yaml`):** `e8e7eca6959cdbbf12065d9ff284cb7e56d5b014e3b2b171347f94db975104fc`
- **Completed Phases in `EPISTEMIC-CONFIRMATORY-003`:**
  - **P0 (Targeted Preflight):** Fixed `M1_id_dropout_100` (`E1-PREFLIGHT-DROPOUT100-001`, `0.00e+00` diff vs `M1_history_only`), eliminated post-permutation hidden cluster-ID order leak, added 6-role `REFERENCE_TAXONOMY`, exposed `contains_neural_component` hybrid disclosure, implemented purely classical 4-param `B5_approx_partition_is` (`E2-PREFLIGHT-APPROX-IS-001`, `KL = 0.0015` nats to `O4` at 0% vis), and completed dev-based power/precision assessment (`PREFLIGHT-POWER-001`).
  - **P1 (Integration & Freeze):** Verified 9/9 foundation SHA-256 hashes (0 mismatches), merged PR #1 into `main`, pushed tag `audit-002`, created `research/epistemic-confirmatory-003`, froze `configs/confirmatory_v3.yaml` and `research/preregistration.md` v3.0.
  - **P2 (Colab Readiness):** Upgraded `notebooks/epistemic_colab_gpu_runner.ipynb` (14-step workflow, safe default `RELEASE_LOCKED_CONFIRMATORY = False`, Colab Secrets auth, CPU-vs-CUDA auto-benchmarking, pool-by-pool resumability, Drive export); recorded CPU baseline benchmark (`results/DEV-DEVICE-BENCHMARK-V3/device_benchmark.json`).
  - **P3 (Automated Analysis Infrastructure):** Built `experiments/confirmatory/run_confirmatory_v3.py` (dual-factor locked-release firewall) and `experiments/confirmatory/analyze_confirmatory_v3.py` (exact 6-row primary decision ledger, Holm–Bonferroni, paired threshold-crossing audit, small-world cost table); verified end-to-end on `--mode dev-smoke`.
  - **P4 (Clean-Room E4 Guardrails):** Implemented Stage E4-A (`src/epistemic/guardrails/bandit.py`), Stage E4-B + Pinsker analytical bridge (`src/epistemic/guardrails/epistemic_bridge.py`), and passed all 6 Gate E4-G1 tests (`tests/test_guardrail_e4.py`).
  - **P5 (E6 Trajectory):** Extended `src/epistemic/language/renderer.py` (disjoint held-out templates, exact/noisy copy wording, counterfactual ID swaps, 1-to-1 semantic-equivalence verifier) and updated `research/protocols/E6-language-bridge-specification.md` with verified `Apache-2.0` `Qwen/Qwen2.5-1.5B-Instruct` (`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`).
- **Locked Confirmatory Status:** **SEALED / NOT EXECUTED** — awaiting explicit Principal Investigator release authorization.
- **Known Hardware Constraint:** Native VM is CPU-only (2 vCPUs, 7.8 GiB RAM, 0 GPUs); live CUDA benchmarking and locked confirmatory execution require PI Colab L4/A100 session.
- **Exact Continuation Commands:**
  ```bash
  git checkout research/epistemic-confirmatory-003
  uv sync --frozen && make lint && make test && make smoke
  ```
