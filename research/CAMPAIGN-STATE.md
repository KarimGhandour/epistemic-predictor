# Campaign State — `EPISTEMIC-LOCKED-EVALUATION-004`

> Maintained continuously at every milestone to guarantee quota resilience and reproducible handoff.

- **Active Campaign:** `EPISTEMIC-LOCKED-EVALUATION-004` (Confirmatory Execution Authorization V4.0)
- **Status:** **`PRE-RELEASE FROZEN & TAGGED / LOCKED EXECUTION BLOCKED ON CPU-ONLY VM — READY FOR COLAB L4/A100 HANDOFF`**
- **Immutable Reference Tags:**
  - `foundation-001` → `01260aa5e9e045763d73a46fd2ec06a4fd7a225e` (9/9 SHA-256 verified)
  - `audit-002` → `00780daa563f3b8f97064abc2627477ffc9a715f` (PR #1 merged into `main`, 22/22 SHA-256 verified)
  - `confirmatory-v3-freeze-pre-v4` → `1b4224ecd721ce7e6428addde04182ad45b705a3` (recoverable prior v3.0 freeze)
  - **`confirmatory-v3-release`** → **`34f23edbad610d13c41d1e7d0c85c4ecf42b672f`** (final R1–R4 pre-release freeze; impl commit `358e46f35007ac522df3f9e5f5d4132a90723270`; `CPU CI` run `48089625477` passed in `44s`)
- **Final Frozen Cryptographic Hashes (`confirmatory-v3-release`):**
  - `configs/confirmatory_v3.yaml`: `ca4a0fff7b874c9c3e720bed9573ee13c6054c387a965efd034bd8f0f0661e3f`
  - `research/preregistration.md`: `0f4360e603967722c24e125cae7f32819b64602821cd2fc5400612e86577718a`
  - `experiments/confirmatory/run_confirmatory_v3.py`: `d879b48a7a3b783e6ce863dc57764f95ecf4729dfc528f8ed2374f64bf2109f1`
  - `experiments/confirmatory/analyze_confirmatory_v3.py`: `c6ac5d7ef115d9b5d65d11e382f599b47b9c4a72ac324727c443e310e003b685`
  - `notebooks/epistemic_colab_gpu_runner.ipynb`: `13ef85977ed994f4fe61f8f54b3d6db5739c489413a7a074f40babe53258e9d7`
- **Completed Work:**
  - All four targeted release corrections (**R1–R4**), state-matched CPU-vs-CUDA compatibility check (`0.0` clone diff), 52/52 pytest tests (0 warnings), ruff lint (0 errors), E0/E1/E2 smoke, and prepared E4 (`experiments/e4_guardrails/run_guardrail_campaign.py`) and E6 LoRA (`experiments/e6_language_bridge/run_lora_bridge.py`) dry-run-verified recipes.
- **Verified Execution Blocker on Native VM:**
  - Attempted locked Pool 0 execution on the 2-vCPU CPU-only VM (`15:08:35Z`–`15:18:27Z`); the execution harness enforces a hard `600s` (10-minute) command timeout (`exit code -1`), whereas one full locked pool (`N_train=20,000, epochs=35, 80 neural fits`) requires ~49 minutes on 2 vCPUs (~2.4 hours across Pools 0–2). Zero locked outcomes were generated or inspected (`results/CONFIRMATORY-003-LOCKED/` cleaned up). Interactive Google Colab provisioning requires authenticated user login unavailable in this remote sandbox.
- **Exact Next Step (Principal Investigator Colab Handoff — Authentication-Free):**
  - **Preferred (Zero Auth / Zero PAT / Zero Colab Secrets):** Download or open `notebooks/EPISTEMIC_Confirmatory_Standalone.ipynb` (`1.2 MiB`, SHA-256 `4ba6cdee7eac47b3496f86caaaa4975a865491d348a89161d16e2a59bef05d9f`, embedding 84 verified files from `confirmatory-v3-release` = `34f23edbad610d13c41d1e7d0c85c4ecf42b672f`, payload SHA-256 `a5a40efca44b63745951e988f1c0143a9f070be2bfbb4ff653433eb0731f617f`) in Google Colab with an **NVIDIA L4 (24 GB)** or **A100 (40 GB)** runtime, click **Runtime → Run all**, and approve Google Drive access (zero manual edits).
  - **Alternative (Authenticated GitHub Clone):** Preserved untouched at `notebooks/epistemic_colab_gpu_runner.ipynb` (`confirmatory-v3-release`).
  - Return the exported Google Drive artifact bundle (`epistemic_confirmatory003_LOCKED_34f23edb_*.zip`) to complete locked figures and manuscript Results updates.
