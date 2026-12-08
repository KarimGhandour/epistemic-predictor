# Computational Strategy — Cloud-First Architecture with CPU Reproducibility

This document records the verified infrastructure audit for the cloud execution environment and defines the hybrid computational strategy supporting both large-scale accelerator studies and lightweight external CPU reproducibility.

---

## 1. Verified Native Cloud Environment Audit (December 8, 2026)

| Component | Verified Value |
| :--- | :--- |
| **Operating System** | Ubuntu 24.04 x86_64 (`Linux 6.18.65 #1-DevBox SMP`, KVM hypervisor) |
| **CPU** | Intel Xeon @ 2.30 GHz, **2 vCPUs** (2 cores, 1 thread/core, AVX2 + FMA) |
| **Memory** | **7.8 GiB RAM** (~7.3 GiB available), 8.0 GiB swap |
| **GPU / TPU** | **None attached** (`nvidia-smi` absent; no `/dev/nvidia*`, `/dev/accel*`, `/dev/dri*` devices) |
| **Persistent Storage** | 98 GB overlay filesystem (~84 GB available; persisted across conversation pauses) |
| **Execution Limits** | `ulimit -t unlimited`, `ulimit -v unlimited`, 1,024 open files |
| **Network Access** | Outbound HTTPS to PyPI, PyTorch wheel index (`download.pytorch.org`), and GitHub (`gh` authenticated) |
| **Connected Cloud Plugins** | `github` only (no direct Colab/Drive provisioning API mounted in VM) |

---

## 2. Hybrid Two-Tier Compute Architecture

### Tier 1 — CPU-Reproducible Verification & Pilot Pathway (Native VM / CI / External Laptops)
- **Dependency isolation:** `uv sync` resolves CPU-only PyTorch (`torch==2.15.0+cpu`, ~200 MB wheel) on Linux via `[tool.uv.sources]` while preserving native MPS/CPU PyTorch on Apple Silicon macOS.
- **Target workloads:**
  - Full unit test and analytical/quadrature/SBC validation suite (`make test`).
  - CI smoke tests (`make smoke`, < 30s on 2 vCPUs).
  - Exact batched log-space Bayesian inference (E0: 5,000 worlds in < 65s on 2 vCPUs).
  - 5-seed preliminary E1 and E2 development pilots (3,000 training worlds, 1,000 dev worlds, ~8k–22k parameter neural predictors).
  - Deterministic publication figure regeneration from stored JSON/CSV results (`python -m epistemic.visualization.plots`).

### Tier 2 — Cloud GPU Pathway (Google Colab GPU Accelerator Sessions)
Because the native cloud devbox VM lacks an attached GPU/TPU, larger confirmatory and downstream studies execute via the pinned notebook [`notebooks/epistemic_colab_gpu_runner.ipynb`](../notebooks/epistemic_colab_gpu_runner.ipynb):
- **Device-agnostic codebase:** Every training and evaluation script accepts `--device auto|cpu|cuda|mps` and uses vectorized batch tensor operations (`torch.bmm` cluster pooling, batched DataLoaders) that transition to CUDA without code changes.
- **Zero PyTorch overwrite on Colab:** The notebook installs `epistemic-predictor` via `pip install --no-deps -e .` so Colab's preinstalled CUDA-matched PyTorch and cuDNN remain intact.
- **Pinned provenance & artifact export:** Checks out a specified Git commit SHA (`REPO_REF`), logs GPU model/VRAM/CUDA metadata (`hardware_audit.json`), runs pytest + E0 before neural runs, regenerates plots, and exports a timestamped `.zip` archive to Google Drive (`/content/drive/MyDrive/epistemic-predictor-artifacts/`).

---

## 3. Scaled Experimental Budget Recommendations

| Campaign | Target Compute Tier | Scale Justification | Estimated Wall-Clock Budget |
| :--- | :--- | :--- | :--- |
| **E0 Oracle Validation** | Tier 1 (CPU / CI) | Exact analytical + SBC ($N = 5,000$ worlds) | ~1 min (2 vCPUs) |
| **E1/E2 Dev Pilots** (`FOUNDATION-001`) | Tier 1 (CPU) | 3k train / 1k dev, 5 seeds, machinery & confounder checks | ~2–4 min (2 vCPUs) |
| **Confirmatory E1/E2 Grid** | Tier 2 (Colab L4 / A100) | 20k train / 5k locked ID & OOD splits, 10 seeds, $n \in \{4,8,16,32,64\}$, Set Transformer / attention baselines, asymmetric error channels, partial/hidden provenance | ~15–30 min (1× A100/L4) |
| **E3 System-2 Inference Scaling** | Tier 2 (Colab A100) | Nontrivial multi-latent factor graphs ($K = 8\text{–}16$ latents), importance sampling vs. amortized proposals vs. GFlowNet sampling (after simpler methods validated) | ~30–60 min (1× A100) |
| **E4 Conservative Bayesian Guardrails** | Tier 1 (pilot) / Tier 2 (full) | Upstream `ExplodingBandit` reproduction (10,000 episodes × 13 guardrails × 3 thresholds) + approximate/correlated-source guardrail stress sweeps | ~10–25 min (1× L4/A100) |
| **Future LLM Truthification / Probing** | Tier 2 (Colab A100 40/80GB) | 7–8B open-weight frozen activation probing or LoRA fine-tuning on contextualized vs. raw corpora | ~1–4 hrs (1× A100 80GB) |
