# Limitations, Threats to Validity, and Infrastructure Constraints

## 1. Scientific Scope Limitations

1. **Synthetic Epistemic Worlds vs. Natural-Language Discourse:**
   Our worlds represent propositions as latent binary variables $Y \in \{0, 1\}$ and observations as structured tuples $e_i = (s_i, \text{source}_i, \text{history}_i, \text{provenance}_i)$. This isolates the probabilistic inference and representation problem cleanly, but does not address natural-language extraction ("truthification" of free text), pragmatic ambiguity, or semantic anchoring across open-ended vocabularies.
2. **Symmetric Reporting Errors (Initial Scope):**
   E0–E2 initially adopt a symmetric reporting model $P(S_i = Y \mid Y, r_i) = r_i$. Real-world biased or partisan sources exhibit asymmetric sensitivity and specificity ($`P(S_i=1 \mid Y=1) \neq P(S_i=0 \mid Y=0)`$). Dawid–Skene (`B3_DS`) natively supports asymmetric confusion matrices; extending our world generator and exact oracle to asymmetric error channels is straightforward and planned for confirmatory E1/E2 stress tests.
3. **Observed vs. Hidden Provenance:**
   In the E2 development pilot, `M2_cluster_aware` receives observed `cluster_id` provenance labels. Real-world information ecosystems frequently exhibit *hidden* or *partial* provenance where copying must be inferred from cross-world co-occurrence patterns (Dong et al., 2009; Berti-Equille, 2026). As Berti-Equille (2026) demonstrates, unsupervised decorrelation without labeled anchors faces a fundamental identifiability boundary when the largest correlated bloc is the most accurate group.
4. **Finite-Sample Neural Calibration vs. Formal Safety Proofs:**
   Empirical calibration improvements in E1–E2 and empirical harm–utility reductions in E4 do **not** constitute formal safety theorems comparable to Bengio et al. (2025a) or Bengio et al. (2026). All empirical claims remain scoped to the tested synthetic generative families and shift regimes.
5. **Preliminary Pilot Restrictions:**
   All empirical numbers collected during `EPISTEMIC-FOUNDATION-001` are evaluated exclusively on `dev` and `dev_shift` partitions (`PRELIMINARY RESULT`). Locked confirmatory splits (`test_id_locked`, `test_ood_locked`) remain untouched pending review.

---

## 2. Verified Cloud Infrastructure Constraints (Audited December 8, 2026)

| Resource | Verified Native Cloud VM Spec | Implication |
| :--- | :--- | :--- |
| **OS & Kernel** | Ubuntu 24.04 x86_64 (`Linux 6.18.65`, KVM) | Reproducible Linux CI/dev parity |
| **CPU** | Intel Xeon @ 2.30 GHz, **2 vCPUs** (AVX2, FMA) | Fast for E0–E2 pilots and vectorized exact Bayes; modest CPU parallelism |
| **RAM / Swap** | **7.8 GiB RAM** (~7.3 GiB free), 8.0 GiB swap | Sufficient for medium synthetic benchmarks (up to ~100k worlds in RAM) |
| **GPU / TPU** | **None attached** (`nvidia-smi` absent; no `/dev/nvidia*` or `/dev/accel*`) | Native VM cannot run CUDA/TPU workloads |
| **Storage** | 98 GB overlay (~84 GB free) | Ample for synthetic benchmarks, results, and figures |
| **Connected Plugins** | `github` only (no Drive/Colab API attached to VM) | Colab GPU jobs run via pinned executable notebook (`notebooks/epistemic_colab_gpu_runner.ipynb`) |

### Hybrid Cloud-First + CPU-Reproducible Strategy
- **CPU Pathway (Native VM & External Reviewers):** All E0 validation, E1/E2 pilots, unit tests, figure regeneration, and lightweight confirmatory benchmarks execute deterministically on CPU via `uv sync` + `Makefile`.
- **Cloud GPU Pathway (Google Colab / CUDA):** All PyTorch models and runners expose `--device auto|cpu|cuda|mps` and batched tensorized execution. Larger confirmatory sweeps (10+ seeds, large report counts $n \le 64$, neural attention / Set Transformer ablations, E3 multi-latent factor graphs / GFlowNets, E4 bandit sweeps, and future LLM truthification/probing) are packaged for execution in Google Colab GPU sessions via `notebooks/epistemic_colab_gpu_runner.ipynb` with pinned Git commit hashes and automated artifact export.
