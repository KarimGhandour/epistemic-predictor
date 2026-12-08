# Confirmatory Experiment Preregistration (DRAFT — Awaiting Scientific Director Review)

> **Status:** `DRAFT / NOT YET EXECUTED`. Locked confirmatory test splits (`test_id_locked`, `test_ood_locked`) will not be generated or accessed until the Principal Investigator and Scientific Director review the `EPISTEMIC-FOUNDATION-001` checkpoint report and freeze this specification.

---

## 1. Preregistered Confirmatory Hypotheses

### H1 (Epistemic Contextualization — Representation vs. Information)
In heterogeneous-reliability independent synthetic worlds ($Y \sim \mathrm{Bernoulli}(\pi)$, $r_i \sim \mathrm{Beta}(\alpha_0, \beta_0)$ with observable track records $h_i = (k_i, m_i)$):
- **H1a (Information + Contextualization):** `M1_deepsets` and `M1_history_only` achieve strictly lower posterior divergence $D_{\mathrm{KL}}(p^*_{\mathrm{info}} \Vert p_\theta)$ and Brier score than raw-evidence (`B1_raw_neural`) and vote-frequency (`B0b_smoothed_freq`) baselines.
- **H1b (Representation Control — Information-Matched):** On identical observable inputs, parameter budgets, and training worlds, permutation-invariant `M1_deepsets` achieves strictly lower $D_{\mathrm{KL}}(p^*_{\mathrm{info}} \Vert p_\theta)$ than fixed-order `M1_flat_concat` (two-sided paired world bootstrap 95% CI strictly below zero).
- **H1c (Unseen-Source Generalization):** Under unseen deployment sources (`test_ood_unseen`), `M1_history_only` retains low $D_{\mathrm{KL}}(p^*_{\mathrm{info}} \Vert p_\theta)$ comparable to classical `B3_EB`, whereas source-ID-only models (`B2_source_id_neural`, `B3_dawid_skene`) collapse toward population priors.
- **H1d (Classical Benchmark Comparison):** We explicitly test whether `M1_deepsets` / `M1_history_only` matches or trails the 3-parameter classical Empirical Bayes baseline (`B3_EB`) in well-specified independent worlds, reporting any neural approximation gap transparently.

### H2 (Correlated Evidence, Duplication & False Consensus)
In cluster-dependent worlds ($Y \to Z_j \to S_{j,1:k_j}$) evaluated on matched duplication sweeps $k \in \{1, 2, 4, 8, 16, 32\}$:
- **H2a (Exact-Copy Invariance & OOD Cluster Extrapolation):** `M2_cluster_aware` achieves significantly lower exact-copy duplication sensitivity $D_k$, posterior KL divergence, and high-confidence error rate ($\mathrm{HCER}_{0.90}$) than both naive independent Bayes (`B4`) and additive contextualized Deep Sets (`M1_history_only`), including at OOD cluster sizes ($k > k_{\max}^{\mathrm{train}}$).
- **H2b (Weak-Bloc vs. Strong-Bloc Correlated Regimes — Incorporating Berti-Equille, 2026):** Stratifying evaluation by whether the duplicated cluster is weaker ($q_0 < \bar{q}_{-0}$) or stronger ($q_0 > \bar{q}_{-0}$) than independent clusters tests both false-consensus failure and whether excessive decorrelation harms accuracy when the correlated bloc is strongest.
- **H2c (Hidden & Partial Provenance Failure Diagnostic):** Evaluating `M2_cluster_aware` under `provenance_visibility ∈ {observed, partial, hidden}` quantifies the exact degradation when copying links are unobserved, motivating cross-world dependence inference.

---

## 2. Primary Confirmatory Metric & Decision Criteria

- **Primary Metric (E1 & E2):** Mean exact posterior divergence $D_{\mathrm{KL}}(p^*_{\mathrm{info}} \Vert p_\theta)$ against the information-matched Bayes optimal reference `O1_info_matched`.
- **Co-Primary Predictive & Safety Metrics:** Brier score, NLL ($\epsilon = 10^{-7}$), $\mathrm{HCER}_{0.90}$ (with exact counts and denominators), AURC, and duplication sensitivity $D_k$.
- **Seeds & Uncertainty:** 10 independent training seeds per neural architecture; paired world-level bootstrap (2,000 resamples, 95% BCa/percentile CI) and Holm–Bonferroni correction across preregistered pairwise comparisons.
- **Locked Test Protocol:** `test_id_locked` ($N = 5,000$ worlds) and `test_ood_locked` ($N = 5,000$ worlds per shift axis: unseen sources, prior shift $\pi = 0.2$, reliability shift $\Delta r = -0.35$, asymmetric reporting noise, OOD $n \in \{4, 16, 32, 64\}$, and OOD duplication $k \in \{1, 2, 4, 8, 16, 32\}$) will be evaluated **exactly once** after code and hyperparameter freeze.

---

## 3. Proposed Hybrid Compute Budget (Cloud-First + CPU-Reproducible)

- **Native CPU Devbox / CI:** Verification suite, smoke tests, and compact 5-seed CPU reproduction target (`make reproduce-cpu`, < 5 min).
- **Google Colab GPU (A100 / L4 via `notebooks/epistemic_colab_gpu_runner.ipynb`):** Full 10-seed confirmatory E1/E2 grid ($N_{\text{train}} = 20,000$ worlds, $n \in \{4, 8, 16, 32, 64\}$, adding Set Transformer / attention baselines, asymmetric error channels, and partial/hidden provenance sweeps): estimated 15–30 minutes on 1× A100/L4 GPU.
