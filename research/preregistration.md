# Confirmatory Experiment Preregistration (REVISED POST-AUDIT-002 — Awaiting Authorization)

> **Status:** `DRAFT v2.0 / NOT YET EXECUTED`. Revised substantially from `FOUNDATION-001` based on `EPISTEMIC-AUDIT-002` empirical findings (repaired `O1`–`O4` references, `B5` classical comparator, source-ID dropout Pareto curve, exact latent-partition marginalization, and $N=2000$ tail-risk audit). Locked confirmatory splits (`test_id_locked`, `test_ood_locked`) have **not** been generated or accessed.

---

## 1. Focused Confirmatory Research Questions & Hypotheses

To avoid an unnecessarily broad multiple-comparison family, the locked confirmatory campaign tests **three primary hypotheses** (one per core contribution C1, C2, C3/C4) with strictly pre-specified primary endpoints and comparators:

### Primary Hypothesis H1 (C1 — Source-Identity Shortcut Mitigation)
- **Claim:** In independent heterogeneous-reliability worlds ($`Y \sim \mathrm{Bernoulli}(\pi)`$, $`r_i \sim \mathrm{Beta}(2.0, 1.5)`$), training with 50% source-ID dropout (`M1_id_dropout_50`) strictly improves posterior fidelity on **unseen sources** (`test_ood_unseen`) over standard contextualized Deep Sets (`M1_id_dropout_00`) while **not degrading** (and testing whether it improves) seen-source fidelity (`test_id_seen`) relative to the cross-world training-conditioned oracle `O3`.
- **Primary Endpoint:** Mean posterior KL divergence $`D_{\mathrm{KL}}(\mathrm{O2} \Vert p_\theta)`$ on `test_ood_unseen`.
- **Primary Comparator:** `M1_id_dropout_50` vs. `M1_id_dropout_00` (plus classical benchmark comparisons against `B3_EB_indep_bayes` on unseen sources and `B3_dawid_skene` / `O3` on seen sources).
- **Acceptance Criterion:** Upper bound of two-sided 95% crossed world $\times$ seed bootstrap CI for $`\Delta D_{\mathrm{KL}}(\mathrm{O2} \Vert p_{\mathrm{drop50}}) - D_{\mathrm{KL}}(\mathrm{O2} \Vert p_{\mathrm{drop00}})`$ strictly $< -0.10$ nats on `test_ood_unseen`, AND seen-source Brier non-inferiority within $+0.005$ of `M1_id_dropout_00`.
- **Failure Criterion:** Any failure to reduce unseen KL by $> 0.10$ nats, or seen-source Brier degradation $> 0.005$.

### Primary Hypothesis H2 (C2 — Uncertain & Partial Evidence Provenance)
- **Claim:** In cluster-dependent worlds ($`Y \to Z_j \to S_{j,1:k_j}`$) under **partial MCAR (50%) and hidden (0%) provenance** with strict hidden-source masking (`mask_hidden_provenance_source_ids=True`), mixed-provenance training (`M2_mixed_provenance`) strictly outperforms both observed-only `M2_cluster_aware` and naive-unknown classical `B5_classical_cluster_bayes` in proper scoring NLL, while `B5_classical_cluster_bayes` remains the stronger or equivalent reference at 100% observed provenance.
- **Primary Endpoint:** Negative Log-Likelihood (NLL, $\epsilon = 10^{-7}$) on `test_ood_partial50` and `test_ood_hidden00` (plus $`D_{\mathrm{KL}}(\mathrm{O4}_{\mathrm{latent}} \Vert p_\theta)`$ on tractable $`n \le 6`$ worlds).
- **Primary Comparators:** `M2_mixed_provenance` vs. `M2_cluster_aware` and `M2_mixed_provenance` vs. `B5_classical_cluster_bayes` (with mandatory `B5_fallback_hybrid` and `M1_history_only` reported side-by-side to verify whether mixed training beats simple fallback!).
- **Acceptance Criterion:** Crossed world $\times$ seed 95% CI strictly $< 0$ on NLL against both `M2_cluster_aware` and `B5_classical_cluster_bayes` on `test_ood_partial50` and `test_ood_hidden00` (Holm–Bonferroni adjusted $\alpha = 0.05$).
- **Failure Criterion:** If `B5_fallback_hybrid` or `M1_history_only` matches or beats `M2_mixed_provenance`, report explicitly that simple missing-provenance fallback suffices over specialized mixed training.

### Primary Hypothesis H3 (C3/C4 — Tail-Risk Inflation Under OOD Noisy Duplication & Classical vs. Neural Mitigation)
- **Claim:** Under OOD noisy copying ($`c = 0.80, k = 16 > k_{\max}^{\mathrm{train}} = 5`$), neural `M2_cluster_aware` suffers significantly higher **unconditional high-confidence error frequency** ($`e_{0.90} / N`$) and threshold-crossing overconfidence ($`C_{0.90}`$) than both exact `O2_single_world` and 3-parameter classical `B5_classical_cluster_bayes` despite low mean KL ($< 0.05$ nats), and stationary calibration-split temperature scaling fails to eliminate this tail-error surge.
- **Primary Endpoint:** Unconditional high-confidence error frequency $`e_{0.90} / N`$ at $\tau = 0.90$ (accompanied by exact counts $`e_{0.90} / n_{0.90}`$, conditional HCER $`R_{0.90}`$, Wilson 95% CIs, and matched-coverage risk $`R(c=0.40)`$).
- **Primary Comparator:** `M2_cluster_aware` vs. `B5_classical_cluster_bayes` (and `M2_temp_scaled` vs. `M2_cluster_aware`).
- **Acceptance / Failure Criteria:** Confirmed if `M2_cluster_aware` exceeds `B5_classical_cluster_bayes` in $`e_{0.90} / N`$ with non-overlapping crossed 95% CIs across $N = 5,000$ worlds and $S = 10$ seeds; falsified if neural scaling ($`N_{\mathrm{train}} = 20,000`$) closes the unconditional tail-error gap to within $1.2\times$ of `B5`.

---

## 2. Secondary & Exploratory Endpoints (Explicitly Separated From Primary Family)

- **Secondary:** Brier score, excess Brier decomposition ($`\mathbb{E}[(p_\theta - p^*)^2]`$ and cross-term $`z_{\mathrm{cross}}`$), multi-threshold HCER across $\tau \in \{0.70, 0.80, 0.90, 0.95, 0.99\}$, matched-coverage risks $R(c)$ at $c \in \{0.20, 0.40, 0.60, 0.80\}$, AURC, 95th/99th percentile local error $|\epsilon_i|$, duplication sensitivity $D_k$, and strong-bloc vs. weak-bloc stratification (Berti-Equille, 2026).
- **Exploratory:** Asymmetric error channels ($`P(S=1 \mid Y=1) \neq P(S=0 \mid Y=0)`$), MNAR provenance missingness, misattributed provenance (20%), observable recent-outcome shift ($`m_{\mathrm{recent}} = 8`$) vs. silent shift ($\Delta r = -0.35$), `M1_id_history_gated`, `M3_set_attention`, `B6_robust_shift_bayes`, and `M2_conservative_abstain`.

---

## 3. Hardened Statistical Protocol & Multiplicity Control

1. **Four Explicit Sources of Variance:**
   - *Evaluation-world sampling uncertainty:* Controlled via $N = 5,000$ locked worlds per condition (giving Wilson 95% CI half-width $< 0.008$ on a 3% unconditional error rate and $< 0.025$ on conditional HCER at 13% coverage, $n_{\mathrm{hc}} \approx 650$).
   - *Training-seed variability:* Controlled via **$S = 10$ independent training seeds** per neural model (resolving the `small_seed_warning` limitation of 5-seed pilots).
   - *Source-population variability:* Confirmatory E1/E2 evaluate across **3 independently sampled unseen source pools** (aggregating source-population variance rather than fixing a single 32-source draw!).
   - *Crossed uncertainty inference:* All confirmatory CIs use **two-way crossed world $\times$ seed bootstrap** (2,000 resamples preserving world pairing across comparators) plus per-seed tables and individual seed differences. Never treat $(S \times W)$ cells as independent observations.
2. **Multiplicity Correction:** Holm–Bonferroni family-wise error control at $\alpha = 0.05$ across the **4 primary confirmatory pairwise tests** (H1 unseen KL, H2 partial-50 NLL vs. `M2_obs` & `B5`, H3 noisy-$k=16$ unconditional HCER vs. `B5`). All secondary and exploratory metrics are reported unadjusted and labeled `EXPLORATORY`.
3. **Locked Test Firewall:** Locked datasets (`test_id_locked`, `test_ood_locked`) are generated with dedicated locked seeds ONLY after Scientific Director approval and code/hyperparameter freeze, hashed via SHA-256, and evaluated **exactly once**.

---

## 4. Sample Size Justification & Hybrid Compute Budget

- **Training scale:** $N_{\mathrm{train}} = 20,000$ worlds, $N_{\mathrm{cal}} = 2,000$ separate calibration worlds, $N_{\mathrm{test}} = 5,000$ worlds per locked split, $S = 10$ seeds.
- **Why $N_{\mathrm{test}} = 5,000$?** At $\tau = 0.90$ under noisy copying ($c = 0.80, k = 16$), the exact oracle's coverage is only $C_{0.90} \approx 13.2\%$. On $N = 500$ worlds this gave only $n_{\mathrm{hc}} = 70$ (causing the unstable `1/70` `FOUNDATION-001` ratio). At $N = 5,000$, $n_{\mathrm{hc}} \approx 660$, yielding tight Wilson intervals ($\pm 2\%$ on conditional HCER and $\pm 0.3\%$ on unconditional error frequency).
- **Compute Budget:**
  - *Tier 2 (Google Colab 1× L4 or A100 GPU via `notebooks/epistemic_colab_gpu_runner.ipynb`):* Estimated **20–35 minutes** wall-clock (~0.5 GPU-hours, well within the 2 GPU-hour budget) for the complete 10-seed confirmatory E1 + E2 locked suite.
  - *Tier 1 (Native 2-vCPU VM / External CPU Reproducibility):* Compact 5-seed reproduction (`make reproduce-cpu`) remains $< 10$ minutes on CPU.
