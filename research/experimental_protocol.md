# Experimental Protocol & Limitations

## 1. Dataset Partitioning and Anti-Leakage Discipline

All synthetic datasets are partitioned strictly at the **latent world level** (and, for unseen-source out-of-distribution splits, additionally across **disjoint source populations**):

1. `train`: Used to fit neural predictors (`B1`, `B2`, `M1*`, `M2*`) and classical estimators (`B3_DS`, empirical prior/reliability parameters).
2. `dev`: Used exclusively during the preliminary pilot (`EPISTEMIC-FOUNDATION-001`) to validate pipelines, check numerical stability, profile runtime, and identify confounders.
3. `dev_shift`: Separate development-only shifted split (unseen sources, shifted reliability, or shifted duplication counts) used during pilot diagnostics to test failure modes without touching locked confirmatory test splits.
4. `calibration`: Held-out split reserved for optional post-hoc calibration (e.g., temperature scaling) in confirmatory studies.
5. `test_id_locked`: Locked in-distribution confirmatory test split. **Never accessed during pilot development or hyperparameter selection.**
6. `test_ood_locked`: Locked out-of-distribution confirmatory test split (unseen sources, reliability shift, prior shift, unseen cluster sizes). **Never accessed during pilot development.**

### Leakage Prevention Guarantees
- Every split uses an independent, deterministic `numpy.random.Generator` seeded via `SeedSequence` with a split-specific salt.
- Source track-record histories $h_i = (k_i, m_i)$ are sampled independently from each world's latent $Y$, preventing label leakage from target $Y$ into observable history features.
- `WorldInstance` cleanly separates `observable: ObservableWorld` from `privileged: PrivilegedWorldState`. Every predictor interface accepts **only** `ObservableWorld`.
- Every generated dataset writes a SHA-256 manifest recording generator version, config, seed, split sizes, source pools, and hash.

---

## 2. Metrics and Statistical Discipline

### 2.1 Primary Predictive & Posterior Metrics
- **Brier Score:** $\mathrm{BS} = \frac{1}{N} \sum_{w=1}^N (p_w - y_w)^2$.
- **Negative Log-Likelihood (NLL):** $\mathrm{NLL} = -\frac{1}{N} \sum_{w=1}^N [y_w \log \tilde{p}_w + (1 - y_w) \log(1 - \tilde{p}_w)]$, with declared probability clipping $\tilde{p}_w = \mathrm{clip}(p_w, \epsilon, 1-\epsilon)$, $\epsilon = 10^{-7}$.
- **Posterior Approximation Error ($D_{\mathrm{KL}}$ and MAE):**

$$
D_{\mathrm{KL}}(p^* \Vert p_\theta) = \frac{1}{N} \sum_{w=1}^N \left[ p^*_w \log \frac{p^*_w}{\tilde{p}_{\theta,w}} + (1 - p^*_w) \log \frac{1 - p^*_w}{1 - \tilde{p}_{\theta,w}} \right], \qquad \mathrm{MAE}_{\mathrm{post}} = \frac{1}{N} \sum_{w=1}^N |p^*_w - p_{\theta,w}|,
$$

  evaluated separately against **`O2_single_world`** / **`O3_cross_world`** (information-matched Bayes optimal) and **`O1_privileged`** (oracle with ground-truth parameters).

### 2.2 Calibration and Failure-Mode Diagnostics
- **ECE (Uniform 15-bin & Adaptive 15-bin):** Declared explicitly; never reported in isolation.
- **Calibration Intercept & Slope:** Logistic regression $\mathrm{logit}(y) \sim a + b \cdot \mathrm{logit}(\tilde{p})$ (ideal: $a = 0, b = 1$).
- **High-Confidence Error Rate (HCER):** Error rate conditioned on $|p - 0.5| \ge 0.4$ (confidence $\ge 0.90$), reported alongside exact event counts and denominator $n_{\mathrm{hc}}$.
- **Worst-Group Performance:** Stratified by reliability regime, presence of adversarial sources, or cluster duplication size.
- **Risk–Coverage Curve & AURC:** 0–1 error risk as a function of coverage when abstaining on lowest-confidence predictions.
- **Duplication Sensitivity ($D_k$):** Mean $|p_\theta(Y=1 \mid E^{(k)}) - p_\theta(Y=1 \mid E^{(1)})|$ when a single cluster's exact copies are replicated $k \in \{1, 2, 4, 8, 16\}$ times while holding independent observations fixed.

### 2.3 Multi-Seed Statistical Reporting
- Minimum **5 independent training seeds** for neural predictors in pilots (10 seeds planned for confirmatory runs).
- Report individual seed results, mean $\pm$ SD, and world-level **paired bootstrap 95% confidence intervals** (1,000 resamples at the world level) for key method comparisons.

---

## 3. Documented Scope Limitations

1. **Synthetic Binary Worlds vs. Natural-Language Scientist AI:** Our worlds isolate probabilistic inference over binary propositions and explicit metadata tuples. They do **not** test natural-language parsing ("truthification" of raw text), semantic anchoring across open vocabularies, or LLM-scale implicit agency.
2. **Exact vs. Approximate Realizability:** In E0–E2, the exact Bayes optimal references assume the generative family is known; real-world model misspecification is probed only through explicit controlled shift conditions (prior shift, reliability shift, hidden provenance).
3. **Observed vs. Hidden Provenance:** In the E2 pilot, `M2_cluster_aware` receives observed cluster provenance (`cluster_id`); inferring latent copying graphs from *hidden* provenance without metadata requires multi-world co-occurrence modeling (e.g., Dong et al., 2009; Berti-Equille, 2026) and is explicitly deferred to confirmatory E2 extensions.
4. **No Formal Safety Theorem Claimed:** Empirical gains in calibration or guardrail trade-offs (E4) do not constitute a general formal safety guarantee.
5. **Preliminary Pilot Scope:** Results obtained in `EPISTEMIC-FOUNDATION-001` are strictly `PRELIMINARY RESULT` (dev split only) and do not establish confirmatory conclusions until reviewed and executed on locked test splits.
