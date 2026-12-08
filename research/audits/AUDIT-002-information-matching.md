# AUDIT-002 — Repaired Bayesian Reference Hierarchy, Excess Brier Decomposition, and Information-Access Matrix

> **Audit Scope:** Internal methodological repair under `EPISTEMIC-AUDIT-002` (Phase P1), addressing the cross-world information confounder identified during `EPISTEMIC-FOUNDATION-001`.

---

## 1. Diagnosis of the `FOUNDATION-001` Reference Confounder (`VERIFIED RESULT`)

In `FOUNDATION-001`, every model in `E1` was compared primarily against the single-world observable oracle (`O1_info_matched`), which conditions strictly on the current evaluation world's track record $h_i = (k_i, m_i)$ and population prior $\mathrm{Beta}(\alpha_0, \beta_0)$. However, models receiving persistent `source_id`s during training (`B2_source_id_neural`, `B3_dawid_skene`, `M1_deepsets`, `M1_flat_concat`) legitimately pool information about each of the 32 seen sources across all 3,000 training worlds (~750 observations per source).

Consequently, on the `dev` (seen-source) split, `B3_dawid_skene` achieved Brier `0.0238` vs. `O1_info_matched` `0.0547`, causing $`D_{\mathrm{KL}}(\mathrm{O1}_{\mathrm{info}} \Vert p_{\mathrm{DS}}) = 0.1600`$ nats to *penalize* a legitimately more informed predictor!

---

## 2. Repaired Four-Tier Bayesian Reference Hierarchy (`O1`–`O4`)

Implemented in `src/epistemic/oracle/references.py` and `src/epistemic/oracle/latent_graph.py`:

### `O1` — Privileged Oracle (`o1_privileged_predict`)
Conditions on exact simulator latent parameters ($r_i$ or $q_j$, true cluster assignments, true $c_{j,\ell}$, true $\pi$). Retained strictly as a diagnostic Bayes lower bound under full parameter knowledge.

### `O2` — Single-World Observable Oracle (`o2_single_world_predict`)
Conditions strictly on the current world's observable reports $S$, independently obtained current-world histories $h_i = (k_i, m_i)$, observed provenance (enforcing `respect_provenance_known=True` so hidden-provenance reports are **never** secretly grouped via `source_ids`), and declared population prior $(\pi, \alpha_0, \beta_0)$.

### `O3` — Cross-World Training-Conditioned Oracle (`o3_cross_world_*_predict`)
Conditions on the observable training dataset $`\mathcal{D}_{\mathrm{train}}`$ plus current-world observables $`E_{\mathrm{eval}}`$:

1. **Independent sources (`o3_cross_world_independent_predict`):**
   Let $(a_s, b_s)$ denote correct and incorrect claims emitted by persistent source $s$ across labeled training worlds, and $(k_s^{\mathrm{eval}}, m_s^{\mathrm{eval}})$ denote source $s$'s disjoint verified history at evaluation time. Under conditional independence given $r_s$:

$$
r_s \mid \mathcal{D}_{\mathrm{train}}^{\mathrm{claims}}, h_s^{\mathrm{eval}} \sim \mathrm{Beta}\big(\alpha_0 + k_s^{\mathrm{eval}} + a_s,\; \beta_0 + m_s^{\mathrm{eval}} - k_s^{\mathrm{eval}} + b_s\big).
$$

   - For **unseen sources** ($a_s = b_s = 0$), `O3` reduces **identically** to `O2` (verified to $10^{-12}$ in `tests/test_audit_002.py`).
   - **Double-Counting Audit (`audit_history_double_counting`):** Explicitly inspects per-source `(k, m)` variance across training worlds. In `FOUNDATION-001`'s generator (`per_world_fresh_history`), histories are drawn fresh per world (`n_sources_with_constant_history = 0/32`), so summing training histories yields `O3_train_full_fresh` without double counting. When `history_persistence_mode="persistent_fixed"`, each source carries one fixed track record across worlds, and the double-counting guard raises `ValueError` if a caller attempts to sum training histories across worlds.
2. **Dependent sources (`o3_cross_world_dependent_predict`):**
   Each training cluster $j$ with origin source $s$ generates only **one** latent observation $Z_j$ regardless of copy count $k_j$. Counting $k_j$ reports as independent reliability trials would severely double-count $Z_j$. Instead, `O3` accumulates exact cluster log-likelihoods $\log P(S_{w,j} \mid Y_w, q_s, c_{w,j})$ across training clusters and integrates over $q_s \in (0, 1)$ via 81-point Gauss–Legendre quadrature (exact invariance to training copy count $k_j = 1$ vs. $k_j = 8$ verified to $10^{-10}$ in `tests/test_audit_002.py`).

### `O4` — Information-Restricted Oracle Family
Provides exact (or explicitly bounded) Bayes-optimal references matched to each predictor's true observable information set:
- **`O4_claims_only_prior` / `O4_claims_only_train`:** Marginalizes $r_i \sim \mathrm{Beta}(\alpha_0, \beta_0)$ (or conditions on finite seen-pool mean accuracy from $`\mathcal{D}_{\mathrm{train}}`$). Exact reference for `B0b` and `B1_raw_neural`.
- **`O4_claims_and_id`:** Conditions on $(a_s, b_s)$ from $`\mathcal{D}_{\mathrm{train}}`$ and current claims + `source_id` ONLY (no histories). Exact reference for `B2_source_id_neural` and supervised upper bound for unsupervised `B3_dawid_skene`.
- **`O4_claims_and_history`:** Equivalent to independent `O2`. Exact reference for `B3_EB`, `M1_history_only`, and `M1_randomized_source_identity`.
- **`O4_claims_history_observed_prov`:** Equivalent to dependent `O2` with `respect_provenance_known=True`. Exact reference for `M2_cluster_aware` and `B5_classical_cluster_bayes` under 100% observed provenance.
- **`O4_latent_partition_exact` (`src/epistemic/oracle/latent_graph.py`):** Exact marginalization $P(Y \mid E) = \sum_G P(Y \mid E, G) P(G \mid E)$ over all set partitions $G$ consistent with observed provenance constraints under a $\mathrm{CRP}(\theta)$ prior for tractable small worlds ($n \le 7$; Bell numbers $B_4=15, B_5=52, B_6=203$).

---

## 3. Excess Brier Risk Decomposition & Verification (`E1-SOURCE-DROPOUT-003`, `PRELIMINARY RESULT`)

For any reference posterior $p^* = P(Y = 1 \mid I)$ and approximation $p_\theta$, the exact algebraic decomposition is

$$
\frac{1}{N} \sum_{i=1}^{N} (Y_i - p_{\theta, i})^2 = \frac{1}{N} \sum_{i=1}^{N} (Y_i - p^*_i)^2 + \frac{1}{N} \sum_{i=1}^{N} (p_{\theta, i} - p^*_i)^2 + \frac{2}{N} \sum_{i=1}^{N} (Y_i - p^*_i)(p^*_i - p_{\theta, i}).
$$

If $p^*$ conditions on all information available to $p_\theta$ and is well-specified, the finite-sample cross term has mean zero and standardized $z$-score $`z_{\mathrm{cross}} \approx \mathcal{N}(0, 1)`$. A strongly negative $`z_{\mathrm{cross}} \ll -2`$ detects either an unmodeled information advantage in $p_\theta$ or misspecification in $p^*$.

Verified on `E1-SOURCE-DROPOUT-003` (`dev` seen sources, $N = 1,000$ worlds):

| Model | Matched Reference $p^*$ | `dev` Brier | $D_{\mathrm{KL}}(p^* \Vert p_\theta)$ | Expected Excess Brier $\mathbb{E}[(p_\theta - p^*)^2]$ | Cross-Term $z_{\mathrm{cross}}$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `B0b_smoothed_freq` | `O4_claims_only_train` | 0.1975 | 0.0182 | 0.00692 | `+1.48` |
| `B3_dawid_skene` | `O4_claims_and_id` | 0.0238 | **0.0003** | **0.00010** | `-0.95` |
| `B3_EB_indep_bayes` | `O4_claims_and_history` (`O2`) | 0.0547 | **0.0006** | **0.00012** | `-0.51` |
| `B2_source_id_neural` | `O4_claims_and_id` | 0.0374 | 0.0634 | 0.01132 | `+0.76` |
| `M1_id_dropout_00` | `O3_train_labels_plus_eval_hist` | 0.0373 | 0.0546 | 0.01049 | `+1.07` |
| `M1_id_dropout_50` | `O3_train_labels_plus_eval_hist` | 0.0313 | 0.0184 | 0.00548 | `+0.96` |
| `M1_id_history_gated` | `O3_train_labels_plus_eval_hist` | 0.0299 | 0.0136 | 0.00391 | `+1.22` |
| `M1_history_only` | `O4_claims_and_history` (`O2`) | 0.0547 | 0.0056 | 0.00155 | `-1.38` |

**Interpretation:** Once each predictor is paired with its exact information-matched reference, **every cross-term $z$-score lies within $[-1.4, +1.5]$**. The apparent `FOUNDATION-001` discrepancy (`B3_dawid_skene` beating `O1_info_matched`) is fully explained by cross-world persistent-source pooling (`O3`/`O4_claims_and_id`), with residual `B3_dawid_skene` KL error of only `0.0003` nats!

---

## 4. Updated Per-Model Information Access Matrix

| Model / Reference | Claims $s_i$ | Source ID $u_i$ | History $(k_i, m_i)$ | Observed Cluster & $c_i$ | Train Labels $Y$ | True Latent $(r, q, Z)$ | Appropriate Matched Reference |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `O1_privileged` | Yes | Yes | N/A | True cluster & $c$ | N/A | **Yes** | Diagnostic lower bound |
| `O2_single_world` | Yes | Only if `pk` | **Yes** (+ prior) | Observed only | No | No | Self |
| `O3_cross_world` | Yes | **Yes** | **Yes** (+ prior) | Observed only | **Yes** | No | Self |
| `O4_latent_partition_exact` | Yes | No | **Yes** (+ prior) | Constraints only | No | No | Exact small-world ($n \le 7$) |
| `B0a`, `B0b` | Yes | No | No | No | No | No | `O4_claims_only_prior` |
| `B1_raw_neural` | Yes | No | No | No | **Yes** | No | `O4_claims_only_train` |
| `B3_dawid_skene` | Yes | **Yes** | No | No | No (unsup.) | No | `O4_claims_and_id` (upper bound) |
| `B2_source_id_neural` | Yes | **Yes** | No | No | **Yes** | No | `O4_claims_and_id` |
| `B3_EB` / `B4_indep_bayes` | Yes | No | **Yes** | No (indep.) | **Yes** ($\hat{\pi}$) | No | `O4_claims_and_history` (`O2` indep.) |
| `B5_classical_cluster_bayes` | Yes | No | **Yes** | **Yes** (known $c$) | **Yes** ($\hat{\pi}$) | No | `O2_single_world` (exact equiv. as $(\hat{\pi},\hat{\alpha},\hat{\beta}) \to$ true) |
| `B5_fitted_copy_cluster_bayes` | Yes | No | **Yes** | Cluster IDs only ($\hat{c}$ fitted) | **Yes** ($\hat{\pi}$) | No | `O2_single_world` (upper bound) |
| `B6_robust_shift_bayes` | Yes | No | **Yes** | Optional | **Yes** ($\hat{\pi}$) | No | `O2_single_world` (stationary) / shift robust |
| `M1_history_only`, `M1_rand_id` | Yes | No / rand. | **Yes** | No | **Yes** | No | `O4_claims_and_history` (`O2`) |
| `M1_deepsets`, `M1_id_dropout`, `M1_id_history_gated` | Yes | **Yes** | **Yes** | No | **Yes** | No | `O3_cross_world` (seen) / `O2` (unseen) |
| `M2_cluster_aware`, `M2_mixed_provenance`, `M3_set_attention`, `B5_fallback_hybrid` | Yes | No | **Yes** | **Yes** (masked if unknown) | **Yes** | No | `O2_single_world` (100% prov) / `O4_latent_partition_exact` (partial/hidden, $n \le 7$) |
