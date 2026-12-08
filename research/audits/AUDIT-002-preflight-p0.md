# AUDIT-002 — Targeted Confirmatory Preflight Addendum (Phase P0)

> **Scope:** Targeted preflight corrections executed prior to merging Draft PR #1 and creating the `audit-002` tag (`EPISTEMIC-CONFIRMATORY-003`, Phase P0). Preserves all `FOUNDATION-001` (`01260aa`) and `AUDIT-002` (`9fbb4e6`) experimental artifacts completely unchanged. Internal engineering audit (not independent external replication).

---

## P0.1 — Remediation of `M1_id_dropout_100` (`E1-PREFLIGHT-DROPOUT100-001`, `PRELIMINARY RESULT`)

In `AUDIT-002`, `M1_id_dropout_100` exhibited seen-source degradation (`dev` Brier `0.1034`, `KL = 0.1564`) because `source_id_dropout = 1.0` zeroed source indices during training while still populating `source_to_idx` and looking up untrained embedding rows `1..32` during seen-source evaluation.

**Fix (`src/epistemic/predictors/neural.py`):** When `source_id_dropout >= 1.0`, `TorchEpistemicPredictor` enforces `_disable_source_id = True` during both `fit()` and `predict_proba()`: `source_to_idx` remains empty (`{}`), no source-embedding table is constructed for `M1_id_dropout`/`M1_flat_concat`, `src_idx` is unconditionally zeroed in `_forward_batch`, and `information_regime` is set to `"claims_and_history_identity_disabled"`.

| Variant | `dev` Seen Brier | `dev` Seen KL(`O2`) | `dev_unseen` Brier | `dev_rel_shift_recent_m8` Brier | Max Diff vs. `M1_history_only` | Max Diff Under ID Swap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `M1_id_dropout_100` *(preserved `AUDIT-002` anomaly)* | 0.1034 ± 0.0175 | 0.1564 | 0.0834 ± 0.0005 | 0.0993 ± 0.0381 | — | — |
| `M1_id_dropout_100_fixed` *(P0.1 replay, 5 seeds)* | **0.0547** ± 0.0003 | **0.0056** | **0.0823** ± 0.0004 | **0.0305** ± 0.0016 | **`0.00e+00`** | **`0.00e+00`** |
| `M1_history_only` *(control, 5 seeds)* | 0.0547 ± 0.0003 | 0.0056 | 0.0823 ± 0.0004 | 0.0305 ± 0.0016 | `0.00e+00` | `0.00e+00` |

Regression coverage in `tests/test_preflight_p0.py` verifies zero untrained-embedding influence, bit-exact invariance to source-ID mutations, and train/eval information-access agreement. The previous anomalous result remains preserved untouched in `results/E1-SOURCE-DROPOUT-003/summary.json`.

---

## P0.2 — Reference Hierarchy & Hidden-Provenance Leakage Audit (`VERIFIED RESULT`)

1. **Six-Role Reference Taxonomy (`src/epistemic/oracle/references.py::REFERENCE_TAXONOMY`):**
   - `O1_privileged`: Privileged true-parameter upper bound.
   - `O2_single_world`: Exact observable-information posterior **only when provenance is 100% observed** (or worlds are independent).
   - `O2_naive_unknown_singleton`: Explicit label for `o2_single_world_predict` under partial or hidden provenance—a **misspecified** naive-singleton reference, NOT an exact information-matched posterior.
   - `O3_cross_world`: Exact cross-world training-conditioned posterior.
   - `O4_latent_partition_exact`: Exact Bell-number latent-partition marginalization ($`n \le 7`$).
   - `B5_approx_partition_is`: Purely classical approximate Bayesian provenance marginalization (constrained CRP Monte Carlo).
   - `O2_stationary_under_drift`: Misspecified stationary Bayesian predictor under deployment reliability drift.
2. **Additional Hidden-Provenance Generation-Order Leak Remediated (`src/epistemic/worlds/generator.py`):**
   Auditing generation order revealed that pre-permutation assignment of `observed_cluster_ids` on hidden reports (`0..n-1` before random permutation) could allow sorting by `observed_cluster_ids` to reconstruct generation adjacency. Fixed by reassigning unknown-provenance `observed_cluster_ids` strictly in **post-permutation** slot order whenever `mask_hidden_provenance_source_ids=True` (preserving legacy `FOUNDATION-001` dataset hashes when `False`). Verified in `tests/test_preflight_p0.py::test_p02_hidden_provenance_zero_metadata_order_padding_leakage` alongside zero source-ID, position, and padding leakage checks.
3. **Legitimate Shared-History Evidence vs. Unintended Simulator Leakage:**
   When two unknown-provenance copies stem from the same latent source with reliability $q_j$, drawing independent fresh historical track records $`(k_{j,1}, m_{j,1}), (k_{j,2}, m_{j,2}) \sim \mathrm{Binomial}(m, q_j)`$ legitimately induces mild statistical similarity in observed accuracy rates (reflecting shared latent $q_j$), whereas duplicating the exact realized integer tuple $(k_j, m_j)$ verbatim across hidden copies is an unintended simulator artifact. Setting `mask_hidden_provenance_source_ids=True` eliminates exact integer-tuple leakage while retaining realistic independent history draws.

---

## P0.3 — Hybrid Transparency & Purely Classical Approximate Marginalization (`E2-PREFLIGHT-APPROX-IS-001`, `PRELIMINARY RESULT`)

1. **Explicit Disclosure on `B5_fallback_hybrid`:** Inspection of `experiments/e2_source_dependence/run_provenance_audit.py` confirmed that `AUDIT-002`'s `B5_fallback_hybrid` wrapped classical `B5` (3 params) with neural `M1_history_only` (8,833 params, `seed=0`). It is therefore a **hybrid classical–neural predictor**, NOT a purely classical baseline. Added `contains_neural_component` property across all predictors (`EpistemicPredictor`, `HybridFallbackClusterPredictor`, `TorchEpistemicPredictor`, `EnsembleEpistemicPredictor`), and confirmatory runs seed the hybrid across all $S = 10$ seeds alongside purely classical comparators.
2. **New Purely Classical Approximate Marginalization Baseline (`B5_approx_partition_is`):** Implemented `ApproxPartitionBayesPredictor` in `src/epistemic/predictors/classical.py` (4 scalar params, `contains_neural_component = False`), performing exact conditional Chinese Restaurant Process (CRP) Monte Carlo marginalization over constraint-consistent latent partitions for arbitrary world size $n$:

| Model (`contains_neural`) | Params | Small `vis_50` KL to `O4` | Small `vis_00` KL to `O4` | Large `vis_50` Brier / NLL (`N=1000`) | Large `vis_00` Brier / NLL (`N=1000`) | Large `vis_00` Inf. Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `O4_latent_partition_exact` (False) | 0 | 0.0000 | 0.0000 | Intractable ($`n > 7`$) | Intractable ($`n > 7`$) | — |
| `B5_classical_cluster` (False) | 3 | 0.0935 | 0.1964 | 0.1424 / 0.5224 | 0.1546 / 0.6076 | 5.07s |
| `B5_B6_pure_classical_fallback` (False) | 7 | 0.0461 | 0.0467 | 0.1406 / 0.4890 | 0.1453 / 0.4747 | 5.40s |
| `B5_approx_partition_is32` (False) | 4 | 0.0029 | 0.0038 | **0.1303** / **0.4110** | 0.1490 / 0.4625 | **1.56s** |
| **`B5_approx_partition_is128`** (False) | 4 | **0.0021** | **0.0015** | 0.1326 / 0.4155 | **0.1449** / **0.4519** | 3.97s |

*Key Preflight Finding:* Purely classical 4-parameter `B5_approx_partition_is128` tracks exact `O4_latent_partition_exact` to `0.0015–0.0021` nats (44×–131× closer than naive `B5`) and scales cleanly to large worlds (`N = 1,000`, `n ≤ 20`) in `1.56–3.97s` on CPU with only `0.39s` fitting time.

---

## P0.4 & P0.5 — Power, Event Counts, and Population-Nesting Summary (`PREFLIGHT-POWER-001`, `PRELIMINARY RESULT`)

Using strictly `AUDIT-002` development artifacts (zero locked data) for the planned confirmatory design (`N_train = 20,000`, `N_cal = 2,000`, `N_eval = 5,000` locked worlds per pool, `S = 10` seeds trained within each of `P = 3` independently sampled source pools = `15,000` locked worlds and `30` seed-pool fits per neural/hybrid model):

- **Expected High-Confidence Events Under `noisy_c080_k16` (`τ = 0.90`):**
  - Per pool (`N = 5,000`): `O2` ≈ `660` preds / `55` errors; `B5` ≈ `715` preds / `60` errors; `M2` ≈ `1,415` preds / `162.5` errors.
  - Pooled across 3 pools (`N = 15,000`): `B5` ≈ `2,145` preds / `180` errors; `M2` ≈ `4,245` preds / `487.5` errors.
- **Paired Risk-Difference Precision (H3, `M2` vs. `B5`):** Observed dev RD = `+0.0205` (`RR = 2.71×`). At `N = 5,000` per pool, expected paired 95% CI half-width is **`±0.0047`** (`±0.47 pp`; **`±0.0027`** pooled across 3 pools), giving `>99.9%` power against zero and `96.6%` (1 pool) / `>99.9%` (3 pools) power against the `+0.010` minimum meaningful RD at conservative Holm rank-1 `α = 0.01`.
- **H1 Power (`M1_id_dropout_50` vs. `00`):** Dev unseen KL diff `-0.4107` nats (`seed_sd = 0.2453`). With `S = 10` seeds/pool, power against the `-0.10` nats MME at Holm `α = 0.01` is **`92.3%`** in a single pool and **`>99.9%`** across 3 pools.
- **Finite Source-Pool Caveat:** With only `P = 3` independent source populations, cross-population generalizability is characterized via per-pool reporting and cross-pool consistency (all 3 pools checked individually + pooled stratified summary); world × seed bootstrapping captures evaluation-world and training-seed uncertainty conditional on the sampled pools, NOT asymptotic population-level normal CIs across infinitely many source pools.
