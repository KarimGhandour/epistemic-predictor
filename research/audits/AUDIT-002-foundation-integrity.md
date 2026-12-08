# AUDIT-002 — Foundation Recovery, Clean Reproduction, and Information Leakage Audit

> **Audit Scope & Role Disclaimer:** This is an **internal methodological audit** performed under `EPISTEMIC-AUDIT-002` on branch `research/epistemic-audit-002` relative to the immutable `FOUNDATION-001` reference commit `01260aa5e9e045763d73a46fd2ec06a4fd7a225e` (tagged `foundation-001`). It is **not** an independent external peer review.

---

## 1. Repository Integrity and Artifact Preservation (`VERIFIED RESULT`)

| Check | Verified Finding |
| :--- | :--- |
| **Foundation Reference Commit** | `01260aa5e9e045763d73a46fd2ec06a4fd7a225e` (`main`) |
| **Local vs. Remote HEAD** | Exact match prior to branching (`01260aa5e9e045763d73a46fd2ec06a4fd7a225e`, working tree clean) |
| **Immutable Tag Created & Pushed** | `foundation-001` → `01260aa5e9e045763d73a46fd2ec06a4fd7a225e` |
| **Audit Branch** | `research/epistemic-audit-002` (branched from `foundation-001`; zero history rewrites) |
| **Repository Visibility** | `PRIVATE` (`https://github.com/KarimGhandour/epistemic-predictor`) |
| **Foundation CI Status** | GitHub Actions `CPU CI` run `48036570854` — `completed / success` (47s) |
| **Preserved Artifact SHA-256 Manifest** | 62 files hashed in `results/AUDIT-002-REPLAY-001/foundation_manifest_sha256.json` |
| **Preserved `FOUNDATION-001` Directories** | `results/E0-ORACLE-001`, `E1-PILOT-001`, `E1-PILOT-002`, `E2-PILOT-001`, `E2-PILOT-002` untouched |

---

## 2. Clean Isolated Reproduction (`AUDIT-002-REPLAY-001`, `VERIFIED RESULT`)

From a fresh isolated clone at commit `01260aa5e9e045763d73a46fd2ec06a4fd7a225e` with `results/` and `figures/` deleted before running `make reproduce-cpu`:

- Every documented Makefile target (`sync`, `lint`, `test`, `smoke`, `reproduce-cpu`) exists and executes cleanly.
- `uv sync --frozen` installed 30 locked packages (`Python 3.12.16`, `torch 2.15.0+cpu`, `numpy 2.5.5`, `scipy 1.18.1`, `pandas 3.1.2`, `matplotlib 3.11.2`, `pyyaml 6.0.4`, `pytest 9.2.0`, `ruff 0.17.6`).
- `make lint`: 0 warnings. `make test`: 22/22 passed (39.7s). `make smoke`: passed (23.2s total).

| Experiment | Dataset SHA-256 Match | Summary Numeric Diffs | Max Abs Diff (`summary.json`) | Max Abs Diff (`per_seed.csv`) | Original Runtime | Replay Runtime |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `E0-ORACLE-001` | Exact match | 0 | `0.0` | N/A | 63.39s | 61.54s |
| `E1-PILOT-002` | Exact match | 0 | `0.0` | `0.0` | 228.59s | 225.76s |
| `E2-PILOT-002` | Exact match | 0 | `0.0` | `0.0` | 254.67s | 266.76s |

**Reproducibility Distinction & Tolerance Note:** On the identical x86_64 Linux CPU hardware and locked wheel set, all numerical metrics (Brier, NLL, KL, ECE, calibration slope, AURC, HCER, duplication sensitivity $D_k$, and every per-seed row) reproduced to **exact `0.0` absolute difference** (machine precision; acceptable cross-platform floating-point tolerance for CPU/GPU comparisons is $10^{-5}$ for PyTorch neural models and $10^{-12}$ for exact NumPy/SciPy oracles). Runtime metadata and PNG metadata chunks vary as expected.

**Identified Artifact Gap (V7):** `FOUNDATION-001` saved `summary.json` and `per_seed.csv` but did not save raw per-world prediction `.npz` arrays, requiring model replay for independent metric recomputation. All `AUDIT-002` runners now persist per-world prediction arrays alongside JSON summaries.

---

## 3. Line-by-Line Information Leakage & Structural Integrity Audit

Every file across `src/epistemic/worlds/`, `src/epistemic/oracle/`, `src/epistemic/predictors/`, `src/epistemic/evaluation/`, and `experiments/` was audited against nine leakage vectors:

| Vector | Status in `FOUNDATION-001` | Audit Finding & Remediation in `AUDIT-002` |
| :--- | :---: | :--- |
| 1. Privileged parameter access by learned predictors | **PASS** | `EpistemicPredictor` accepts only `ObservableBatch`; `PrivilegedBatch` is structurally isolated. |
| 2. Train / dev world contamination | **PASS** | Independent `SeedSequence` salts and disjoint `world_id_offset` ranges across all splits. |
| 3. History-to-outcome overlap | **PASS** | `k_hist = rng.binomial(m_hist, hist_r)` depends only on `hist_r`, never on target $Y_w$ or current claim $S_w$. |
| 4. World-label leakage in source IDs / ordering | **PASS (with V2 caveat)** | Independent and dependent splits shuffle active reports independently of $Y_w$; however, `generate_duplication_stress_suite` placed cluster 0 in slots `0..k-1` without permuting (harmless for permutation-invariant models, vulnerable for flat/positional models — fixed via `permute_reports=True`). |
| 5. Target leakage in normalization / features | **PASS** | `_build_event_tensors` uses fixed constants (`(k+1)/(m+2)`, `log1p(m)/log1p(50)`, `k/25`). |
| 6. Preprocessing fitted on evaluation splits | **PASS** | Zero evaluation-split fitting; vocabulary (`source_to_idx`) built strictly from `train_obs`. |
| 7. Accidental eval-time model updates | **PASS** | `TorchEpistemicPredictor.predict_proba` runs under `@torch.no_grad()` and `model.eval()`. |
| 8. Unknown source IDs handling | **PASS** | Unknown IDs map cleanly to UNK index `0` in PyTorch models and learned mean rates in `DawidSkenePredictor`. |
| 9. Locked confirmatory data access | **PASS** | Zero locked confirmatory splits (`test_id_locked`, `test_ood_locked`) generated or accessed. |

### Material Vulnerabilities & Methodological Confounders Uncovered (Fixed with Regression Tests)

1. **Vulnerability V1 — Hidden/Partial Provenance Cluster Leakage via `source_ids` and Shared `(k_j, m_j)` (`generator.py:238-263`, `exact.py:376-385`):**
   - *Mechanism:* In `FOUNDATION-001`'s dependent generator, reports with `provenance_visibility="hidden"` or `"partial"` retained the identical cluster-origin `orig_sid` and identical `(k_j, m_j)` pair.
   - *Impact:* While `E2-PILOT-002`'s neural models (`M1_history_only`, `M2_*`) ignored `source_ids` and could not directly exploit pairwise `(k_j, m_j)` equality, **`O1_info_matched` (`exact.py:379`) routed hidden-provenance worlds into `exact_posterior_beta_marginalized_single`, which grouped reports by `orig_sid`!** This partially leaked true hidden cluster membership into `O1_info_matched` on `dev_hidden_prov` (explaining why `O1_info_matched` had NLL `0.5611` vs. `B4_indep_bayes` `0.6329`), and any pairwise Set Attention model could also exploit exact `(k_j, m_j)` equality!
   - *Remediation:* Added `mask_hidden_provenance_source_ids=True` (sets `source_id = -1` and draws independent history noise for masked copies), hardened `_build_event_tensors` to force unique dense cluster IDs whenever `provenance_known == False`, and created `o2_single_world_predict(..., respect_provenance_known=True)`. Verified in `tests/test_audit_002.py::test_hidden_provenance_anti_leakage_and_o2_isolation`.
2. **Vulnerability V2 — Unpermuted Slot Order in `generate_duplication_stress_suite` (`generator.py:397-424`):**
   - *Remediation:* Added `permute_reports=True` option (enabled for all `AUDIT-002` suites while preserving `FOUNDATION-001` legacy hashes when `False`). Regression-tested in `tests/test_audit_002.py`.
3. **Vulnerability V3 — Origin-Always-Kept Coverage Inflation in Partial Provenance (`generator.py:255`):**
   - *Mechanism:* `if ell == 0 or rng.random() < keep_prob:` inflated actual observed provenance far above `keep_prob` (e.g., `keep_prob = 0.50` gave ~75% observed on size-2 clusters).
   - *Remediation:* Added exact `provenance_masking_mode="mcar"` and informative `mnar_large_clusters` masking modes.
4. **Methodological Distinction V4 — Fresh Per-World Histories vs. Fixed Source Track Records:**
   - *Finding:* In `generator.py:174-175`, each world draws a fresh independent `(k, m) ~ Binomial(m, r_s)`. Across 3,000 training worlds with 32 sources, each source appears ~750 times—this is **legitimate cross-world statistical learning** (not target leakage), but it must be distinguished from a single fixed per-source track record (`persistent_fixed`), where summing histories across training worlds would constitute severe double counting. Addressed formally in `research/audits/AUDIT-002-information-matching.md` and `audit_history_double_counting`.
5. **Evaluation Reporting Gap V5 — Missing Tail Denominators in Pilot Summaries:**
   - *Finding:* `E1-PILOT-002` and `E2-PILOT-002` aggregated `hcer_090` without retaining `hc_count` and `hc_errors` denominators in the top-level summary tables. Repaired in `tail_risk_audit` (`src/epistemic/evaluation/metrics.py`).
