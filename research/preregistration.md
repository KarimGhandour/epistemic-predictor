# Confirmatory Experiment Preregistration v3.0 — `EPISTEMIC-CONFIRMATORY-003` (FROZEN — Awaiting Locked Release)

> **Protocol Status:** `FROZEN v3.0 / LOCKED SPLITS UNACCESSED`.  
> **Frozen Implementation Commit:** `cb6809115d5904c7b685106c51d4bc5dda228f38` (branch `research/epistemic-confirmatory-003`, derived from accepted tag `audit-002` = `00780daa563f3b8f97064abc2627477ffc9a715f`).  
> **Any post-freeze deviation** must be logged as an explicit versioned amendment; locked confirmatory datasets (`test_id_locked`, `test_ood_locked`, pools 0–2) have **not** been generated or accessed.

---

## 1. Frozen Artifact Cryptographic Manifest (SHA-256)

| Frozen Artifact | SHA-256 |
| :--- | :--- |
| `configs/confirmatory_v3.yaml` | `e8e7eca6959cdbbf12065d9ff284cb7e56d5b014e3b2b171347f94db975104fc` |
| `experiments/confirmatory/run_confirmatory_v3.py` | `18de3fd38d233f184e3a8d7df22af9cfcd2a66d147ce6cc695e219a4dc195cc9` |
| `experiments/confirmatory/analyze_confirmatory_v3.py` | `1977500a7ff59bda37b4e9e19ca89a0f9c9d8a8a950d14fc657fa3c358317480` |
| `notebooks/epistemic_colab_gpu_runner.ipynb` | `89e0b2f56847ef94bf61c44956af9e7bee89eb41bdc50b9b394612d86a82ea8a` |

---

## 2. Final Primary Hypothesis Ledger (One Row Per Inferential Test)

Multiplicity control uses **Holm–Bonferroni** step-down FWER control at $`\alpha = 0.05`$ over the exact **5 primary superiority tests** (`P1`, `P3`, `P4`, `P5`, `P6`). Test `P2` is an explicit **co-primary noninferiority intersection-union gate** for `H1` (`H1` is confirmed if and only if **both** `P1` passes Holm-adjusted superiority AND `P2` passes noninferiority within `+0.005` Brier, which preserves family-wise Type-I error without inflating multiplicity).

| Test ID | Hyp | Comparator (`A` vs. `B`) | Condition (Split) | Primary Endpoint | Direction & Estimand | MME / NI Margin | Statistical Test & CI Method | Multiplicity | Decision Rule |
| :---: | :---: | :--- | :--- | :--- | :--- | :---: | :--- | :---: | :--- |
| **P1** | H1 | `M1_id_dropout_50` vs. `M1_id_dropout_00` | `e1_test_ood_unseen` | $`D_{\mathrm{KL}}(\mathrm{O2} \Vert p_\theta)`$ | `A - B < 0` (mean paired diff, nats) | MME $`\le -0.10`$ nats | Pool-stratified crossed world $\times$ seed bootstrap (2,000 resamples) | Holm family (1/5) | Pass iff Holm $`p_{\mathrm{adj}} < 0.05`$ AND upper 95% CI $`< -0.10`$ |
| **P2** | H1 | `M1_id_dropout_50` vs. `M1_id_dropout_00` | `e1_test_id_seen` | Brier score | Noninferior: `A - B < +0.005` | NI margin `+0.005` | Pool-stratified crossed world $\times$ seed bootstrap 95% CI | Co-primary IU gate for H1 | Pass iff upper 95% CI $`< +0.005`$ (required alongside P1 for H1) |
| **P3** | H2 | `M2_mixed_provenance` vs. `M2_cluster_aware` | `e2_test_ood_hidden00` | NLL ($`\epsilon = 10^{-7}`$) | `A - B < 0` (mean paired NLL diff) | MME $`\le -0.05`$ nats | Pool-stratified crossed world $\times$ seed bootstrap (2,000 resamples) | Holm family (2/5) | Pass iff Holm $`p_{\mathrm{adj}} < 0.05`$ AND upper 95% CI $`< -0.05`$ |
| **P4** | H2 | `M2_mixed_provenance` vs. `B5_classical_cluster_bayes` | `e2_test_ood_hidden00` | NLL ($`\epsilon = 10^{-7}`$) | `A - B < 0` (mean paired NLL diff) | MME $`\le -0.03`$ nats | Pool-stratified crossed world $\times$ seed bootstrap (2,000 resamples) | Holm family (3/5) | Pass iff Holm $`p_{\mathrm{adj}} < 0.05`$ AND upper 95% CI $`< -0.03`$ |
| **P5** | H2 | `M2_mixed_provenance` vs. `B5_M1_fallback_hybrid` | `e2_test_ood_partial50` | NLL ($`\epsilon = 10^{-7}`$) | Superiority (`< -0.01`) vs. Null (`< +0.005`) | MME `-0.01` / NI `+0.005` | Pool-stratified crossed world $\times$ seed bootstrap (2,000 resamples) | Holm family (4/5) | Superior iff Holm $`p_{\mathrm{adj}} < 0.05`$ & upper CI $`< -0.01`$; else report explicit NULL / INFERIOR |
| **P6** | H3 | `M2_cluster_aware` vs. `B5_classical_cluster_bayes` | `e2_test_ood_noisy_c080_k16` | Unconditional HC error rate $`e_{0.90} / N`$ | `A - B > 0` (paired RD at $`\tau = 0.90`$) | MME $`\ge +0.010`$ (+1 pp) | Paired crossed world $\times$ seed bootstrap + per-seed exact McNemar | Holm family (5/5) | Effect persists at $`N_{\mathrm{train}}=20\text{k}`$ iff Holm $`p_{\mathrm{adj}} < 0.05`$ & lower CI `> +0.010`; else report mitigation-by-scale honestly |

### Explicit Null / Failure Criteria (Zero Post-Hoc Spin)
- **H1 Failure:** If `P1` fails to achieve $`< -0.10`$ nats OR `P2` degrades seen-source Brier by $`\ge +0.005`$, report H1 as `NOT_CONFIRMED`.
- **H2 Null-Fallback Gate (`P5`):** Large improvements over brittle `M2_cluster_aware` (`P3`) and naive-singleton `B5` (`P4`) are **insufficient** to claim a novel neural advantage if hybrid fallback `B5_M1_fallback_hybrid` (seeded across all 10 seeds, explicitly labeled `contains_neural_component=True`) or purely classical `B5_approx_partition_is128` (`S2`/`S3`) matches `M2_mixed_provenance`. If `P5` does not reach superiority, classify explicitly as `NULL_RESULT_MATCHES_FALLBACK_NO_SUPERIORITY` and restrict the contribution claim accordingly.
- **H3 Scale-Dependence Disclosure (`P6`):** Do **not** infer significance from non-overlapping marginal Wilson CIs alone; paired world-level RD and exact McNemar tests are mandatory. If scaling training from 3,000 to 20,000 worlds eliminates the unconditional tail-error gap (`RD <= 0.010`), report this transparently as evidence that the failure was finite-sample rather than asymptotic—never frame disappearing failures as unsuccessful experiments.

---

## 3. Secondary Prespecified & Exploratory Analyses (Unadjusted, Explicitly Labeled)

| Test ID | Scope | Comparison (`A` vs. `B`) | Split | Endpoint | Status |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **S1** | H3 Mitigation | `M2_temp_scaled` (fitted strictly on held-out `cal_dep`) vs. `M2_cluster_aware` | `e2_test_ood_noisy_c080_k16` | $`e_{0.90} / N`$ & NLL | Secondary Prespecified |
| **S2** | H2 Classical Approx | `M2_mixed_provenance` vs. `B5_approx_partition_is128` (4 params, purely classical) | `e2_test_ood_hidden00` | NLL & Brier | Secondary Prespecified |
| **S3** | H2 Classical Approx | `M2_mixed_provenance` vs. `B5_approx_partition_is128` (4 params, purely classical) | `e2_test_ood_partial50` | NLL & Brier | Secondary Prespecified |
| **S4** | H2 History-Only | `M2_mixed_provenance` vs. `M1_history_only` | `e2_test_ood_hidden00` | NLL & Brier | Secondary Prespecified |

Additional **Exploratory** evaluations archived per pool: silent reliability shift (`e1_test_shift_silent`), observable recent reliability shift (`e1_test_shift_recent_m8`, stale source-ID override in `M1_id_history_gated`), exact-copy duplication invariance (`e2_test_ood_exact_c100_k16`), misattributed provenance (`e2_test_ood_misattr20`), informative MNAR missingness (`e2_test_ood_mnar`), multi-threshold tail metrics across $`\tau \in \{0.70, 0.80, 0.90, 0.95, 0.99\}`$, matched-coverage selective risks $`R(c)`$ for $`c \in \{0.20, 0.40, 0.60, 0.80\}`$, and small-world exact vs. classical CRP-IS vs. single neural vs. ensemble computational cost tables (`small_vis100`, `small_vis50`, `small_vis00` recording KL, excess Brier, fit/inference runtime, candidate partitions evaluated, parameter count, ensemble size, and peak memory). Single-model and ensemble predictions are always archived and reported separately.

---

## 4. Nesting, Crossing, Population Design & Power Assessment (`PREFLIGHT-POWER-001`)

### Exact Experimental Nesting & Crossing Structure
- **Three Independent Source Populations (`P = 3`):** Pools `0, 1, 2` sampled with brand-new unused seeds (`910001`, `920001`, `930001`), each containing 32 disjoint seen sources and 32 disjoint unseen sources drawn from $`\mathrm{Beta}(2.0, 1.5)`$.
- **Within-Pool Crossing (`S = 10` Seeds × `N = 5,000` Shared Worlds):** Within each pool $p$, all neural and hybrid models are trained independently across $S = 10$ random seeds (`0..9`, yielding `30` total seed-pool fits per model) on $`N_{\mathrm{train}} = 20,000`$ worlds (with a strictly separate $`N_{\mathrm{cal}} = 2,000`$ calibration split for temperature scaling), and every comparator is evaluated on the **exact same 5,000 locked evaluation worlds** per condition (`15,000` locked worlds total across 3 pools).
- **Reporting & Finite-Pool Caveat:** Analysis reports (i) per-source-population estimates and CIs, (ii) within-population training-seed SD, (iii) evaluation-world sampling uncertainty, and (iv) cross-population consistency across all 3 pools. Because $P = 3$, world $\times$ seed bootstrapping quantifies evaluation-world and training-seed uncertainty conditional on the 3 sampled pools and does **not** establish asymptotic population-level normal CIs across infinite source pools.

### Development-Based Power & Precision Summary (Zero Locked Data Used)
From `results/PREFLIGHT-POWER-001/summary.json`:
- **Expected High-Confidence Events (`noisy_c080_k16`, $`\tau = 0.90`$):** Per pool (`N = 5,000`): `O2` ≈ `660` preds / `55` errors, `B5` ≈ `715` / `60`, `M2` ≈ `1,415` / `162.5`. Across 3 pools (`N = 15,000`): `B5` ≈ `2,145` / `180`, `M2` ≈ `4,245` / `487.5`.
- **Precision & Power (Conservative Holm Rank-1 $`\alpha = 0.01`$):**
  - `P1` (`H1` unseen KL, MME `-0.10` nats): `92.3%` power in 1 pool, **`>99.9%`** across 3 pools.
  - `P2` (`H1` seen Brier NI `+0.005`), `P3`, `P4`: **`>99.9%`** power.
  - `P5` (`H2` vs. fallback hybrid): paired 95% CI half-width **`±0.0051` nats/pool** (`±0.0029` pooled), enabling crisp resolution of superiority vs. null.
  - `P6` (`H3` paired unconditional HCER RD, MME `+0.010`): paired 95% CI half-width **`±0.0047`** (`±0.47 pp`/pool) and **`±0.0027`** (`±0.27 pp` pooled), giving **`96.6%`** (1 pool) / **`>99.9%`** (3 pools) power if the development effect (`+0.0205`) persists at $`N_{\mathrm{train}} = 20,000`$.

---

## 5. Locked-Data Generation, Dual-Factor Release Gate & Artifact Retention

1. **Unused Locked Seeds:** `pool_seeds = [910001, 920001, 930001]`, `world_id_base_offset = 1000000` (disjoint from all `FOUNDATION-001` and `AUDIT-002` seeds `2026`, `3030`, `4040`, `5050`, and dev-smoke `77001`).
2. **Dual-Factor Release Gate:** `experiments/confirmatory/run_confirmatory_v3.py` defaults to `--mode dev-smoke`. Executing `--mode locked-confirmatory` raises `PermissionError` unless **both** `--release-locked-confirmatory` AND `EPISTEMIC_LOCKED_RELEASE_TOKEN=AUTHORIZE_LOCKED_CONFIRMATORY_V3` are explicitly supplied after Principal Investigator authorization.
3. **Retention & Automated Analysis:** Each pool saves `pool_{p}/predictions.npz` (with stable `world_id`, `y_true`, all reference posteriors, and per-seed prediction arrays) and `pool_{p}/pool_metadata.json` (dataset SHA-256 manifests, model costs, fitted temperatures). Running `experiments/confirmatory/analyze_confirmatory_v3.py --run-dir results/CONFIRMATORY-003-LOCKED` produces the immutable `confirmatory_analysis_report.json` and `confirmatory_decision_summary.md` automatically with zero manual metric selection.
