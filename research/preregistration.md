# Confirmatory Experiment Preregistration v3.1 — `EPISTEMIC-LOCKED-EVALUATION-004` (FINAL PRE-RELEASE FREEZE)

> **Protocol Status:** `FROZEN v3.1 / PRE-RELEASE AMENDED (R1–R4) / LOCKED SPLITS UNACCESSED AT FREEZE TIME`.  
> **Recoverable Prior v3.0 Freeze Tag:** `confirmatory-v3-freeze-pre-v4` → `1b4224ecd721ce7e6428addde04182ad45b705a3` (`configs/confirmatory_v3.yaml` SHA-256 `e8e7eca6959cdbbf12065d9ff284cb7e56d5b014e3b2b171347f94db975104fc`, `research/preregistration.md` SHA-256 `1c2f74e039f1440f759a295a2dec64b8ac221fb4a76c260540d93ca24f6cd433`).  
> **Final Pre-Release Implementation Commit:** `358e46f35007ac522df3f9e5f5d4132a90723270` (branch `research/epistemic-confirmatory-003`, derived from accepted tag `audit-002` = `00780daa563f3b8f97064abc2627477ffc9a715f`).  
> **Release Tag:** `confirmatory-v3-release` (tagged on the documentation freeze commit immediately following `358e46f35007ac522df3f9e5f5d4132a90723270`, strictly prior to generating or inspecting any locked outcomes).

---

## 1. Frozen Pre-Release Cryptographic Manifest (SHA-256)

| Frozen Artifact | SHA-256 |
| :--- | :--- |
| `configs/confirmatory_v3.yaml` | `ca4a0fff7b874c9c3e720bed9573ee13c6054c387a965efd034bd8f0f0661e3f` |
| `experiments/confirmatory/run_confirmatory_v3.py` | `d879b48a7a3b783e6ce863dc57764f95ecf4729dfc528f8ed2374f64bf2109f1` |
| `experiments/confirmatory/analyze_confirmatory_v3.py` | `c6ac5d7ef115d9b5d65d11e382f599b47b9c4a72ac324727c443e310e003b685` |
| `notebooks/epistemic_colab_gpu_runner.ipynb` | `13ef85977ed994f4fe61f8f54b3d6db5739c489413a7a074f40babe53258e9d7` |
| `src/epistemic/predictors/neural.py` | `9b16bbc1ed3bbca59c16a82df080505330ef3ca02b6a4b2d4e4a559623d145bf` |
| `src/epistemic/predictors/classical.py` | `921bae93c085eedde292a4a7298cdee1b769f84665c5b61ac2f67cb6d04ac08a` |

---

## 2. Pre-Release Amendments v3.0 → v3.1 (R1–R4, Executed Strictly Prior to Locked Access)

1. **R1 (P5 Four-Way Decision Semantics):** Replaced the v3.0 three-way fallback rule (which conflated inconclusive non-superiority with parity or inferiority) with an exact four-way decision under Holm–Bonferroni FWER control (`SUPERIORITY_ESTABLISHED` for $\Delta < -0.01$, `NONINFERIORITY_ESTABLISHED` for $\Delta < +0.005$, `INFERIORITY_ESTABLISHED` for $\Delta > +0.005$, and `INCONCLUSIVE`). Noninferiority and inferiority each require rejection of their own null hypotheses; the term "equivalence" is never used without a prespecified two-sided equivalence test.
2. **R2 (P6 Three-Way Tail-Risk Semantics):** Replaced v3.0's scale-mitigation phrasing with three strictly calibrated states at $N_{\mathrm{train}} = 20,000$: `MEANINGFUL_EXCESS_TAIL_RISK_ESTABLISHED` ($\Delta > +0.010$), `MEANINGFUL_EXCESS_TAIL_RISK_RULED_OUT` ($\Delta < +0.010$), and `INCONCLUSIVE`. Ruling out excess risk at `20k` states strictly what the `20k` experiment establishes and makes **no** causal claim of training-scale mitigation without a controlled multi-size comparison.
3. **R3 (Unknown-Source Embedding Audit & Principal H1 Amendment — `results/PREFLIGHT-R3-R4-001/summary.json`):** Development audit (`N_train = 3,000`, 5 seeds, dev only) confirmed that `nn.Embedding(..., padding_idx=0)` leaves row `0` identically zero with zero training gradients, accounting for ~25% of `M1_id_dropout_00`'s unseen-source KL error (`0.3094 -> 0.2335` nats) and doubling seed SD (`0.1563 -> 0.0778`). Implementing exact seen-embedding mixture marginalization (`unknown_source_fallback="marginalize_seen_embeddings"`) eliminates the untrained-`UNK` vector while leaving a **22× unseen KL gap** vs. `M1_id_dropout_50` (`0.2335` vs. `0.0105` nats; seen-source predictions remain bit-identical). Accordingly, **`P1`** is amended to compare `M1_id_dropout_50` against **`M1_id_dropout_00_marg_unk`** (ensuring `P1` does not reward `M1_id_dropout_50` for an avoidable implementation defect), while the original v3.0 comparator (`M1_id_dropout_00`, zero-`UNK`) is retained transparently as **`S5_R3_orig_zero_unk`** alongside **`S6_R3_mean_unk`** (`mean_embedding` fallback).
4. **R4 (CRP-IS Verification, 8-Test Holm Family & Analyzer Hardening — `results/PREFLIGHT-R3-R4-001/summary.json`):** Verified exact conditional CRP proposal parity (`0` constraint violations, `max_abs_err = 0.00264`, `TV = 0.00572` over `50,000` draws), exact $O(M^{-1})$ KL and $O(M^{-1/2})$ MC-SD convergence across $M \in \{32, 128, 512\}$ against `O4_latent_partition_exact` (`ESS ≈ 64%` on small worlds, `ESS mean = 42.0` on large `vis_00` worlds at `M = 128`), added native `last_ess` tracking + exact-copy zero-likelihood collapse guard, and **retained the frozen `M = 128` confirmatory budget unchanged**. Upgraded `analyze_confirmatory_v3.py` to exact Hall–Wilson null-centered bootstrap p-values across an **8-test Holm–Bonferroni FWER family** (`P1`, `P3`, `P4`, `P5_sup`, `P5_ni`, `P5_inf`, `P6_excess`, `P6_ruled_out`) plus `P2` IU gate, explicitly separating unadjusted marginal 95% CIs from conservative simultaneous Bonferroni CIs (`99.375%`), and blocking `NaN`/incomplete runs from silently emitting confirmed verdicts.

---

## 3. Final Primary Hypothesis Ledger (v3.1 — One Row Per Primary Comparison)

Multiplicity control uses **Holm–Bonferroni** step-down FWER control at $\alpha = 0.05$ over the exact **8 primary one-sided tests** (`P1`, `P3`, `P4`, `P5_sup`, `P5_ni`, `P5_inf`, `P6_excess`, `P6_ruled_out`). Test `P2` is a **co-primary intersection-union noninferiority gate** for `H1` (`H1` is confirmed iff **both** `P1` passes Holm-adjusted superiority AND `P2` passes one-sided noninferiority at $\alpha = 0.025$, which preserves strong FWER $\le 0.05$ without alpha inflation). Reported 95% CIs are explicitly labeled as **unadjusted marginal** intervals alongside conservative simultaneous Bonferroni CIs.

| Test ID | Hyp | Comparator (`A` vs. `B`) | Locked Condition | Primary Endpoint | Estimand & Margins | Holm Family Slot(s) | Calibrated Decision Rule |
| :---: | :---: | :--- | :--- | :--- | :--- | :---: | :--- |
| **P1** | H1 | `M1_id_dropout_50` vs. `M1_id_dropout_00_marg_unk` | `e1_test_ood_unseen` | $D_{\mathrm{KL}}(\mathrm{O2} \Vert p_\theta)$ | `A - B < -0.10` nats | `P1` (1/8) | `SUPERIORITY_ESTABLISHED` iff Holm $p < 0.05$ & $\hat{\Delta} < -0.10$ |
| **P2** | H1 | `M1_id_dropout_50` vs. `M1_id_dropout_00_marg_unk` | `e1_test_id_seen` | Brier score | Noninferior: `A - B < +0.005` | Co-primary IU gate | `NONINFERIORITY_ESTABLISHED` iff one-sided $p_{\mathrm{NI}} < 0.025$ & unadj 95% CI upper `< +0.005` |
| **P3** | H2 | `M2_mixed_provenance` vs. `M2_cluster_aware` | `e2_test_ood_hidden00` | NLL ($\epsilon = 10^{-7}$) | `A - B < -0.05` nats | `P3` (2/8) | `SUPERIORITY_ESTABLISHED` iff Holm $p < 0.05$ & $\hat{\Delta} < -0.05$ |
| **P4** | H2 | `M2_mixed_provenance` vs. `B5_classical_cluster_bayes` | `e2_test_ood_hidden00` | NLL ($\epsilon = 10^{-7}$) | `A - B < -0.03` nats | `P4` (3/8) | `SUPERIORITY_ESTABLISHED` iff Holm $p < 0.05$ & $\hat{\Delta} < -0.03$ |
| **P5** | H2 | `M2_mixed_provenance` vs. `B5_M1_fallback_hybrid` | `e2_test_ood_partial50` | NLL ($\epsilon = 10^{-7}$) | Sup `< -0.01`, NI `< +0.005`, Inf `> +0.005` | `P5_sup`, `P5_ni`, `P5_inf` (4–6/8) | Four-way: `SUPERIORITY_ESTABLISHED`, `NONINFERIORITY_ESTABLISHED`, `INFERIORITY_ESTABLISHED`, or `INCONCLUSIVE` |
| **P6** | H3 | `M2_cluster_aware` vs. `B5_classical_cluster_bayes` | `e2_test_ood_noisy_c080_k16` | Uncond. HC error $e_{0.90}/N$ | Excess `> +0.010`, Ruled-out `< +0.010` | `P6_excess`, `P6_ruled_out` (7–8/8) | Three-way at `20k`: `MEANINGFUL_EXCESS_TAIL_RISK_ESTABLISHED`, `MEANINGFUL_EXCESS_TAIL_RISK_RULED_OUT`, or `INCONCLUSIVE` |

---

## 4. Secondary Prespecified & Exploratory Analyses (Unadjusted, Explicitly Labeled)

| Test ID | Scope | Comparison (`A` vs. `B`) | Split | Endpoint | Status |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **S1** | H3 Mitigation | `M2_temp_scaled` (fitted strictly on held-out `cal_dep`) vs. `M2_cluster_aware` | `e2_test_ood_noisy_c080_k16` | $e_{0.90}/N$ & NLL | Secondary Prespecified |
| **S2** | H2 Classical Approx | `M2_mixed_provenance` vs. `B5_approx_partition_is128` (4 params, purely classical) | `e2_test_ood_hidden00` | NLL & Brier | Secondary Prespecified |
| **S3** | H2 Classical Approx | `M2_mixed_provenance` vs. `B5_approx_partition_is128` (4 params, purely classical) | `e2_test_ood_partial50` | NLL & Brier | Secondary Prespecified |
| **S4** | H2 History-Only | `M2_mixed_provenance` vs. `M1_history_only` | `e2_test_ood_hidden00` | NLL & Brier | Secondary Prespecified |
| **S5_R3_orig_zero_unk** | H1 v3.0 Comparator | `M1_id_dropout_50` vs. `M1_id_dropout_00` (original zero-`UNK`) | `e1_test_ood_unseen` | $D_{\mathrm{KL}}(\mathrm{O2} \Vert p_\theta)$ | Secondary Prespecified (R3 Bridge) |
| **S6_R3_mean_unk** | H1 Mean-Emb Fallback | `M1_id_dropout_50` vs. `M1_id_dropout_00_mean_unk` | `e1_test_ood_unseen` | $D_{\mathrm{KL}}(\mathrm{O2} \Vert p_\theta)$ | Secondary Prespecified (R3 Diagnostic) |

---

## 5. Locked-Data Design, Nesting, Dual-Factor Gate & Preservation

- **Three Independent Source Populations (`P = 3`):** Unused seeds `[910001, 920001, 930001]`, `world_id_base_offset = 1,000,000`, `stride = 200,000`; `32` seen + `32` unseen sources/pool from $\mathrm{Beta}(2.0, 1.5)$.
- **Within-Pool Crossing (`S = 10` Seeds × `N_eval = 5,000` Shared Worlds):** `N_train = 20,000`, `N_cal = 2,000`, `N_eval = 5,000` per pool (`15,000` locked worlds total, `30` seed-pool fits/model). All comparators share identical evaluation worlds; world × seed Owen (2007) crossed bootstrap quantifies evaluation-world and training-seed uncertainty conditional on the 3 sampled pools (explicit finite-$P$ caveat preserved).
- **Dual-Factor Release Firewall:** Locked execution requires both `--release-locked-confirmatory` and `EPISTEMIC_LOCKED_RELEASE_TOKEN=AUTHORIZE_LOCKED_CONFIRMATORY_V3`.
- **Single-Model vs. Ensemble Separation & Frontier:** Single-seed and 5-seed ensemble predictions are archived and reported separately; small-world amortization break-even $N_{\mathrm{break\text{-}even}} = C_{\mathrm{train}} / (C_{\mathrm{classical}} - C_{\mathrm{neural}})$ is reported strictly when $C_{\mathrm{classical}} > C_{\mathrm{neural}}$ and comparable accuracy holds.
