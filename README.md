# Beyond Average Calibration: Epistemic Failure Modes in Approximate Bayesian Predictors

**Source shortcuts, uncertain provenance, and safety-critical tail risk under distribution shift**

> **Central Research Question:** When do finite neural approximations to Bayesian predictors exhibit disproportionate high-confidence errors under epistemic distribution shift, and can structured uncertainty over source reliability and evidence provenance mitigate those failures?

---

## 1. Independence & Epistemic Status Notice

This repository is an **independent AI safety research project** inspired by LawZero's published work on Scientist AI and conservative Bayesian oversight. It is **not** affiliated with, endorsed by, or conducted in collaboration with LawZero.

- **Verified infrastructure & exact oracles (`VERIFIED RESULT`):** Exact log-space Bayesian posteriors, Beta–Binomial marginalization, exact latent-partition enumeration ($n \le 7$), simulation-based calibration, and clean isolated foundation replay (`AUDIT-002-REPLAY-001`, exact `0.0` numerical diff).
- **Empirical experiments (`PRELIMINARY RESULT`):** All neural and classical empirical results reported below are evaluated strictly on **development splits** (`EPISTEMIC-FOUNDATION-001` and `EPISTEMIC-AUDIT-002`). Locked confirmatory test splits (`test_id_locked`, `test_ood_locked`) have **not** been generated or accessed.

---

## 2. Project Status

| Property | Status |
| :--- | :--- |
| **Campaign** | `EPISTEMIC-AUDIT-002` (branch `research/epistemic-audit-002`, built on tag `foundation-001`) |
| **Locked Confirmatory Splits** | Sealed (not generated or accessed; preregistration v2.0 awaiting authorization) |
| **Automated Verification** | `ruff` lint clean; CPU unit, oracle, anti-leakage, language-renderer & docs-math tests |
| **Reproducibility** | Deterministic CPU pathway (`uv sync --frozen && make reproduce-cpu`); Colab GPU notebook |
| **License** | MIT (`LICENSE`) |

---

## 3. Relevance to Scientist AI

LawZero's Scientist AI research program (Bengio et al., 2025b; Fornasiere, Richardson et al., 2026; Bengio, Richardson et al., 2026) proposes decoupling epistemic world modeling from goal-directed agency through explicit **epistemic contextualization** of observational evidence, disinterested posterior-seeking training, and **conservative Bayesian guardrails** (Bengio et al., 2025a).

We do **not** claim to build a Scientist AI or to prove or refute LawZero's formal safety theorems. Instead, we study a narrowly scoped, analytically verifiable sub-problem explicitly identified as open in Bengio et al. (2026): characterizing the finite-sample, finite-compute gap $D_{\mathrm{KL}}(P^* \Vert Q_\theta)$ between exact Bayesian posteriors and learned neural approximations when sources are heterogeneous, correlated, shifting, or only partially attributed.

---

## 4. Experimental Framework & Mathematical Architecture

Each synthetic world contains a latent binary proposition $Y \sim \mathrm{Bernoulli}(\pi)$ observed through $C$ conditionally independent evidence clusters ($Y \to Z_j \to S_{j,1:k_j}$) with cluster accuracy $q_j \sim \mathrm{Beta}(\alpha_0, \beta_0)$ and transmission fidelity $c_{j,\ell} \in [0.5, 1]$. Each report $i$ is represented as an epistemically contextualized communication event:

$$
e_i = (s_i,\, u_i,\, h_i,\, g_i,\, c_i),
$$

separating the communicated claim $s_i \in \{0, 1\}$, source identifier $u_i$, disjoint verified track record $h_i = (k_i, m_i)$, observable provenance state $g_i = (\kappa_i, v_i)$, and estimated copying fidelity $c_i$. Structural separation between `ObservableBatch` and `PrivilegedBatch` is enforced by automated anti-leakage tests and evaluated against a four-tier Bayesian reference hierarchy (`O1` privileged, `O2` single-world observable, `O3` cross-world training-conditioned, and `O4` information-restricted / exact latent-partition). Full derivations are in [`research/mathematical_specification.md`](research/mathematical_specification.md).

![EPISTEMIC Architecture and Reference Hierarchy](figures/epistemic_architecture.png)

*Figure 1: Structural pipeline separating observable evidence streams from privileged simulator latents, matched against the four-tier Bayesian reference hierarchy (`O1`–`O4`) and evaluated on proper scores, posterior divergence, and tail-risk metrics.*

---

## 5. Principal Preliminary Findings (`PRELIMINARY RESULT` — Dev Splits Only)

### Finding 1 (C1) — Source-Identity Shortcuts & Pareto Mitigation via ID Dropout
When neural predictors receive both persistent `source_id` embeddings and verified track records $h_i = (k_i, m_i)$, standard training (`M1_id_dropout_00`) memorizes fixed source identities and collapses zero-shot on unseen sources (`Brier 0.2082`, `KL(O2) = 0.4205` nats). Applying **50% source-ID dropout** (`M1_id_dropout_50`) creates a **strict Pareto improvement**, cutting unseen-source KL by **42×** (`0.4205 → 0.0099`, crossed world $\times$ seed 95% CI `[-0.602, -0.219]`) while *simultaneously* cutting seen-source KL by **3×** (`0.0546 → 0.0184`). By contrast, `M1_id_history_gated` achieves the strongest seen-source score (`Brier 0.0299`) but fails under observable recent reliability shift (`Brier 0.2247`, `HCER@0.90 = 21.0%`) because its gate overrides contradicting recent outcomes with stale seen identities. Under undetectable silent shift, a 4-parameter shift-robust classical mixture (`B6_robust_shift_g30`) cuts high-confidence errors by 58% (`78/274` vs. `185/519` for `B3_EB`).

### Finding 2 (C2) — Uncertain Provenance, Classical Dominance at 100%, and Exact Latent-Graph Approximation
At **100% observed provenance**, compact 3–4 parameter classical cluster Bayes (`B5_classical_cluster_bayes`, `Brier 0.1634`) beats all neural architectures (`M2_cluster_aware` `0.1683`, `M3_set_attention` `0.1792`). However, under **partial (MCAR/MNAR) and hidden provenance** with strict source-ID anti-leakage masking, observed-only `M2_cluster_aware` collapses (`vis_00` NLL `0.8610`, `HCER@0.90 = 21.8%`) and naive classical `B5` degrades (`NLL 0.6785`, `16.3%`). **Mixed-provenance training (`M2_mixed_provenance`)** cures this collapse (`NLL 0.5049`, `HCER@0.90 = 4.2%`, crossed 95% CI `[-0.509, -0.220]`), while a simple `B5_fallback_hybrid` remains competitive (`NLL 0.5065`). On tractable small worlds ($n \le 6$) with exact Bell-number partition marginalization (`E2-LATENT-GRAPH-001`), `M2_mixed_provenance` tracks the exact latent-graph posterior `O4_latent_partition_exact` **6×–13× more closely** than naive `B5` (`KL = 0.0102` vs. `0.1343` nats at 0% visibility).

### Finding 3 (C3 / C4) — Average KL Does Not Prevent Threshold-Crossing Tail-Error Surges
Re-auditing `FOUNDATION-001`'s OOD noisy-copying regime ($c = 0.80, k = 16$) on $N = 2,000$ worlds clarifies a critical nuance: the earlier 6.3× *conditional* HCER ratio was inflated by a low-count oracle draw (`1/70` on $N = 500$) and shrinks to `1.38×–1.46×` (`11.48%–12.20%` vs. `8.33%` on $N = 2,000$), with matched-coverage ranking nearly intact (`R@c=0.40`: `13.1%` vs. `12.1%`). What **is** strongly robust is **threshold-crossing overconfidence**: despite low average posterior error (`KL = 0.0320` nats), `M2_cluster_aware` issues $\ge 0.90$ predictions on `28.3%` of worlds vs. `13.2%` for `O2`, producing **3.0×–3.2× as many unconditional high-confidence errors** (`65/2000 = 3.25%` vs. `22/2000 = 1.10%`, non-overlapping Wilson 95% CIs) and **7× as many at $\tau = 0.95$** (`28/295` vs. `4/78`). Stationary calibration-split temperature scaling ($T = 0.960$) **fails** and worsens OOD tail errors (`65 → 74` on noisy $k=16$; `163 → 167` on hidden provenance), whereas `B5`/`B6` eliminate OOD extrapolation errors when provenance is observed and `M2_mixed_provenance` cuts hidden-provenance high-confidence errors by 96% (`163 → 6`).

---

## 6. Principal Quantitative Summaries (`PRELIMINARY RESULT` — 5 Seeds, Dev Splits)

### 6.1 Source-Identity Shortcuts & Shift (`E1-SOURCE-DROPOUT-003`)

| Model | Seen Brier (`dev`) | Seen KL (`O3`/`O2`) | Unseen Brier | Unseen KL (`O2`) | Recent Shift Brier ($m=8$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `O3_cross_world` / `O2` | 0.0239 | 0.0000 | 0.0793 | 0.0000 | 0.0206 (`O2`) |
| `B3_dawid_skene` | **0.0238** | **0.0003** | 0.2283 | 0.0054* | 0.2542 |
| `B3_EB_indep_bayes` | 0.0547 | 0.0006 | **0.0797** | **0.0006** | **0.0209** |
| `M1_id_dropout_00` | 0.0373 | 0.0546 | 0.2082 | 0.4205 | 0.2365 |
| `M1_id_dropout_50` | 0.0313 | 0.0184 | **0.0819** | **0.0099** | 0.1361 |
| `M1_id_history_gated` | **0.0299** | **0.0136** | 0.0840 | 0.0135 | 0.2247 |
| `M1_history_only` | 0.0547 | 0.0056 | 0.0823 | 0.0084 | **0.0305** |

*\*`B3_dawid_skene` unseen KL is evaluated against its information-matched reference `O4_claims_and_id` (no histories).*

![Source-ID Dropout Pareto Frontier and Shift Analysis](figures/audit002_source_dropout.png)

*Figure 2: Source-ID dropout sweep across seen and unseen sources (left), counterfactual identity sensitivity $`D_{\mathrm{id}}`$ vs. history length (center), and observable vs. silent reliability shift degradation (right).*

### 6.2 Uncertain Provenance Sweep (`E2-PROVENANCE-003` & `E2-LATENT-GRAPH-001`)

| Model | 100% Obs Brier | 50% MCAR Brier | 0% Hidden NLL | MNAR Large Brier | Small-World KL to `O4` (0% Vis) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `O2_single_world` | 0.1630 | 0.1847 | 0.7108 | 0.1676 | 0.1488 |
| `B5_classical_cluster` | **0.1634** | 0.1828 | 0.6785 | 0.1671 | 0.1343 |
| `B5_fallback_hybrid` | **0.1634** | 0.1729 | 0.5065 | 0.1584 | — |
| `M2_cluster_aware` | 0.1683 | 0.1984 | 0.8610 | 0.1871 | — |
| `M2_mixed_provenance` | 0.1711 | **0.1698** | **0.5049** | **0.1580** | **0.0102** |
| `M3_set_attention` | 0.1792 | 0.1715 | 0.5131 | 0.1604 | 0.0175 |

### 6.3 Tail-Risk & Mitigation Audit Under OOD Noisy Copying (`noisy_k16`, $N = 2,000$, $\tau = 0.90$)

| Model | Brier | KL to `O2` | Coverage $C_{0.90}$ | Conf. Errors / Preds | HCER $R_{0.90}$ [95% Wilson CI] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `O2_single_world` | 0.1777 | 0.0000 | 0.132 | `22 / 264` | 0.0833 `[0.056, 0.123]` |
| `B5_classical_cluster` | **0.1777** | **0.0001** | 0.143 | `24 / 286` | 0.0839 `[0.057, 0.122]` |
| `B6_robust_shift_g15` | 0.1791 | 0.0036 | 0.063 | **`9 / 126`** | **0.0714** `[0.038, 0.130]` |
| `B4_indep_bayes` | 0.2537 | 1.2790 | 0.823 | `420 / 1645` | 0.2553 `[0.235, 0.277]` |
| `M2_cluster_aware` (s0) | 0.1863 | 0.0320 | 0.283 | `65 / 566` | 0.1148 `[0.091, 0.144]` |
| `M2_temp_scaled` ($T=0.96$) | 0.1872 | 0.0367 | 0.308 | `74 / 616` | 0.1201 `[0.097, 0.148]` |

![Provenance Robustness, Latent-Graph Approximation, and Tail-Risk Audit](figures/audit002_provenance_and_tail.png)

*Figure 3: Proper scoring degradation across provenance visibility regimes (left), exact latent-partition posterior KL on tractable $`n \le 6`$ worlds (center), and coverage vs. high-confidence error frequency under OOD noisy copying ($`N = 2,000`$, right).*

---

## 7. Reproduction Instructions

### Deterministic CPU Pathway (Linux / macOS)

```bash
uv sync --frozen        # Install exact locked environment (Python 3.12, CPU PyTorch)
make lint               # Ruff static analysis
make test               # Full unit, oracle, anti-leakage, language-renderer & docs-math tests
make smoke              # Fast end-to-end smoke checks (<30s)
make reproduce-cpu      # Reproduce E0, E1, E2 foundation experiments and figures
```

To run the `EPISTEMIC-AUDIT-002` experimental suites directly on CPU:

```bash
uv run python -m experiments.e1_contextualization.run_source_dropout
uv run python -m experiments.e2_source_dependence.run_provenance_audit
uv run python -m experiments.e2_source_dependence.run_tail_risk_and_mitigation
uv run python -m epistemic.visualization.plots
```

### Cloud GPU Pathway (Google Colab — Confirmatory Scaling)
For 10-seed, $N_{\mathrm{train}} = 20,000$ GPU runs, open [`notebooks/epistemic_colab_gpu_runner.ipynb`](notebooks/epistemic_colab_gpu_runner.ipynb) in Google Colab with an L4/A100 GPU runtime, pin `REPO_REF` to a verified commit SHA, and execute sequentially (supports stage-level checkpointing and Google Drive export). *Note: Live GPU execution of the notebook has not yet been performed on this CPU-only development VM.*

---

## 8. Repository Navigation

| Path | Contents |
| :--- | :--- |
| [`research/mathematical_specification.md`](research/mathematical_specification.md) | Formal generative models, exact Beta & cluster log-space inference, `O1`–`O4` summary |
| [`research/audits/AUDIT-002-foundation-integrity.md`](research/audits/AUDIT-002-foundation-integrity.md) | Isolated replay (`0.0` diff) and line-by-line anti-leakage audit (`V1`–`V7`) |
| [`research/audits/AUDIT-002-information-matching.md`](research/audits/AUDIT-002-information-matching.md) | Repaired `O1`–`O4` hierarchy, double-counting guard, excess Brier $z_{\mathrm{cross}}$ |
| [`research/audits/AUDIT-002-tail-risk.md`](research/audits/AUDIT-002-tail-risk.md) | Multi-threshold $N=2000$ tail audit, Pinsker bridge/counterexample, 5 mitigations |
| [`research/preregistration.md`](research/preregistration.md) | Revised confirmatory protocol v2.0 (H1–H3, crossed bootstrap, Holm–Bonferroni) |
| [`research/protocols/E4-conservative-guardrail-specification.md`](research/protocols/E4-conservative-guardrail-specification.md) | Clean-room conservative Bayesian guardrail evaluation specification (not yet run) |
| [`research/protocols/E6-language-bridge-specification.md`](research/protocols/E6-language-bridge-specification.md) | Natural-language rendering & lexical-leakage audit protocol (`src/epistemic/language/`) |
| [`research/literature_review.md`](research/literature_review.md) | Verified bibliographic synthesis, gap matrix, and upstream repository audit |
| [`src/epistemic/`](src/epistemic/) | Core library (`worlds/`, `oracle/`, `predictors/`, `evaluation/`, `language/`, `visualization/`) |
| [`results/registry.jsonl`](results/registry.jsonl) | Append-only experiment registry preserving all `FOUNDATION-001` & `AUDIT-002` runs |

---

## 9. Limitations

Full discussion in [`research/limitations.md`](research/limitations.md) and [`research/computational_strategy.md`](research/computational_strategy.md):
- Worlds are currently synthetic binary propositions with symmetric reporting channels; the E6 natural-language renderer is verified for lexical anti-leakage, while LLM fine-tuning awaits GPU provisioning.
- Development experiments use $S = 5$ seeds and a single sampled source pool; crossed world $\times$ seed CIs remain wide (`small_seed_warning = True`), motivating the $S = 10$, 3-pool confirmatory design.
- `O4_latent_partition_exact` scales via Bell numbers ($B_6 = 203, B_7 = 877$) and is tractable only for small worlds ($n \le 7$).
- Empirical findings on finite neural predictors do not constitute formal safety guarantees.

---

## 10. Verified References

- **Scientist AI & Conservative Bayesian Oversight:** Bengio et al. (2025a, *UAI / PMLR 286*); Bengio et al. (2025b, `arXiv:2502.15657`); Fornasiere, Richardson et al. (2026, LawZero); Bengio, Richardson et al. (2026, `arXiv:2606.29657`); Bengio (2026, *AI Magazine* 47(4), `10.1002/aaai.70117`).
- **Adjacent Oversight & Probabilistic Foundations:** Dawid & Skene (1979); Dong, Berti-Equille, & Srivastava (2009); Raykar et al. (2010); Zaheer et al. (2017); Geifman & El-Yaniv (2017); Talts et al. (2018); Lee et al. (2019); Ovadia et al. (2019); Berti-Equille (2026, `arXiv:2611.04805`); St-Charles et al. (2026, `arXiv:2610.04737`); Merzouk, Carpov et al. (2026, `arXiv:2607.05316`); Barez et al. (2026, `arXiv:2611.31271`).
