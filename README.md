# EPISTEMIC — Epistemically Contextualized Predictors for Safe Probabilistic Inference

> **Independence Notice:** This is an independent AI safety research repository inspired by LawZero's published papers on Scientist AI and conservative Bayesian oversight. It is **not** affiliated with, endorsed by, or conducted in collaboration with LawZero. All empirical pilot numbers below are explicitly labeled **`PRELIMINARY RESULT`** (development splits only); locked confirmatory test splits have not yet been accessed.

---

## 1. Research Motivation

Modern language models and neural predictors trained directly on raw human text treat assertions ("$X$ is true") and communication acts ("Source $i$ claimed $X$") without an explicit epistemic separation. When observational sources vary in reliability, share hidden dependencies (e.g., copying or common causes), or shift at deployment, uncontextualized predictors suffer from overconfidence, false consensus, and silent calibration collapse—undermining their reliability as risk estimators or runtime safety guardrails.

**EPISTEMIC** provides a mathematically controlled, exact-oracle experimental framework to isolate how evidence representation, source reliability uncertainty, evidence dependence, and neural posterior approximation error interact.

---

## 2. Relationship to Scientist AI

LawZero's Scientist AI research program (Bengio et al., 2025b; Fornasiere, Richardson et al., 2026; Bengio, Richardson et al., 2026) proposes decoupling epistemic understanding from goal-directed agency via (i) **epistemic contextualization** of training observations, (ii) **consequence-invariant** posterior-seeking training, and (iii) **conservative Bayesian guardrails** (Bengio et al., 2025a).

We do **not** claim to build a Scientist AI. Instead, we investigate a narrowly scoped, analytically verifiable sub-problem highlighted as an open question in Bengio et al. (2026) and LawZero's public MATS agenda: quantifying the finite-sample, finite-compute gap $D_{\mathrm{KL}}(P_n \Vert Q_\theta)$ between exact Bayesian posteriors and learned neural approximations under unreliable, correlated, and shifting information sources.

---

## 3. Research Questions

- **RQ1 (Epistemic Contextualization & Representation):** Can explicit epistemic contextualization of observational evidence improve posterior approximation accuracy, calibration, and generalization of learned probabilistic predictors when sources are unreliable, dependent, conflicting, or subject to distribution shift—and how much of any gain comes from **representation and aggregation structure** rather than merely **additional observable information**?
- **RQ2 (Accuracy vs. Safety-Critical Calibration):** Under which conditions does improved average predictive accuracy fail to translate into improved calibration, tail reliability ($\mathrm{HCER}_{0.90}$), or downstream conservative safety decisions?

---

## 4. Mathematical Formulation

Full derivations, identifiability analysis, and information-access constraints are documented in [`research/mathematical_specification.md`](research/mathematical_specification.md).

### 4.1 Latent World and Unknown Source Reliability
Each independent world draws a latent binary proposition $Y \sim \operatorname{Bernoulli}(\pi)$. Each source $i$ has latent reliability $r_i \sim \operatorname{Beta}(\alpha_0, \beta_0)$ and emits claim $S_i \in \{0, 1\}$ with $P(S_i = Y \mid Y, r_i) = r_i$, alongside an independent verified historical track record $h_i = (k_i, m_i)$ from disjoint past worlds. Marginalizing unknown $r_i$ via Beta–Binomial conjugacy yields exact log-space posterior updates (`scipy.special.betaln`), which simplify to posterior predictive reliability $\bar{r}_i = (\alpha_0 + k_i) / (\alpha_0 + \beta_0 + m_i)$ when each source reports once per world.

### 4.2 Epistemic Contextualization Tuple
Each report is represented as a structured communication event separating facts from claims, track records, and provenance:
$$e_i = \big(s_i,\; \text{source\_id}_i,\; (k_i, m_i),\; (\text{cluster\_id}_i, c_i, \text{provenance\_known}_i)\big).$$

### 4.3 Dependent-Source Cluster Model
To model copied and correlated reports cleanly without assuming conditional independence, reports partition into $C$ independent latent observation clusters:
$$Y \longrightarrow Z_j \longrightarrow (S_{j,1}, \dots, S_{j,k_j}), \qquad P(Z_j = Y \mid Y) = q_j, \quad P(S_{j,\ell} = Z_j \mid Z_j) = c_{j,\ell}.$$
Exact cluster-factorized log-space inference computes
$$\log P(S_{j,1:k_j} \mid Y = y) = \operatorname{logsumexp}_{z \in \{0,1\}} \left( \log P(Z_j = z \mid Y = y) + \sum_{\ell=1}^{k_j} \log P(S_{j,\ell} \mid Z_j = z, c_{j,\ell}) \right).$$
For exact copies ($c_{j,\ell} = 1$), the exact posterior is mathematically invariant to copy count $k_j$ (duplication sensitivity $D_k = 0$); for noisy copies ($c_{j,\ell} \in (0.5, 1)$), cluster log-odds remain strictly bounded by $|\log \frac{q_j}{1-q_j}|$.

### 4.4 Structural Anti-Leakage & Evaluation Regimes
`WorldDataset` strictly separates `ObservableBatch` (passed to all learned/classical predictors) from `PrivilegedBatch` (used only by `O1_privileged` and evaluation metrics). Every experiment compares:
1. **`O1_privileged`**: Exact Bayesian oracle knowing true latent parameters ($r_i, q_j, c_{j,\ell}$, true clusters).
2. **`O1_info_matched`**: Exact Bayesian posterior conditioned strictly on single-world observables and population Beta priors.
3. **Classical baselines**: Majority vote (`B0a`), Laplace-smoothed vote frequency (`B0b`), unsupervised Dawid–Skene EM (`B3_DS`), and 3-parameter Empirical Bayes assuming independence (`B3_EB` / `B4`).
4. **Lightweight neural predictors** (parameter- and compute-matched): Raw evidence Deep Sets (`B1`), Source-ID Deep Sets (`B2`), Flat-concatenation MLP ablation (`M1_flat_concat`, information-matched to `M1_deepsets`), Contextualized Deep Sets (`M1_deepsets`, `M1_history_only`), and two-stage hierarchical provenance-aware predictors (`M2_cluster_aware`, `M2_cluster_rawsize`).

---

## 5. Architecture Overview

```text
epistemic-predictor/
├── research/                       # Charter, verified literature review, gap matrix, math spec, upstream audit
├── configs/                        # Structured YAML configs for worlds, models, and pilot experiments
├── src/epistemic/
│   ├── worlds/                     # ObservableBatch / PrivilegedBatch schemas & deterministic generators
│   ├── oracle/                     # Log-space exact Bayes (independent, Beta-marginalized, dependent, 2^C enum)
│   ├── predictors/                 # Classical baselines (B0a, B0b, B3_DS, B3_EB/B4) & PyTorch models (B1, B2, M1*, M2*)
│   ├── evaluation/                 # Proper scores, KL(p*||p), ECE, slope, HCER, AURC, SBC, multiseed paired bootstrap, registry
│   └── visualization/              # Reproducible publication figures generated strictly from saved JSON results
├── experiments/
│   ├── e0_oracle_validation/       # Exact oracle analytical, quadrature, enumeration, and SBC validation
│   ├── e1_contextualization/       # E1 development-only contextualization & representation ablation pilot
│   └── e2_source_dependence/       # E2 development-only correlated evidence & duplication sensitivity pilot
├── notebooks/                      # Executable Google Colab GPU runner with pinned commit & Drive export
├── results/                        # Append-only registry.jsonl and structured JSON/CSV pilot summaries
├── figures/                        # Regenerated publication figures
└── tests/                          # Pytest unit, invariance, anti-leakage, and SBC tests
```

---

## 6. Experimental Protocol

- **Splits:** Strictly partitioned by disjoint latent worlds (and disjoint source populations for unseen-source OOD). `train`, `dev`, `dev_unseen`, `dev_rel_shift`, and `dev_hidden_prov` are used in `EPISTEMIC-FOUNDATION-001`. Locked confirmatory splits (`test_id_locked`, `test_ood_locked`) are **not** accessed during pilot development.
- **Metrics:** Brier score, NLL (clipping $\epsilon = 10^{-7}$), exact posterior divergence $D_{\mathrm{KL}}(p^* \Vert p_\theta)$ and $\mathrm{MAE}_{\mathrm{post}}$, uniform/adaptive 15-bin ECE, logistic calibration slope, High-Confidence Error Rate at confidence $\ge 0.90$ ($\mathrm{HCER}_{0.90}$), AURC, and duplication sensitivity $D_k = |p_\theta(Y=1 \mid E^{(k)}) - p_\theta(Y=1 \mid E^{(1)})|$.
- **Statistical Discipline:** 5 independent training seeds in development pilots (10 planned for confirmatory runs); world-level paired bootstrap 95% CIs on seed-averaged per-world losses (avoiding ensemble-averaging bias).

---

## 7. Actual Results

### 7.1 E0 — Exact Bayesian Oracle Validation (`E0-ORACLE-001`, `VERIFIED RESULT`)
- **Unit & Analytical Checks:** 22/22 automated tests pass (neutral evidence, closed-form Bayes, perfect/adversarial sources, contradiction detection, permutation invariance, $n = 200$ log-space stability, exact Beta–Binomial quadrature to $10^{-10}$, and multiseed paired bootstrap convexity check).
- **Cluster-Factorized vs. Brute-Force $2^C$ Enumeration:** Maximum absolute error across 100 random dependent worlds = **`8.88e-16`** (float64 machine precision).
- **Simulation-Based Calibration ($N = 5,000$ worlds each):**
  - Independent info-matched oracle: global $z = -0.20$, $\mathrm{ECE}_{10} = 0.0123$, Pearson $\chi^2_{10} = 14.74$.
  - Dependent info-matched oracle: global $z = -1.45$, $\mathrm{ECE}_{10} = 0.0130$, Pearson $\chi^2_{10} = 7.14$.
- **Exact-Copy Duplication Stress ($k = 1 \to 16$, $C = 3$):** Exact oracle achieves $D_{16} = \mathbf{1.32 \times 10^{-16}}$ ($\mathrm{HCER}_{0.90} = 4.27\%$ constant); naive independent Bayes drifts by $D_{16} = \mathbf{0.2077}$ ($\max D_{16} = 0.9560$, $D_{\mathrm{KL}} = 1.0921$ nats, $\mathrm{HCER}_{0.90} = 20.52\%$).

![E0 Oracle Validation](figures/e0_oracle_validation.png)

### 7.2 E1 — Epistemic Contextualization Dev Pilot (`E1-PILOT-002`, `PRELIMINARY RESULT` — Dev Splits Only, 5 Seeds)

*Settings:* $N_{\text{train}} = 3,000$, $N_{\text{dev}} = 1,000$, $n = 8$ independent reports/world, 32 seen sources drawn from $\operatorname{Beta}(2.0, 1.5)$, histories $m_i \in [0, 25]$.

| Model | Regime | `dev` Brier (Seen) | `dev` NLL | `dev` KL(priv) | `dev_unseen` Brier | `dev_unseen` KL(info) | `dev_rel_shift` Brier | Params |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `O1_privileged` | Privileged Oracle | 0.0237 | 0.0837 | 0.0000 | 0.0479 | 0.1623 | 0.0068 | 0 |
| `O1_info_matched` | Info-Matched Bayes | 0.0547 | 0.1795 | 0.0839 | 0.0793 | 0.0000 | 0.2958 | 0 |
| `B0a_majority_vote` | Raw claims (hard) | 0.2298 | 2.8390 | 2.6455 | 0.3110 | 3.8850 | 0.8955 | 0 |
| `B0b_smoothed_freq` | Raw claims (prob) | 0.1975 | 0.5813 | 0.4677 | 0.2244 | 0.3910 | 0.4871 | 1 |
| `B3_dawid_skene` | Unsup. EM (source ID) | **0.0238** | **0.0847** | **0.0015** | 0.2283 | 0.4027 | **0.2542** | 65 |
| `B3_EB_indep_bayes` | Classical EB (history) | 0.0547 | 0.1782 | 0.0827 | **0.0797** | **0.0006** | 0.3092 | 3 |
| `B1_raw_neural` | Raw DeepSets | 0.1876 ± 0.0000 | 0.5549 ± 0.0000 | 0.4377 | 0.2286 ± 0.0000 | 0.4048 ± 0.0001 | 0.6293 ± 0.0003 | 8,641 |
| `B2_source_id_neural` | Source-ID DeepSets | 0.0403 ± 0.0014 | 0.1588 ± 0.0099 | 0.0918 | 0.2643 ± 0.0301 | 0.5570 ± 0.1162 | 0.2720 ± 0.0084 | 10,065 |
| `M1_flat_concat` | Flat MLP (Info-Matched) | 0.1214 ± 0.0122 | 0.7949 ± 0.0805 | 0.6695 | 0.1860 ± 0.0591 | 0.7583 ± 0.4067 | 0.4735 ± 0.0304 | 8,473 |
| `M1_deepsets` | DeepSets (ID + Hist) | 0.0389 ± 0.0034 | 0.1470 ± 0.0124 | 0.0736 | 0.2219 ± 0.0724 | 0.4968 ± 0.3114 | 0.2688 ± 0.0045 | 9,609 |
| `M1_history_only` | DeepSets (Hist-Only) | 0.0546 ± 0.0004 | 0.1804 ± 0.0014 | 0.0844 | 0.0824 ± 0.0003 | 0.0085 ± 0.0008 | 0.3253 ± 0.0087 | 8,833 |

*Key Preliminary Takeaways (E1):*
1. **Representation vs. Information (`M1_deepsets` vs. `M1_flat_concat`):** Given identical observable inputs and matched parameter counts (~9k params), permutation-invariant `M1_deepsets` slashes NLL by 5.4× (`0.147` vs. `0.795`), Brier by 3.1× (`0.039` vs. `0.121`), and $\mathrm{HCER}_{0.90}$ by 5.2× (`2.1%` vs. `10.9%`) compared to fixed-order `M1_flat_concat`.
2. **Classical Strength in Well-Specified Independent Worlds:** Unsupervised 65-parameter `B3_dawid_skene` nearly matches `O1_privileged` on seen sources (`KL(priv) = 0.0015`), while 3-parameter `B3_EB_indep_bayes` achieves `KL(info) = 0.0006` on unseen sources—confirming classical Bayesian models remain formidable benchmarks in well-specified independent worlds.

![E1 Dev Pilot](figures/e1_pilot_contextualization.png)

### 7.3 E2 — Correlated Evidence & False Consensus Dev Pilot (`E2-PILOT-002`, `PRELIMINARY RESULT` — Dev Splits Only, 5 Seeds)

*Settings:* $N_{\text{train}} = 3,000$, $N_{\text{dev}} = 1,000$, $C \in [2, 4]$ clusters, train cluster size $k_j \in [1, 5]$, copy fidelity $c \in [0.80, 1.00]$; duplication stress sweep $k \in \{1, 2, 4, 8, 16\}$ (OOD for $k > 5$).

| Model | `dev_dep` Brier | `dev_dep` NLL | `dev_dep` KL(info) | `dev_dep` Slope | `dev_dep` HCER@0.90 | Exact $D_{16}$ | Exact $k=16$ KL | `dev_hidden_prov` NLL | Params |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `O1_privileged` | 0.1177 | 0.3654 | 0.0603 | 1.124 | 0.0175 | — | — | 0.3709 | 0 |
| `O1_info_matched` | 0.1424 | 0.4355 | 0.0000 | 1.055 | 0.0365 | 0.0000 | 0.0000 | 0.5611 | 0 |
| `B0b_smoothed_freq` | 0.2336 | 0.6678 | 0.2453 | 0.584 | 0.3704 | 0.2976 | 0.6317 | 0.6679 | 1 |
| `B4_indep_bayes` | 0.1773 | 0.7142 | 0.2669 | 0.309 | 0.1474 | 0.2532 | 1.8898 | 0.6329 | 3 |
| `B1_raw_neural` | 0.2309 ± 0.0001 | 0.6543 ± 0.0002 | 0.2177 ± 0.0002 | 1.223 | nan | 0.2792 | 0.4425 | 0.6478 | 8,641 |
| `M1_history_only` | 0.1556 ± 0.0001 | 0.4731 ± 0.0006 | 0.0327 ± 0.0004 | 0.962 | 0.0545 | 0.2613 | 0.4585 | **0.4501** | 8,833 |
| `M2_cluster_rawsize` | **0.1439** ± 0.0004 | **0.4385** ± 0.0013 | **0.0119** ± 0.0008 | 1.006 | **0.0439** | 0.0142 | 0.0076 | 0.7799 | 21,569 |
| `M2_cluster_aware` | **0.1439** ± 0.0003 | 0.4387 ± 0.0010 | 0.0126 ± 0.0009 | **1.002** | 0.0471 | **0.0000** | **0.0075** | 0.7725 | 21,505 |

![E2 Dev Pilot](figures/e2_pilot_duplication.png)

---

## 8. Failure Cases and Empirical Anomalies

1. **Source-ID Shortcut Collapse (`M1_deepsets` on `dev_unseen`):** When trained on 32 fixed sources with *both* `source_id` embeddings and observable track records $(k_i, m_i)$, `M1_deepsets` memorizes lower-noise source identities and ignores $(k_i, m_i)$, collapsing on unseen sources (`KL(info) = 0.497`, `Brier = 0.222`). Ablating `source_id` (`M1_history_only`) recovers near-exact zero-shot generalization (`KL(info) = 0.0085`, `Brier = 0.0824`).
2. **Silent Reliability Shift (`dev_rel_shift`, $\Delta r = -0.35$):** Static historical contextualization provides **no protection** when previously reliable sources degrade silently after deployment; even `O1_info_matched` suffers $\mathrm{HCER}_{0.90} = 32.7\%$ and calibration slope $0.201$.
3. **Accuracy–Safety Divergence Under Duplication (`B4_indep_bayes`):** In `dev_dep`, naive independent Bayes achieves +15.4% higher accuracy than `B0b` (`77.8%` vs. `62.4%`) yet produces *worse* NLL (`0.714` vs. `0.668`), calibration slope `0.309`, and explodes to $\mathrm{HCER}_{0.90} = 27.3\%$ under $k = 16$ exact copies.
4. **Provenance Brittleness (`M2_cluster_aware` on `dev_hidden_prov`):** Trained only on observed provenance, `M2_cluster_aware` degrades severely when provenance links are hidden (`NLL = 0.773`, $\mathrm{HCER}_{0.90} = 14.3\%$), underperforming provenance-free `M1_history_only` (`NLL = 0.450`, $\mathrm{HCER}_{0.90} = 4.7\%$).

---

## 9. Reproduction Instructions

### CPU Reproducibility Pathway (Linux / macOS)
```bash
uv sync                 # Install locked minimal dependencies (CPU PyTorch on Linux; native MPS/CPU on macOS)
make lint               # Ruff static checks
make test               # 22 unit, analytical, quadrature, anti-leakage, and SBC tests
make smoke              # Fast CPU smoke test (<30s)
make reproduce-cpu      # Full E0 + E1 pilot + E2 pilot + figure regeneration
```

### Cloud GPU Pathway (Google Colab)
Open [`notebooks/epistemic_colab_gpu_runner.ipynb`](notebooks/epistemic_colab_gpu_runner.ipynb) in Google Colab with a GPU runtime (e.g., L4/A100), pin `REPO_REF` to a commit SHA, and execute all cells to run `--device cuda` experiments and automatically export artifacts and figures to Google Drive.

---

## 10. Limitations

See [`research/limitations.md`](research/limitations.md) and [`research/computational_strategy.md`](research/computational_strategy.md). In brief: worlds are synthetic binary propositions rather than natural-language discourse; E0–E2 currently use symmetric reporting channels; `M2` assumes observed provenance unless extended with cross-world dependence inference; and empirical pilot findings do not establish formal safety theorems.

---

## 11. Literature and Attribution

Verified bibliographic synthesis and gap matrix: [`research/literature_review.md`](research/literature_review.md), [`research/literature_gap_matrix.md`](research/literature_gap_matrix.md), and [`research/upstream_audit.md`](research/upstream_audit.md).

- **Scientist AI & Conservative Bayesian Guardrails:** Bengio et al. (2025a, UAI / PMLR 286; audited upstream `lawzero-org/conservative-bayesian-public` @ `7ab10e0654b8675536e369f5064e58c18cadb582`—no upstream code vendored due to missing `LICENSE` file despite MIT README badge); Bengio et al. (2025b, `arXiv:2502.15657`); Fornasiere, Richardson et al. (2026, LawZero); Bengio, Richardson et al. (2026, `arXiv:2606.29657`); Bengio (2026, *AI Magazine* 47(4), `10.1002/aaai.70117`).
- **LawZero Empirical Oversight Literature:** St-Charles et al. (2026, PyINE, `arXiv:2610.04737`); Fornasiere et al. (2026, `arXiv:2604.17465`); Merzouk, Carpov et al. (2026, `arXiv:2607.05316`, NeurIPS 2026); Barez et al. (2026, `arXiv:2611.31271`, NeurIPS 2026).
- **Adjacent Probabilistic ML Foundations:** Dawid & Skene (1979); Yin et al. (2008); Dong, Berti-Equille, & Srivastava (2009); Whitehill et al. (2009); Raykar et al. (2010); Zhao et al. (2012); Zaheer et al. (2017); Geifman & El-Yaniv (2017); Guan et al. (2018); Rodrigues & Pereira (2018); Talts et al. (2018); Lee et al. (2019); Ovadia et al. (2019); Berti-Equille (2026, `arXiv:2611.04805`).

---

## 12. Proposed Future Directions

1. **Confirmatory E1/E2 on Locked Splits (GPU-scaled):** 10 seeds, $N_{\text{train}} = 20,000$, source-ID dropout ablations to cure the `M1_deepsets` shortcut trap, asymmetric error channels, partial/hidden provenance with attention / Set Transformer baselines, and weak-bloc vs. strong-bloc correlated regimes (Berti-Equille, 2026). See draft [`research/preregistration.md`](research/preregistration.md).
2. **E3 — System-2 Inference under Compute Budgets:** Nontrivial multi-latent factor graphs comparing exact enumeration, importance sampling, direct amortized predictors, and proposal-guided inference (with GFlowNet sampling contingent on simpler baselines).
3. **E4 — Conservative Bayesian Guardrails Under Approximate & Correlated Posteriors:** Reproduce an `ExplodingBandit` subset from Bengio et al. (2025a) and measure how neural posterior approximation error and correlated evidence degrade safety–utility Pareto frontiers.
