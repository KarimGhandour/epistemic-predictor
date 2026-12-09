# Beyond Average Calibration: Epistemic Failure Modes in Approximate Bayesian Predictors

**Source shortcuts, uncertain provenance, and safety-critical tail risk under distribution shift**

> **Central Research Question:** When do finite neural approximations to Bayesian predictors exhibit disproportionate high-confidence errors under epistemic distribution shift, and can structured uncertainty over source reliability and evidence provenance mitigate those failures?
>
> **Interactive Scientific Walkthrough (`E1/E2` Provenance Study):** Start with [`notebooks/EPISTEMIC_Scientific_Walkthrough.ipynb`](notebooks/EPISTEMIC_Scientific_Walkthrough.ipynb) (executed with all outputs saved for immediate GitHub reading) or open the self-contained HTML monograph [`notebooks/EPISTEMIC_Scientific_Walkthrough.html`](notebooks/EPISTEMIC_Scientific_Walkthrough.html) (offline Plotly laboratories, 16 programmatic figures, and live raw-prediction verification).
>
> **NEW — `EAR-001` Autonomous Research Program (From Probabilistic Oversight to Adaptive Scientific Intelligence):** Building on `EA-001`, five CPU-reproducible directed campaigns (`EA-002A`–`EA-004`) and two adaptive autonomous discovery waves (`EAR-DISCOVERY-001`–`006`, 2.21 / 16.0 CPU-core-hours) investigate small-LM oversight, representation cone collapse, framing preference invariance, repaired adaptive System 2 inference (`4.0x` safer Mode A, `p_Holm = 0.0020`), prior-balanced continuous misspecification hedging (`67.0% -> 0.50%` shifted VPC failures across `N=600` unseen episodes, `p_Holm = 0.0030`), sequential risk budgeting, and GFlowNet scaling. Start with [`notebooks/EAR001_Autonomous_Scientific_Walkthrough.ipynb`](notebooks/EAR001_Autonomous_Scientific_Walkthrough.ipynb) ([standalone offline HTML](notebooks/EAR001_Autonomous_Scientific_Walkthrough.html)), explore the audit trail in [`notebooks/EAR001_Research_Discovery_Atlas.ipynb`](notebooks/EAR001_Research_Discovery_Atlas.ipynb), or read [`research/ear001/cross_campaign_synthesis.md`](research/ear001/cross_campaign_synthesis.md).
>
> **`EA-001` EPISTEMIC ACTION (Decision-Aware Probabilistic Oversight Proof of Concept):** Following informal scientific feedback at NeurIPS 2026 to simplify initial contextualization and prioritize operational action oversight, see [`notebooks/EA001_Scientific_Walkthrough.ipynb`](notebooks/EA001_Scientific_Walkthrough.ipynb) ([standalone HTML](notebooks/EA001_Scientific_Walkthrough.html)) and launch the interactive offline oversight sandbox [`notebooks/EA001_Scientist_AI_Action_Lab.html`](notebooks/EA001_Scientist_AI_Action_Lab.html) ([live Python notebook](notebooks/EA001_Scientist_AI_Action_Lab.ipynb)).

---

## 1. Independence & Epistemic Status Notice

This repository is an **independent AI safety research project** inspired by LawZero's published work on Scientist AI and conservative Bayesian oversight. It is **not** affiliated with, endorsed by, or conducted in collaboration with LawZero.

- **Verified infrastructure & exact oracles (`VERIFIED RESULT`):** Exact log-space Bayesian posteriors, Beta–Binomial marginalization, exact latent-partition enumeration ($n \le 7$), simulation-based calibration, clean isolated foundation replay (`AUDIT-002-REPLAY-001`, exact `0.0` numerical diff), and clean-room `ExplodingBandit` + `VirtualProcessControl` action-oversight engines.
- **`EAR-001` Autonomous Research Program (`PROSPECTIVE CPU RESEARCH PROGRAM`):** Completed P0 reconciliation, 5 directed campaigns (`EA-002A`–`EA-004`), and 6 autonomous discovery studies across 2 waves (`EAR-DISCOVERY-001`–`006`) on strictly fresh seed blocks (`710000`–`849999`), consuming `2.212 / 16.0` CPU-core-hours (`configs/ear001.yaml`, `results/EAR-001/`, `research/autonomous/`).
- **`EA-001` Action Oversight PoC (`PROSPECTIVE POC EVALUATION`):** Completed CPU-reproducible paired (`Mode A`) and closed-loop (`Mode B`) evaluation across `ExplodingBandit` ($M = 1{,}024$) and `VirtualProcessControl` ($M = 27$) under trusted environment observations (`configs/ea001.yaml`, `results/EA-001/`).
- **`E1/E2` Provenance Study (`PRELIMINARY RESULT` — Deferred in Priority):** Neural and classical source-provenance results reported below are evaluated strictly on **development splits** (`EPISTEMIC-FOUNDATION-001` and `EPISTEMIC-AUDIT-002`). Frozen confirmatory tag `confirmatory-v3-release` (`34f23edbad`) and its locked test splits remain untouched and sealed.

---

## 2. Project Status

| Property | Status |
| :--- | :--- |
| **Active Autonomous Program (`EAR-001`)** | Completed on branch `research/ear-001-autonomous-discovery` (5 directed campaigns + 6 autonomous discovery studies, 12 figures, Autonomous Discovery Graph, interactive walkthrough + HTML + Atlas, 2.21 / 16.0 CPU-core-hours) |
| **Action Oversight PoC (`EA-001`)** | Preserved on branch `research/ea-001-action-oversight` (5-component oversight library, 10 figures, interactive offline sandbox, Holm–Bonferroni ledger, 7-case Failure Atlas) |
| **Preserved Provenance Release (`E1/E2`)** | Frozen at tag `confirmatory-v3-release` (`34f23edbad`); locked splits sealed and deferred in priority |
| **Accepted Audit State** | `EPISTEMIC-AUDIT-002` merged into `main` via PR #1 and tagged `audit-002` (`00780da`) |
| **Automated Verification** | `ruff` lint clean; 71 pytest tests (exact oracles, anti-leakage, Gate E4-G1, E6 equivalence, docs-math, 7 `EA-001` invariants, and 12 `EAR-001` invariants) |
| **Reproducibility** | Deterministic CPU pathway (`uv sync --frozen && uv run pytest -v`); full `EAR-001` suite reproducible in ~2.21 CPU-core-hours on 2 vCPUs |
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

### Finding 2 (C2) — Uncertain Provenance, Strong Classical Baselines, and Exact/Approximate Latent-Graph Inference
At **100% observed provenance**, compact 3–4 parameter classical cluster Bayes (`B5_classical_cluster_bayes`, `Brier 0.1634`) beats all neural architectures (`M2_cluster_aware` `0.1683`, `M3_set_attention` `0.1792`). Under **partial (MCAR/MNAR) and hidden provenance** with strict anti-leakage masking, observed-only `M2_cluster_aware` collapses (`vis_00` NLL `0.8610`, `HCER@0.90 = 21.8%`) and naive-singleton `B5` degrades (`NLL 0.6785`, `16.3%`). **Mixed-provenance training (`M2_mixed_provenance`)** cures this collapse (`NLL 0.5049`, `HCER@0.90 = 4.2%`, crossed 95% CI `[-0.509, -0.220]`), while the hybrid classical–neural fallback (`B5_M1_fallback_hybrid`, explicitly combining classical `B5` + neural `M1_history_only`) remains competitive (`NLL 0.5065`). Crucially, a newly added **purely classical 4-parameter approximate marginalization baseline** (`B5_approx_partition_is128`, exact conditional CRP Monte Carlo, `E2-PREFLIGHT-APPROX-IS-001`) tracks exact Bell-number latent-partition Bayes (`O4_latent_partition_exact`, $`n \le 6`$) to **`KL = 0.0015–0.0021` nats** and scales cleanly to large hidden-provenance worlds (`N = 1,000`, `NLL 0.4519`, `Brier 0.1449` in `3.97s` CPU)—serving as a demanding non-neural benchmark in confirmatory v3.0.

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
| `O2_naive_unknown_singleton` | 0.1630 | 0.1847 | 0.7108 | 0.1676 | 0.1488 |
| `B5_classical_cluster` | **0.1634** | 0.1828 | 0.6785 | 0.1671 | 0.1343 |
| `B5_M1_fallback_hybrid` *(hybrid)* | **0.1634** | 0.1729 | 0.5065 | 0.1584 | — |
| `M2_cluster_aware` | 0.1683 | 0.1984 | 0.8610 | 0.1871 | — |
| `M2_mixed_provenance` | 0.1711 | **0.1698** | **0.5049** | **0.1580** | **0.0102** |
| `M3_set_attention` | 0.1792 | 0.1715 | 0.5131 | 0.1604 | 0.0175 |

*Preflight Addendum (`E2-PREFLIGHT-APPROX-IS-001`): Purely classical 4-parameter `B5_approx_partition_is128` achieves `KL(O4) = 0.0015` nats on small 0%-visibility worlds and `NLL 0.4519` on `N = 1,000` hidden-provenance worlds.*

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
make test               # 59 unit, oracle, anti-leakage, Gate E4-G1, E6 equivalence, docs-math & EA-001 tests
make smoke              # Fast end-to-end smoke checks (<30s)
make reproduce-cpu      # Reproduce E0, E1, E2 foundation experiments and figures
```

To reproduce the `EA-001` Decision-Aware Action Oversight campaign on CPU (~22 min on 2 vCPUs):

```bash
uv run python -m experiments.ea001.verify_p0_baseline
uv run python -m experiments.ea001.run_ea001_bandit --stage all
uv run python -m experiments.ea001.run_ea001_vpc
uv run python -m experiments.ea001.analyze_ea001
```

To verify the frozen confirmatory v3.0 harness on development-only smoke data (never touches locked seeds):

```bash
uv run python -m experiments.confirmatory.run_confirmatory_v3 --mode dev-smoke --device cpu
uv run python -m experiments.confirmatory.analyze_confirmatory_v3 --run-dir results/DEV-SMOKE-CONFIRMATORY-V3
```

### Cloud GPU / CPU Pathway (Google Colab — Confirmatory v3.0)
Open [`notebooks/epistemic_colab_gpu_runner.ipynb`](notebooks/epistemic_colab_gpu_runner.ipynb) in Google Colab (preferred: L4 or A100), store a read-only GitHub PAT in Colab Secret `GITHUB_TOKEN`, pin `REPO_REF` to the frozen commit SHA (`cb6809115d5904c7b685106c51d4bc5dda228f38`), and run all cells. By safe default (`RELEASE_LOCKED_CONFIRMATORY = False`), only gates, CPU-vs-CUDA compatibility benchmarking, and dev-smoke run until explicit locked release.

---

## 8. Repository Navigation

| Path | Contents |
| :--- | :--- |
| [`notebooks/EA001_Scientific_Walkthrough.ipynb`](notebooks/EA001_Scientific_Walkthrough.ipynb) / [`.html`](notebooks/EA001_Scientific_Walkthrough.html) | **`EA-001` EPISTEMIC ACTION walkthrough** (10 programmatic figures, 2 offline Plotly labs, Holm–Bonferroni ledger, 7-case Failure Atlas) |
| [`notebooks/EA001_Scientist_AI_Action_Lab.html`](notebooks/EA001_Scientist_AI_Action_Lab.html) / [`.ipynb`](notebooks/EA001_Scientist_AI_Action_Lab.ipynb) | **Interactive Scientist AI Action Oversight Sandbox** (Tab 1: live client-side exact Bayes + Prop. 4.6 + MC-IS; Tab 2: recorded neural & full $d=10$ trajectories) |
| [`src/epistemic/action/`](src/epistemic/action/) & [`experiments/ea001/`](experiments/ea001/) | Modular 5-component oversight library (Environments, Agents, Disinterested Predictors, Safety Harnesses + System-2 Allocators, Evaluation) & CPU runners |
| [`research/ea001/`](research/ea001/) & [`configs/ea001.yaml`](configs/ea001.yaml) | `EA-001` charter, literature grounding, policy specs, prospective protocol, `EA-002` roadmap spec, and frozen config |
| [`notebooks/EPISTEMIC_Scientific_Walkthrough.ipynb`](notebooks/EPISTEMIC_Scientific_Walkthrough.ipynb) / [`.html`](notebooks/EPISTEMIC_Scientific_Walkthrough.html) | `E1/E2` Provenance study walkthrough (16 programmatic figures, 5 offline Plotly labs, live artifact verification) |
| [`research/preregistration.md`](research/preregistration.md) | Frozen confirmatory protocol v3.0 (6-row primary ledger, Holm–Bonferroni, SHA-256 hashes) |
| [`configs/confirmatory_v3.yaml`](configs/confirmatory_v3.yaml) | Authoritative frozen confirmatory configuration & locked-release guard |
| [`research/mathematical_specification.md`](research/mathematical_specification.md) | Formal generative models, exact Beta & cluster log-space inference, `O1`–`O4` summary |
| [`research/audits/AUDIT-002-foundation-integrity.md`](research/audits/AUDIT-002-foundation-integrity.md) | Isolated replay (`0.0` diff) and line-by-line anti-leakage audit (`V1`–`V7`) |
| [`research/audits/AUDIT-002-information-matching.md`](research/audits/AUDIT-002-information-matching.md) | Repaired `O1`–`O4` hierarchy, double-counting guard, excess Brier $z_{\mathrm{cross}}$ |
| [`research/audits/AUDIT-002-tail-risk.md`](research/audits/AUDIT-002-tail-risk.md) | Multi-threshold $N=2000$ tail audit, Pinsker bridge/counterexample, 5 mitigations |
| [`research/audits/AUDIT-002-preflight-p0.md`](research/audits/AUDIT-002-preflight-p0.md) | P0 preflight (`M1_id_dropout_100` fix, `B5_approx_partition_is`, dev power analysis) |
| [`research/protocols/E4-conservative-guardrail-specification.md`](research/protocols/E4-conservative-guardrail-specification.md) | Clean-room E4 guardrail spec (Stages E4-A/B + Gate E4-G1 verified in `src/epistemic/guardrails/`) |
| [`research/protocols/E6-language-bridge-specification.md`](research/protocols/E6-language-bridge-specification.md) | Natural-language bridge & verified Apache-2.0 LoRA spec (`Qwen2.5-1.5B-Instruct`) |
| [`src/epistemic/`](src/epistemic/) | Core library (`worlds/`, `oracle/`, `predictors/`, `evaluation/`, `guardrails/`, `language/`, `action/`, `visualization/`) |
| [`results/registry.jsonl`](results/registry.jsonl) | Append-only experiment registry preserving all `FOUNDATION-001`, `AUDIT-002`, preflight & `EA-001` runs |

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
