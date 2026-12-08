# Literature Review — Verified Primary and Adjacent Sources

Every citation in this document was independently verified against primary bibliographic records (arXiv, PMLR, LawZero, Wiley/DOI metadata, JMLR, NeurIPS/ICML/AAAI proceedings, and GitHub) on **December 7–8, 2026**. Verification discrepancies against initial leads are explicitly documented in Section 6.

---

## 1. Priority A — Scientist AI Foundations

### A1. Bengio et al. (2025b) — *Superintelligent Agents Pose Catastrophic Risks: Can Scientist AI Offer a Safer Path?*
- **Verified Citation:** Bengio, Y., Cohen, M., Fornasiere, D., Ghosn, J., Greiner, P., MacDermott, M., Mindermann, S., Oberman, A., Richardson, J., Richardson, O., Rondeau, M.-A., St-Charles, P.-L., & Williams-King, D. (2025). *Superintelligent Agents Pose Catastrophic Risks: Can Scientist AI Offer a Safer Path?* arXiv:2502.15657v2 (submitted 21 Feb 2025; revised 24 Feb 2025). DOI: `10.48550/arXiv.2502.15657`.
- **Proposed Architecture:** Two core components: (i) a probabilistic world model generating explanatory theories/hypotheses and (ii) a question-answering Bayesian inference machine operating with explicit epistemic uncertainty, deployable as a research assistant or runtime guardrail for untrusted AI agents.
- **Core Claims & Assumptions:** Agency-driven training (RLHF, imitation of goal-directed human agents) risks deceptive alignment and instrumental self-preservation. A non-agentic, uncertainty-aware predictor trained solely to explain observations reduces misalignment incentives.
- **Limitations / Unresolved Questions:** Conceptual blueprint rather than a complete empirical system; tractability of Bayesian posterior approximation over rich natural-language theories, semantic grounding of safety specifications, and finite-compute approximation errors remain open.

### A2. Fornasiere, Richardson et al. (2026) — *The Scientist AI: Safe by Design, by Not Desiring*
- **Verified Citation:** Fornasiere, D.\*, Richardson, O.\*, Gendron, G., Serban, I., & Bengio, Y. (2026). *The Scientist AI: Safe by Design, by Not Desiring.* LawZero publication (published 05 Feb 2026; updated May 2026). URL: `https://lawzero.org/en/publication/scientist-ai-safe-design-not-desiring`.
- **Formal/Conceptual Definitions:**
  - *Three pillars of agency*: **Affordances**, **Goal-directedness** (breaking a priori symmetry by preferring one environmental outcome over another), and **Intelligence**. Scientist AI pursues intelligence while restricting affordances and eliminating goal-directedness.
  - *Contextualization*: Transforming training data to separate facts from statements about facts (e.g., attributing claims to sources: "Author $A$ wrote $X$" rather than treating "$X$" as ground truth).
  - *Consequence invariance*: Ensuring training updates are invariant to any utility function over downstream deployment outcomes (ruling out RL over downstream effects and checkpoint selection via post-deployment outcomes).
  - *Generator–Estimator architecture*: An untrusted creative generator (System 2 hypothesis proposer) gated by a disinterested, neutral probability estimator.
- **Acknowledged Open Problems:** Accurate counterfactual evaluation to prevent performative-prediction feedback loops; building contextualized datasets and causal world models at scale.

### A3. Bengio, Richardson et al. (2026) — *Safety from Honesty in a Disinterested AI Predictor*
- **Verified Citation:** Bengio, Y., Richardson, O., Gavenčiak, T., Cohen, M., Svarc, R., Fornasiere, D., Gendron, G., Hyland, D., Kamanda, A., Oberman, A., Ward, F. R., Gavenčiak, A., Slosser, J. L., Mai, V., Serban, I., & Ghosn, J. (2026). *Safety from Honesty in a Disinterested AI Predictor.* arXiv:2606.29657v2 (submitted 28 Jun 2026; revised 10 Jul 2026; LawZero publication page dated 02 Jul 2026). DOI: `10.48550/arXiv.2606.29657`.
- **Formal Definitions & Pipeline:**
  1. *Ingest (Contextualization)*: Maps raw sources to Boolean statement-variables $D_n$, syntactically distinguishing *communication acts* (with source/timestamp metadata) from *factual syntax* (direct observations, executed computations, proofs, and latent world hypotheses).
  2. *Predict (System 1 / System 2)*: Predictor $Q(y \mid x)$ approximates the Bayesian posterior $P_n(y \mid x) = P_0(y \mid x, D_n)$, either directly (System 1) or by Monte Carlo averaging over latent statement-variables proposed by an amortized Explainer (System 2).
  3. *Deploy (Scaffold + Guardrail)*: Guardrailed predictor $\gamma_Q$ withholds output (`noprediction`) whenever predicted excess log-odds of harm over abstention exceeds threshold $\alpha$.
- **Established Theoretical Results (Conditional on Stated Requirements):**
  - *Accuracy argument (Sec. 4)*: Under asymptotic compute/data assumptions and semantic anchoring premises (Assumptions 4.10–4.11), $Q \to P_n$ on observable statements (Prop. 4.16), confident-but-miscalibrated falsehoods vanish (Prop. 4.14), and threshold checks can use $Q$ with conservative margins based on approximation error (Claim 4.18).
  - *Safety bound (Thm. 5.26)*: Under consequence-invariance (Reqs. 3.36, 5.4) and bounded accidental enrichment within loss bands (Req. 5.23), the training-time probability of obtaining a dangerous predictor is bounded uniformly across training steps $t$:

$$
\nu_t\{Q : Q \text{ is dangerous}\} \le C_{\mathrm{bad}}(H, A_{\mathrm{safe}})\, R_{\mathrm{shell}}(H, A_{\mathrm{safe}}).
$$

- **Crucial Distinction — Ideal Posterior $P_n$ vs. Finite Neural Approximation $Q$:**
  The authors explicitly distinguish three objects: the unknown ground-truth data-generating distribution $P^*$, the ideal Bayesian posterior conditioned on finite contextualized data $`P_n = P_0(\cdot \mid D_n)`$, and the finite neural approximation $Q$. The paper explicitly notes that its theorems address safety relative to $P_n$ (not $P^*$), that contextualization is specified only at the requirements level (no completed algorithm), and that **finite-sample and finite-compute corrections to asymptotic accuracy claims, as well as empirical validation of contextualization and posterior approximation error, remain key open problems**.

### A4. Bengio (2026) — *Extended Generalization and Improved Safety with the System-2 Features of the Scientist AI*
- **Verified Citation:** Bengio, Y. (2026). *Extended generalization and improved safety with the System-2 features of the Scientist AI.* AI Magazine, 47(4), October 2026. DOI: `10.1002/aaai.70117`, ISSN: 0738-4602.
- **Core Content (Verified Abstract/Metadata):** Argues that augmenting a fast System-1 neural Predictor with System-2 structured probabilistic inference over intermediate natural-language Boolean statements and causal hypotheses reduces computational uncertainty by spending inference-time compute on query-specific latent marginalization, yielding better-calibrated probabilities, confidence intervals, and explicit argument graphs. Note: Full text is behind Wiley/AAAI subscription; only verified abstract and DOI metadata are cited here.

---

## 2. Priority B — Conservative Bayesian Oversight

### B1. Bengio et al. (2025a) — *Can a Bayesian Oracle Prevent Harm from an Agent?*
- **Verified Citation:** Bengio, Y., Cohen, M. K., Malkin, N., MacDermott, M., Fornasiere, D., Greiner, P., & Kaddar, Y. (2025). *Can a Bayesian Oracle Prevent Harm from an Agent?* Proceedings of the 41st Conference on Uncertainty in Artificial Intelligence (UAI 2025), PMLR 286:257–270. arXiv:2408.05284v2 (Aug 2024). Code: `https://github.com/lawzero-org/conservative-bayesian-public`.
- **Formal Assumptions:** Countable (or finite) hypothesis class $\mathcal{M}$ containing the ground-truth world model $\tau^*$ with strictly positive prior mass $P(\tau^*) > 0$ (realizability); exact Bayesian posterior updates $P(\tau \mid Z_{1:t})$ with known observation likelihoods; known binary harm probability function $P(Y_t = 1 \mid Z_{1:t}, \tau, x_t)$ per theory $\tau$.
- **Established Theoretical Results:**
  - *i.i.d. case (Prop. 3.1, Prop. 3.4)*: By Doob's posterior consistency theorem, for sufficiently large $t$, choosing the cautious plausible theory $`\tilde{\tau} \in \arg\max_\tau P(\tau \mid Z_{1:t}) P(Y = 1 \mid x, \tau, Z_{1:t})`$ satisfies $`P(Y = 1 \mid x, \tau^*, Z_{1:t}) \le P(Y = 1 \mid x, \tilde{\tau}, Z_{1:t})`$ almost surely.
  - *Non-i.i.d. case (Lemma 4.1, Props. 4.2, 4.5, 4.6)*: $`W_t = P(\tau^* \mid Z_{1:t})^{-1}`$ is a supermartingale under $\tau^*$; by Ville's inequality, with probability $\ge 1 - \delta$, $`\inf_t P(\tau^* \mid Z_{1:t}) \ge \delta P(\tau^*)`$. Restricting to the top-posterior plausible set $`\mathcal{M}^\alpha_{Z_{1:t}} = \{\tau^n : P(\tau^n \mid Z_{1:t}) \ge \alpha \sum_{m \le n} P(\tau^m \mid Z_{1:t})\}`$ with $`\alpha < \delta P(\tau^*)`$ guarantees $`P(Y_t = 1 \mid Z_{1:t}, \tau^*, x_t) \le \max_{\tau \in \mathcal{M}^\alpha_{Z_{1:t}}} P(Y_t = 1 \mid Z_{1:t}, \tau, x_t)`$ simultaneously for all $t$ and contexts $x_t$ with probability $\ge 1 - \delta$.
- **Empirical Setting & Acknowledged Open Problems:** Evaluated on a 10-arm linear Gaussian `ExplodingBandit` with $|\mathcal{M}| = 2^{10} = 1024$ exact hypotheses. Authors explicitly list imperfect posterior approximation ($q \neq P$), model misspecification, continuous/uncountable hypothesis spaces, and specification of harm under unreliable evidence as open problems (see `research/upstream_audit.md` for full code audit).

---

## 3. Priority C — LawZero's Recent Empirical Research (2025–2026)

1. **St-Charles, P.-L., Palmas, A., Fornasiere, D., Lei, S., Bronzi, M., Falet, J.-P., Serban, I., & Bengio, Y. (2026).** *PyINE: A Framework for Scalable Elicitation and Oversight via Code Execution.* arXiv:2610.04737v2 (Oct 2026). Repo: `https://github.com/lawzero-org/pyine` (Apache-2.0).
   - *Key empirical finding relevant to RQ2*: Aggregate dataset-level accuracy hides severe coverage failures on rare shortcut-driven errors when misleading cues conflict with ground-truth execution; cheap learned overseers miss rare failures, while stronger checks are hard to threshold cleanly.
2. **Fornasiere, D.\*, Bronzi, M.\*, Kitts, S.\*, Palmas, A., Bengio, Y.†, & Richardson, O.† (2026).** *Language Models Recognize Dropout and Gaussian Noise Applied to Their Activations.* arXiv:2604.17465v3 (Apr–Oct 2026). Repo: `https://github.com/lawzero-org/llm-dropout-noise-recognition` (MIT).
   - *Relevance*: Shows 8B–36B LLMs detect and localize a-semantic activation perturbations (dropout vs. Gaussian noise), raising questions about prompt-independent training-vs.-inference awareness in AI oversight.
3. **Merzouk, M. A., Carpov, D., Bronzi, M., Fornasiere, D., & Oberman, A. (2026).** *How Much is Left? LLMs Linearly Encode Their Remaining Output Length.* arXiv:2607.05316v2 (Jul–Nov 2026; NeurIPS 2026 camera-ready). Repo: `https://github.com/mamerzouk/llm-output-length` (MIT; note hyphenated repo name—see Section 6).
   - *Relevance*: Linear probes on frozen 7–8B hidden states decode remaining output length out-of-distribution and spike on retraction tokens, highlighting internal planning/monitoring signals useful for future selective prediction and oversight extensions.
4. **Barez, F., Wu, T.-Y., Arcuschin, I., Lan, M., Wang, V., Siegel, N., Collignon, N., ..., & Bengio, Y. (2025/2026).** *Chain-of-Thought Is Not Explainability.* Oxford Martin AIGI working paper (Jul 2025); arXiv:2611.31271v1 (Nov 2026; NeurIPS 2026 poster).
   - *Relevance*: Demonstrates CoT rationales are systematically unfaithful and insufficient for interpretability without causal verification—motivating explicit probabilistic latent-variable reasoning rather than unconstrained CoT rationalization.

---

## 4. Priority D — Public LawZero Research Agenda (MATS)

- **Verified Sources:** LawZero at MATS Summer 2026 (`https://www.matsprogram.org/stream/lawzero-10`) and Winter 2027 (`https://www.matsprogram.org/stream/lawzero`).
- **Explicit Alignment:** LawZero explicitly solicits research on two SAI pillars:
  1. *"Testing if 'truth-ification' (a process that, given a corpus of text, augments it so as to make sources of information explicit) allows language models to generalize better ... in the presence of unreliable agent-generated data."*
  2. *"Developing amortized inference methods (such as GFlowNets) to approximate posteriors over latent variables, such as (i) sources or (ii) predictors ... such that predictive uncertainty can be estimated from learned distributions as opposed to single-point estimates."*
- Our experimental program (E0–E4) directly investigates a formally controlled synthetic analogue of these exact two pillars—starting from exact Bayesian verification before scaling to amortized neural inference and downstream guardrails.

---

## 5. Priority E — Adjacent Academic Literature (Novelty Discipline)

To avoid rediscovering established probabilistic ML results under Scientist AI terminology, we surveyed the primary adjacent literatures:

1. **Crowdsourcing & Noisy Annotators:**
   - *Dawid & Skene (1979)*, JRSS Series C 28(1):20–28 — Canonical EM estimator for latent true labels and per-observer confusion matrices under conditional independence.
   - *Whitehill, Ruvolo, Wu, Bergsma, & Movellan (2009)*, NeurIPS 22 (GLAD) — Jointly infers annotator expertise and item difficulty.
   - *Raykar et al. (2010)*, JMLR 11:1297–1322 — Jointly learns a discriminative classifier and annotator sensitivity/specificity via EM without gold labels.
   - *Venanzi, Guiver, Kazai, Kohli, & Shokouhi (2014)*, WWW 2014 (CommunityBCC) — Groups annotators into latent communities with shared confusion matrices.
   - *Guan, Gulshan, Dai, & Hinton (2018)*, AAAI 2018 ("Who Said What") & *Rodrigues & Pereira (2018)*, AAAI 2018 ("Deep Learning from Crowds") — Explicitly model individual labeler identities/confusion layers inside neural networks.
2. **Truth Discovery & Source Dependence / Copying:**
   - *Yin, Han, & Yu (2008)*, IEEE TKDE 20(6):796–808 (TruthFinder) — Iterative trustworthiness and fact-confidence estimation assuming source independence.
   - *Dong, Berti-Equille, & Srivastava (2009)*, PVLDB 2(1):550–561 — Seminal Bayesian copying-detection model (*ACCU/DEPEN*) showing that ignoring source dependence causes false consensus and demonstrating iterative dependence + accuracy inference.
   - *Zhao, Rubinstein, Gemmell, & Han (2012)*, PVLDB 5(6):550–561 (LTM) — Fully Bayesian generative model (collapsed Gibbs) modeling source sensitivity and specificity separately.
   - *Li et al. (2016)*, ACM SIGKDD Explorations 17(2):1–16 — Comprehensive survey of truth discovery algorithms, assumptions, and open challenges.
   - *Berti-Equille (2026)*, arXiv:2611.04805v1 (IEEE BigData 2026 extended version) — *Where Is the Truth When AI Agents Disagree? Dependence-Aware Belief Propagation for Unsupervised Truth Discovery (BP-TD)*. Crucial recent result: adds per-agent decorrelation weights to variational inference on one-coin Dawid–Skene for correlated LLM agents, and demonstrates empirically that unsupervised decorrelation helps when the largest correlated bloc is weaker than independent agents **but hurts when the correlated bloc is the strongest**, with no reliable label-free statistic separating the two regimes!
3. **Permutation-Invariant Neural Set Architectures:**
   - *Zaheer et al. (2017)*, NeurIPS 30 (Deep Sets) — Universal approximation theorem for permutation-invariant functions $\rho(\sum_i \phi(x_i))$.
   - *Lee et al. (2019)*, ICML / PMLR 97:3744–3753 (Set Transformer) — Attention-based set aggregation capturing higher-order pairwise interactions between elements (directly relevant when detecting agreement/copying clusters across reports).
4. **Amortized Bayesian Inference, SBC & GFlowNets:**
   - *Talts, Betancourt, Simpson, Vehtari, & Gelman (2018)*, arXiv:1804.06788 — Simulation-Based Calibration (SBC) for validating Bayesian computation.
   - *Cranmer, Brehmer, & Louppe (2020)*, PNAS 117(48):30055–30062 & *Radev et al. (2020/2022)*, IEEE TNNLS (BayesFlow) — Amortized neural posterior estimation from simulators.
   - *Deleu et al. (2022)*, UAI / PMLR 180 & *Bengio et al. (2023)*, JMLR 24(210):1–55 (GFlowNet Foundations) & *Hu et al. (2024)*, ICLR 2024 Oral — GFlowNets as amortized samplers over discrete/structured posteriors.
5. **Proper Scoring Rules, Calibration under Shift, Selective Prediction & Robust Bayes:**
   - *Gneiting & Raftery (2007)*, JASA 102(477):359–378 — Strictly proper scoring rules (Brier, log score) incentivize honest posterior reporting.
   - *Guo et al. (2017)*, ICML / PMLR 70 & *Nixon et al. (2019)*, CVPRW — Neural network miscalibration and pathologies of uniform-bin ECE (bias, sensitivity to binning, inability to detect conditional miscalibration).
   - *Ovadia et al. (2019)*, NeurIPS 32 — Calibration and uncertainty degrade sharply under dataset shift even when in-distribution calibration is strong.
   - *Geifman & El-Yaniv (2017)*, NeurIPS 30 — Selective classification and risk–coverage analysis.
   - *Berger (1994)*, TEST 3(1):5–124 — Foundations of robust Bayesian analysis over credal/imprecise prior and likelihood classes.

---

## 6. Documented Bibliographic & Repository Verification Discrepancies

Per research governance, every discrepancy found while verifying initial leads is recorded verbatim:

1. **GitHub URL typo (`llm_output_length` vs. `llm-output-length`):** Initial lead listed `https://github.com/mamerzouk/llm_output_length`, which returns HTTP 404 via the GitHub API. Verified live repository is **`https://github.com/mamerzouk/llm-output-length`** (hyphens, MIT License, last pushed 2026-10-28; anonymous review link in arXiv v1 was `anonymous.4open.science/r/llm-output-length`).
2. **Missing LICENSE file in `lawzero-org/conservative-bayesian-public`:** Although `README.md` line 7 displays an MIT License badge, the repository contains **no `LICENSE` file** at commit `7ab10e0654b8675536e369f5064e58c18cadb582`, so GitHub reports `licenseInfo: null`. Treated cautiously: we inspect and cite upstream without copying upstream code into `epistemic-predictor`.
3. **Date formatting on `lawzero.org`:** Publication dates on LawZero's website use `DD MM YYYY` format (`02 07 2026` = 2 July 2026 for *Safety from Honesty*, matching arXiv:2606.29657 submitted 28 Jun 2026; `05 02 2026` = 5 Feb 2026 for *Safe by Design, by Not Desiring*).
4. **Paywall on Bengio (2026), *AI Magazine* (`10.1002/aaai.70117`):** Verified existence, title, sole author (Yoshua Bengio), journal (`AI Magazine 47(4)`, Oct 2026), DOI, ISSN (`0738-4602`), and abstract via indexing metadata; full article body is paywalled and therefore not quoted beyond the verified abstract.
5. **Preprint vs. NeurIPS 2026 versioning of *Chain-of-Thought Is Not Explainability*:** Initially released as an Oxford Martin AIGI / alphaXiv preprint in July 2025, subsequently posted to arXiv as `arXiv:2611.31271v1` (Nov 2026) and accepted as a NeurIPS 2026 poster.
