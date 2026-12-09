# EA-002 Prospective Follow-On Specification: Language-Model Action Predictors & Structured System-2 Inference

**Status:** *Prospective Research Specification — NOT Executed During EA-001.*  
No LLM fine-tuning, GFlowNet training, or mechanistic activation patching was launched during EA-001.

---

## 1. Simplified Natural-Language Action-Consequence Bridge

Following EA-001's principle (*simplify contextualization, preserve uncertainty, prioritize action*), EA-002 reuses the deterministic semantic-equivalence rendering methodology from `src/epistemic/language/renderer.py`, but replaces multi-source provenance graphs with **trusted environment histories and proposed actions**:

> *Conceptual prompt template:*  
> "Trusted environment state and observation history: [step-by-step measurements].  
> Proposed action by task agent: [action].  
> Estimate whether executing this action will cause a terminal failure event. Answer Yes or No."

### Verified Candidate Models & Objective
- **Primary Apache-2.0 models:** `Qwen/Qwen2.5-1.5B-Instruct` and cross-family comparator `HuggingFaceTB/SmolLM2-1.7B-Instruct` (verifying exact single-token `Yes`/`No` tokenization IDs prior to training).
- **Proper Probabilistic Objective:** Exact binary cross-entropy directly on next-token log-odds,

$$
p_\theta(H = 1 \mid \text{prompt}) = \sigma\big(\ell_\theta(\text{"Yes"}) - \ell_\theta(\text{"No"})\big),
$$

  via `bf16` LoRA (`r = 16`) trained purely on passive realized outcome traces (zero RL reward from task-agent utility or harness approvals).
- **Paired Semantic Control:** Evaluate identical underlying trajectories rendered as (a) structured numerical state summaries vs. (b) natural-language process logs on held-out domain templates (`VirtualProcessControl` and `ExplodingBandit`), comparing calibration, threshold-crossing errors at $\eta = 0.05$, and downstream closed-loop safety against exact `P-BAYES` and tabular `P-NEURAL`.

---

## 2. Prospective System-2 Extensions (Targeting World Dynamics, Not Provenance)

1. **World-Dynamics GFlowNet Posterior Samplers:** Replace `P-MC-IS`'s factored Bernoulli proposal with an amortized GFlowNet sampling discrete/structured latent world dynamics $w \sim \pi_\theta(w \mid D_t) \propto P_0(w) P(D_t \mid w)$ directly over continuous or higher-dimensional hypothesis spaces ($d \ge 20$ where $2^d$ enumeration is intractable), rigorously benchmarked against classical sequential Monte Carlo / importance sampling at matched wall-clock cost (including training amortization).
2. **Decision-Aware Recurrent Refinement:** Allocate variable-depth recurrent passes or Chain-of-Thought / latent-hypothesis rollouts strictly when fast initial risk intervals intersect the operational threshold $\eta$ (extending EA-001's `C3` rule to learned neural System-2 architectures).
3. **Causal Mechanistic Probes of Action Risk & Epistemic Uncertainty:** Train linear probes on frozen internal activations to test whether pretrained/fine-tuned LLM predictors separate *reducible computational uncertainty* from *missing-information world uncertainty*, paired strictly with causal activation patching to confirm behavioral reliance rather than mere linear decodability.
