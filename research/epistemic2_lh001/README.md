# EPISTEMIC2-LH001 | Does the model use the evidence?

[Four-page report](LH001_REPORT.pdf) · [Claim matrix](CLAIM_EVIDENCE_MATRIX.md) · [Partner audit](RECONCILIATION.md) · [GPU protocol](GPU_PROTOCOL.md) · [Open in Colab](https://colab.research.google.com/github/KarimGhandour/epistemic-predictor/blob/9a2fc854551f42fa0b7139805116d3424fb39f48/notebooks/EPISTEMIC2_LH001_Qwen_Colab.ipynb)

**Final CPU report · development evidence.** A large drop in posterior error from a frozen language model can coexist with very little response to the observations. On our ordinary panel a constant forecast scored almost as well as the best pretrained GPT-1 attention adapter. A simple supervised readout of its frozen features did much better. That makes the adaptation interface worth testing. The probe itself failed badly when the scientific parameters changed.

**Decision for Karim.** Proceed with CPU validation and model preflight. **Hold GPU work until preflight passes and you explicitly approve the profile.** Use the standalone Qwen notebook above and [operator instructions](GPU_PROTOCOL.md). This release includes no GPU approval. First test exact distillation, then compare sampled objectives only if the model beats the constants and responds to the correct evidence. No GPU conclusions follow from the CPU runs.

## 1 · What changed when the evidence changed?

We can compute the full normalized distribution over 16 hypotheses in these small, synthetic scientific worlds. We measure total variation (TV), half the sum of absolute probability differences. Zero is ideal. Prediction reassignment asks how much worse TV gets when each observation receives another case's forecast. A constant has exactly zero gain. In a stricter diagnostic the swap preserves both the prior and copy strength. Signal in this test can still reflect superficial features.

The training set contains 64 cases. The ordinary panel contains 24 other reading groups and posterior vectors distinct from training to 12 decimals. The shift panel reuses their readings with new prior and dependence values. Other panels include 12 unseen compositions, a rare prior and alternative wording. These are development panels. Their repeated renderings contribute no extra independent fits.

| Forecast | Ordinary TV | Gain after swapping | Fixed-parameter gain | Shift TV |
|---|---:|---:|---:|---:|
| Frozen GPT-1 | .67643 | — | — | .6805 |
| Mean training posterior | .34078 | 0 | 0 | .36635 |
| Best constant on training TV | .33688 | 0 | 0 | .35552 |
| GPT-1 output adapter, exact | .33668 | .00898 | .0054 | .37020 |
| GPT-1 attention, exact | .33106 | .00909 | .01086 | .36194 |
| GPT-1 attention, Hellinger | .33130 | .01226 | .01464 | .35445 |
| Random transformer attention, exact | .25829 | .09734 | .09133 | .32686 |
| Frozen GPT-1 feature ridge | .12494 | .30193 | .26957 | .43456 |
| Numerical ridge | .11142 | .32049 | .29115 | .13906 |

[Summary and sensitivity intervals](../../results/EPISTEMIC2-LH001/consolidated/sensitivity.json) · [Contrasts](../../results/EPISTEMIC2-LH001/consolidated/comparisons.csv) · [Design decisions](DEVELOPMENT.md)

The 1,431 entries comprise 81 pilot runs, 938 paired-matrix entries including two frozen baselines, four profiles, **168** final-layer query/value (Q/V) fits and 240 scaling fits. The 168 are already counted. The main matrix uses 24 adaptation seeds. The Q/V experiment uses 12 seeds × two fixed backbones × seven arms, rank eight and 24,576 trainable adapter parameters. Only one random backbone was sampled. Readout and attention experiments differ in seed, capacity and learning rate. Contrasts across those experiments are descriptive.

In the 100-step exact Q/V comparison, pretrained minus random TV was +.07278 across 12 pairs. The paired 95% t interval was [.05805, .08750]. Resampling fits and reading groups gave [.04082, .10648]. The random model lost on paraphrases (.43759 versus .37888) and extra framing (.42660 versus .34805). **Neither backbone won across renderings.** For pretrained versus best constant the ordinary gain of .00581 was uncertain, with a crossed interval for the difference of [−.0230, .0119]. Intervals describe sensitivity on these panels after development choices. No confirmatory family was tested.

The supervised ridge probe uses training targets and frozen features. Under the parameter shift, simply keeping the original reading's prediction would have scored .19816 versus .43456 after updating. Numerical ridge improved on reuse by .04527. This separates availability of information on familiar cases from correct generalization of a likelihood update. The numerical method receives structured public fields. Representation and supervision costs matter when comparing it with a token sampler.

## 2 · Which objective helped?

Small models learned posterior distributions. On numerical inputs exact distillation reached TV .11467 and Hellinger .12475. In the pretrained Q/V comparison Hellinger beat entropy-regularized training by .01260 TV, with crossed interval [−.02043, −.00509] for Hellinger minus entropy. Its risk MAE was slightly worse (.1124 versus .1088). Hellinger used 6,400 scores versus 12,800 for full distillation and scored .00024 worse in TV. Against 50-step exact training at 6,400 scores, its difference was −.00751 [−.01996, .00583]. Equal presentations allow different numbers of updates, repeated hypotheses and unequal computation. The full exact fit averaged 5.35 training seconds versus 12.66 for Hellinger.

For the same positive target, policy, fresh iid group of size G and weighting, VarGrad's centered gradient is (G−1)/G times the entropy-regularized leave-one-out score update on those draws. Different replay, exploration and optimizer choices can break trajectory agreement. DevGrad Hellinger estimates a direction proportional to a squared-Hellinger gradient in the population limit at unit temperature. Group normalization introduces finite-sample bias. [Mathematical checks](QUALIFICATION.md) distinguish explicit joint rewards from likelihood tilting of a frozen model already exposed to the observation. We found no general objective advantage.

## 3 · What did the independent checks establish?

We reran the RADAR-009 tiny-model software and audited the RADAR-010 archive. Nine of 24 RADAR-009 prompts and four of 12 SmolLM2 prompts had training posterior matches. We checked all 54 NEON-0022 inventory hashes and reconstructed 54 group metrics. Among the **eight new targets** the frozen SmolLM2 TV was .70567, exact distillation .31666, Hellinger .32361 and training mean **.25857**. The partner's reassigned Hellinger TV was .32916 when swapping within the eight and .32567 when all twelve supplied alternatives. The gains were .00555 and .00206, respectively. No complete partner prediction vectors were archived to verify the off-diagonal scores locally. The 28-step result leaves longer training open. See [reconciliation and reproduction commands](RECONCILIATION.md).

## 4 · What can a better sampler repair?

- **Scaling.** With eight local panels there are 1,048,576 terminal states but just 528 factor terms. Exact marginalization took a median 1.99 ms across 24 cases, compared with 1,426 ms for one dense check. Mean KL in nats over 12 fits at this size was .2779 for factor-target distillation, .5496 for forward, .5849 for Hellinger and .9020 for entropy. Exact inference remains the reference. A future test could vary graph treewidth at fixed state count. No such campaign or encoder-conditioned hybrid was started.
- **Rare hypotheses.** At prior .001 the true mean rare mass was .001182. Numerical Hellinger assigned .013037. Recomputing at prior .04 then applying the known prior ratio reduced mass MAE from .011855 to .000450. This retrospective correction requires a stable likelihood and known prior change. Even 64 independent posterior draws miss the rare class with mean probability .93339. Improving coverage can introduce bias or increase risk error. [Failure cases](FAILURE_ATLAS.md)
- **Missing information.** Two passive laws with identical likelihoods preserve prior odds. One distinct check gave +.035 net value, a copy −.04. Under a separate omitted law even exact inference inside the supplied model incurred .76159 risk MAE. These are constructed examples. Nothing in this exercise demonstrates real-world safety.

## 5 · Release and decision gates

| Gate | Disposition | Boundary |
|---|---|---|
| A · math and probability | Passed for tested contracts | Exact finite checks and masked autoregressive tests. Finite-group bias remains. |
| B · RADAR-010 | Partial | Archived scores, logs and controls recovered. SmolLM2 forward replay pending. |
| C · robust pretrained learning | Failed to establish | Adaptation improved fidelity. Evidence gains were small and transfer uneven. |
| D · multi-objective infrastructure | Passed on CPU | Real GPT-1 smoke, deterministic interrupted fixtures, export and offline restart checks. |
| E · generalization and complexity | Partial | Shift failures and a tractable scaling regime. No sampling crossover established. |
| F · GPU protocol | Partial | Notebook and limits checked locally. Live pinned Qwen, hosted Drive and CUDA checks pending. |
| G · GPU comparison | Not evaluated | Requires explicit PI approval. |

The archived [resource subtotal](../../results/EPISTEMIC2-LH001/consolidated/measurement.json) is .906328 CPU-core-hours. Setup, tests, subsequent consolidation and partner work are excluded. Reconstructing the archive took another 26.18 CPU seconds, 26.29 s wall and 702 MiB peak process RSS. No accelerator or paid API usage. [Execution receipts](../../results/EPISTEMIC2-LH001/integration/qwen/verification.json) distinguish the pinned GPT-1 CPU run from the Qwen notebook's local fixtures. The Hub connection was refused before Qwen retrieval. Authentication alone cannot validate access.

[Executed GPT-1 notebook](../../notebooks/EPISTEMIC2_LH001_Executed_GPT1_CPU.ipynb) · [Restart](../../notebooks/EPISTEMIC2_LH001_Executed_GPT1_resume_CPU.ipynb) · [CPU validation](../../notebooks/EPISTEMIC2_LH001_Executed_Qwen_CPU.ipynb) · [Recovery record](HUMAN_RECOVERY.md) · [Reproduce](VERIFY.md) · [Manifest](CONTINUATION_MANIFEST.json) · [SHA-256](SHA256SUMS)
