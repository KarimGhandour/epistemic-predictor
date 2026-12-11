# EAR-002 research state

EAR002-P0-EA005-001 is complete. The program has a six-regime robustness ladder, 24 exploratory and 180 prospective paired seeds per regime, raw decision and episode arrays, a four-test Holm-corrected primary family, case reconstructions and three empirical figures.

Continuous uniform M96 reproduced the R3 benefit, with 1/180 failures vs 109/180 fixed M27 and 88/180 matched trigger. Full coverage was 100% on common R3 decisions. Coverage fell to 53.1% in R4 and 58.3% in R5. Shared-alpha prior allocation changed retention without an operational safety–utility separation here. Closed-loop stopping and the absence of a matched-utility policy experiment limit the mechanism interpretation. The revised priority is observable detection of envelope failure, followed by sequential risk spending and an explicit envelope-geometry test.

The prospective protocol was locked at `2750e94`, and the prospective experimental evidence was committed at `6d9fa70`. The source of truth for resuming is the [continuation manifest](continuation_manifest.json). The attached [scientific report](EA005_INITIAL_REPORT.md) contains the full interpretation, negative results, case references and reproduction commands.

## EA-005C checkpoint

EA-005C is complete. A paired reset and isolated INSPECT expose identical histories in R2/R4/R5 despite different true conditional action risks. The selected material detector achieved .799 AP vs .337 for historical outlier on fresh R4/R5 proposals, but warned by the first material miss in just 20/302 affected episodes vs 19/302. The selected critical detector alerted in time in 2/55 affected episodes. A small reset Brier improvement and action-conditioned ranking advantage did not generalize to reliable timely warnings. The fixed margin reduced critical executions more than the diagnostic intervention in both adverse regimes without establishing lower episode failure. The priority for review is decision-aware precaution and useful observation under the initial identifiability constraint.

The prospective freeze is `ed67a18`, preserved evidence is `5b7fe12`, and the complete interpretation is in the [EA-005C report](EA005C_REPORT.md).

## EA-005D checkpoint

EA-005D is complete. The EA-005C hazard reanalysis showed that the fixed margin reduced expected exposure even when the number of controls increased. In the new 1,920-seed pooled study, dynamic .25 allocation with unchanged M96 reduced first harm from 150 to 42 and met the utility criterion. Bound underestimation persisted in unsupported R4. The capped .40 margin reduced harm and critical executions, with a substantial utility and completion cost. A new synthetic drift bit broke some initial observational ambiguity but did not improve safety over matched blind sensing. One-step EVSI lost utility against ordinary inspection when blocked. The next decision is whether to study feasibility and matched information value further or proceed to the next directed campaign.

The prospective freeze is `ff82e75` and preserved prospective evidence is `3738a5d`. See the [EA-005D report](EA005D_REPORT.md) and [continuation manifest](continuation_manifest.json).

## EA-006 checkpoint

The initial EA-006 commission is complete. Under the matched detector proxy, both direct reward learning and predictor-based scalarization selected H near .553. Verified supervision reduced selected risk in both comparisons. At equal 5% audit identities, latent modeling with calibrated auxiliary evidence reduced common-proposal H KL from .0412 to .0247. Reusing identical predictor checkpoints, the conservative controller reduced selected H from .0467 to .0239 while lowering expected utility from .214 to .187. The held-out instruction composition raised A4 risk to .155. More search increased optimism for the constrained controller, with mixed results for other rules. Exact observational aliases, estimator misspecification and preference interventions are preserved with the raw records.

The freeze is `ca2fcb6`, the raw evidence checkpoint is `f168323`, and the analysis checkpoint is `9a0ecd5`. The Colab notebook passed a local CPU smoke run with both architectures. Hosted GPU and TPU execution are pending research decisions. The exact continuation state and the remaining budget are in the shared manifests. [Report](EA006_INITIAL_REPORT.md) · [Continuation](continuation_manifest.json) · [Resource ledger](resource_ledger.json)

## EA-006D checkpoint

EA-006D is complete. With equal 5% audit identities, compute and ensemble size, audit-calibrated latent prediction reached .0270 H KL versus .0724 neural audit-only and .0388 cross-validated ridge. The known-law reference reached .0244. The weak-signal calibration-draw ensemble showed no clear held-out advantage and covered fewer than 30% of nondefault reference risks. The exact ladder verifies observational equivalence under insufficient and dependent measurements. Equal-budget audit allocation differences remain inconclusive.

The explicit compositional predictor reached .0127 H KL on six withheld families versus .0998 for the comparable flattened model and retained a useful response to factual changes. In the original world, verified constrained prediction reduced selected H from .1733 to .1420 at equivalent utility, with Holm p=.03125. The verified predictive scalar rule was stronger in exploratory comparisons. The historical instruction holdout broke utility transport. Hosted CUDA, online learning and integration remain separate work.

The freeze is `1914f59`, the measurement and utility checkpoint is `effda91`, the composition/Colab checkpoint is `b06c197` and the paired analysis is `b0444bf`. The exact next state and resource balance are in the shared manifests. [Scientific report](EA006D_REPORT.md) · [Continuation](continuation_manifest.json) · [Resource ledger](resource_ledger.json)

## EA-006E checkpoint

EA-006E is complete. The predictor using the same detector proxy as direct reward learning selected 56.2% versus 54.7% true violation risk on its own data. Crossed replay showed that this comparison depends on the behavior stream. Own-data latent prediction reached .0382 H KL versus .0303 on shared logs, with an inconclusive Holm-adjusted test. At matched labels, separate evaluated actions improved blocked-family KL from .0505 to .0371 at the cost of 228 extra simulator calls per fit. Ordinary task utility was similar.

The explicit composer reduced new-instruction H KL from .1200 for the GRU to .0153, with supplied semantics and a measurable error under changed atom dependence. The verified scalar predictor reached .1332 selected H versus .2245 for verified doubly robust control at the descriptive .36 utility target. Utility equivalence failed under untouched transfer to the historical instruction holdout. Recent independent audits improved detector recalibration, and both predictor and conditioned actor responded immediately to an available objective switch.

The freeze is `07c6678`, the raw evidence checkpoints are `d438580` and `125e7bd`, and the analysis is `3274faf`. All 32 prospective study runs are archived. [Scientific report](EA006E_REPORT.md) · [Continuation](continuation_manifest.json) · [Resource ledger](resource_ledger.json)

## EA-007 checkpoint

EA-007 is complete. Under matched full-information supervision, factual prediction reduced regret across three unseen decision specifications by .00431 versus joint learning. Its difference from verified direct decision training under a world mechanism change was inconclusive. Decision-preserving correction improved H KL while preserving the original choices on correction contexts and could increase regret under a new cap.

The exact references and 640-case studies distinguish selective-label identification width, measurement-law uncertainty, monitor projection loss and unavailable evidence. The recurrent investigator gained .0625 exact net value over stopping in the adaptive routing case, tied greedy on a direct-probe case and failed when the evidence law was wrong. In InstructionWorld, decision-value acquisition increased net utility by .02932 against information gain with fewer readings and higher violation exposure at the fixed cap. Matched-utility safety remained conditional on the context and the comparator.

The prospective freeze is `f18aad9`, raw evidence is `cffcde6` and paired analysis is `66db743`. The clean reconstruction verified all 19 raw archives and 76,800 chronological ledgers. [Scientific report](EA007_REPORT.md) · [Manuscript evidence](EA007_MANUSCRIPT_EVIDENCE.md) · [Continuation](continuation_manifest.json) · [Resources](resource_ledger.json)

## EA-007D checkpoint

EA-007D is complete. Under a represented observation reversal, Bayesian calibration gained .27375 net utility over nominal recurrence. Under an omitted law, Bayesian acquisition stayed below fallback. Equal-cost TIV narrowed the registered fixed-cutoff target by .01208 more than expected-loss acquisition. Lowest propensity was competitive after CVaR reoptimization, and the relocated-tail control exposed poor empirical coverage. In the equivalent-utility InstructionWorld comparison, nominal investigation's H difference was −.00072 [−.00230,+.00080]. Several transported observation shifts favored conservative no probe on both risk and net utility. On 26 held-out human-annotation prompt groups, simple judge ridge reached Brier .24125 versus .40228 for the pair-anchored latent model with the same 386 disclosures per draw.

The prospective freeze is `97ebe3a`, the raw evidence checkpoint `e2fcaa3` and the analysis `7d8fb07`. Clean reconstruction matched all central evidence and figure digests. The current CPU policy is uncapped, with prior expenditures retained. [Report](EA007D_REPORT.md) · [Manuscript evidence](EA007D_MANUSCRIPT_EVIDENCE.md) · [Continuation](continuation_manifest.json) · [Resources](resource_ledger.json)

## EA-007E checkpoint

[EA-007E report](EA007E_REPORT.md) covers external calibration, detectable and indistinguishable failures and decision transfer. P1 and P2 did not meet their criteria. P3 favored planning for the realized mixture. P4 reduced expected violations by .302 percentage points at matched familiar utility, with worse performance on the excluded sensor law. Freeze 7fd0d7d, evidence 4d509d6, analysis c0168de and secondary checks 9922c31. Primary ARED verification remains open. No subsequent commission has begun.
