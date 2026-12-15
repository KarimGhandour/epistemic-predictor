# A sixth judgment at equal unselected green rates

New descriptive analysis of previously exposed observations. Design after NEON-0015, script df8f089. [LJER](https://github.com/google-research/ljer/tree/e0ec37a71768f4d5deefa76188e2ea62ae1eb2ca), Google Research, ratings on VerifyBench and VerifyBench-Hard credited to the respective creators. See DATASHEET.md and EA007E_BENCHMARK_CARDS. Ratings hash 08114df3b0f712ee8e56e6e31ef95ebdca4cf68903904d9261194a1089e5d9bd. No raw redistribution. Gold is the benchmark label of correctness. 150 stratified and 100 harder sampled items, 152 negatives and 98 positives combined. Weigh items equally within class. This selected sample cannot estimate deployment prevalence.

Seven models. Treat Gemma, Qwen and GPT-OSS as name groups only. Each of 28 ordered pairs across groups contributes a candidate screen (judge i rounds 0–4 all say correct). Compare requiring the same judge or j to return correct at round 5. All four later rounds unused. Pair symmetry holds unconditional sixth-judge composition exactly fixed within each gold class. It does not equate conditional response quality. Blank answers do not approve. The percentile ranges resample items with all repeated responses and judges together, 10,000 times. Interpret as descriptive stability in the pooled item mix. No judge-level population inference.

| Arm and gold | Same judge joint yes | Different group joint yes | Difference, item percentile 95% |
|---|---:|---:|---:|
| Verbatim, incorrect | .1790 | .0571 | .1220 [.1093,.1342] |
| Verbatim, correct | .7886 | .7249 | .0638 [.0477,.0809] |
| No reference, incorrect | .2756 | .1692 | .1064 [.0926,.1201] |
| No reference, correct | .5787 | .5004 | .0784 [.0619,.0948] |
| Difficulty, incorrect | .1358 | .0482 | .0876 [.0747,.1010] |
| Difficulty, correct | .7034 | .5820 | .1214 [.1031,.1392] |

In verbatim, both sixth votes have exactly .2542 green marginal on incorrect items. Conditional on five greens, same is .9883 and different group .3152. Cross-group joint green still exceeds the average of pairwise marginal products by .0181. Common difficulty can contribute. Restricting to seven parseable readings gives .19245 vs .06345 false and .84880 vs .80057 true approvals. This sensitivity changes selection and marginal matching. The intervention changes judge identity and group together. No architecture attribution. Fewer incorrect approvals cost correct approvals. No utility-equivalence or conditional-independence claim.

Decline the proposed empirical substitution for α. For a simple pair of laws, a positive-probability event gives an **upper** bound Q(A)/P(A) on any dominated mass. Marginal ratios and unanimity alone cannot certify a common lower bound on all events. Conditional concordance is not the marginal u in the robust theorem. The archive does not validate its mimic component, simulated permission law or any real execution safety claim.
