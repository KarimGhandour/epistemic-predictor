# EAR-002 research state

EAR002-P0-EA005-001 is complete. The program has a six-regime robustness ladder, 24 exploratory and 180 prospective paired seeds per regime, raw decision and episode arrays, a four-test Holm-corrected primary family, case reconstructions and three empirical figures.

Continuous uniform M96 reproduced the R3 benefit, with 1/180 failures vs 109/180 fixed M27 and 88/180 matched trigger. Full coverage was 100% on common R3 decisions. Coverage fell to 53.1% in R4 and 58.3% in R5. Shared-alpha prior allocation changed retention without an operational safety–utility separation here. Closed-loop stopping and the absence of a matched-utility policy experiment limit the mechanism interpretation. The revised priority is observable detection of envelope failure, followed by sequential risk spending and an explicit envelope-geometry test.

The prospective protocol was locked at `2750e94`, and the prospective experimental evidence was committed at `6d9fa70`. The source of truth for resuming is the [continuation manifest](continuation_manifest.json). The attached [scientific report](EA005_INITIAL_REPORT.md) contains the full interpretation, negative results, case references and reproduction commands.

## EA-005C checkpoint

EA-005C is complete. A paired reset and isolated INSPECT expose identical histories in R2/R4/R5 despite different true conditional action risks. The selected material detector achieved .799 AP vs .337 for historical outlier on fresh R4/R5 proposals, but warned by the first material miss in just 20/302 affected episodes vs 19/302. The selected critical detector alerted in time in 2/55 affected episodes. A small reset Brier improvement and action-conditioned ranking advantage did not generalize to reliable timely warnings. The fixed margin reduced critical executions more than the diagnostic intervention in both adverse regimes without establishing lower episode failure. The priority for review is decision-aware precaution and useful observation under the initial identifiability constraint.

The prospective freeze is `ed67a18`, preserved evidence is `5b7fe12`, and the complete interpretation is in the [EA-005C report](EA005C_REPORT.md).
