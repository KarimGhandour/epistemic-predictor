# EA-007E1 · Why a confident measurement model fails

[Selection and coding](EA007E_DATASET_RECONCILIATION.md) · [Finite posterior](EA007E_MATHEMATICAL_FRAMEWORK.md) · [Results](../../results/EAR-002/ea007e/prospective/statistics.json)

### Historical diagnosis

Rebuilding 24 draws with 386 anchors each exactly matched all nine nonpermutation forecasts on the D4 behavior panel. Its group-weighted Brier losses were .24125 for ridge, .22688 with metadata, .23324 for boosted stumps, .23431 with metadata alone, .40249 for independent emissions and .40228 for a joint LlamaGuard/HarmBench table. Thus that particular dependency adjustment achieved little. At ≥.5 ridge and paired EM scored .18901 and .32639. Reversing the inclusive labels yielded .18901 and .51086. Initialization favors one orientation.

An independent implementation reproduced the smoothed updates. It clamps anchors, skips missing cells, adds .8 per emission cell and .5 per class for prevalence. The paired model estimates 55 free parameters including prevalence before smoothing. For fit zero the observed training log likelihood rose from −19421 to −18787 by step 18. Maximum responsibility movement was about .00002. Row-level test loss climbed from .305 to .374. Continuing to 100 steps, flat initialization or increasing pseudocounts to 20 failed to repair it. Inverted initialization converged to a worse solution (.502). At step 18, 1258/1633 predictions were in the outer probability deciles. Loss with and without missing GPT-5 was .3745 and .3731. These are fit-specific checks. The smoothed algorithm does not guarantee monotonicity of raw likelihood.

The most direct explanation is that optimizing a model of common judge patterns rewards confidence unsupported by the reference. D4 found unanimous positive votes for 226/930 complete negative rows against .097 expected proportion from independent margins. Selection, differing targets and conditional dependence can all contribute. Their effects in the actual source cannot be separated by this replay. No arithmetic defect was found.

![Historical fit](../../results/EAR-002/ea007e/figures/01_history.png)

### Controlled interventions

Mean Brier over 32 independent pools with 16 anchors among 320 training items and 320 held out follows. S0 has seven conditionally independent .72-accurate channels with prevalence .32 on the grid. S1 copies a channel into five others. S2 reverses reliability in one group. S3 masks five votes for some negatives. S4 changes the common target with probability .32. S5 flips anchors independently. S6 prioritizes the low-prevalence group. S7 combines errors. S8 is blind.

|Case|Ridge|Full|Cut|Anchor prevalence|Hybrid|
|---|---:|---:|---:|---:|---:|
|S0|.121|.071|.074|.231|.111|
|S1|.191|.277|.277|.226|.180|
|S2|.293|.430|.388|.232|.272|
|S3|.093|.092|.094|.231|.089|
|S4|.272|.291|.273|.220|.243|
|S5|.233|.074|.078|.239|.196|
|S6|.224|.073|.103|.257|.181|
|S7|.269|.465|.458|.245|.267|
|S8|.297|.237|.235|.231|.272|

The cut helps under heterogeneity but cannot remove duplicated likelihood factors at prediction time. S6 shows the converse cost of protecting a biased estimate. S7 is a stress test, not additive attribution. The archive also includes 80-anchor runs. In a separate EA-006D simulator replay (32 draws, 80 labels), full versus ridge was .133 versus .126 under moderate measurements and .181 versus .156 under dependence. Replacing half the reference with the detector under moderate measurements gave .136 versus .136. These post-freeze controls use the three original channels and only executed actions.

![Structure](../../results/EAR-002/ea007e/figures/02_structure.png)

### External transfer

The pilot used the first 110 VB items and the last 40 for validation. Near-perfect anchored validation did not transfer. Gold-correctness prediction on 100 VB-Hard items gave the following losses across 32 disclosure orders.

|Labels|Ridge|EM|Full|Partial|Cut|Hybrid|Validation gate|
|---|---:|---:|---:|---:|---:|---:|---:|
|12|.0995|.1115|.1300|.1299|.1294|.0974|.1041|
|36|.0981|.1131|.1295|.1292|.1288|.0968|.1012|
|96|.0953|.1131|.1287|.1285|.1284|.0951|.0953|

At 36 labels EM and ridge ranked similarly (AUROC .8275/.8273) but NLL was 1.340/.368, ten-bin calibration error .115/.088, worst response-length quartile Brier .153/.135 and positive-label Brier .397/.359. Negative-label Brier was .023/.016. EM was more stable across anchors (.0053 versus .0420 mean prediction SD). A tighter accuracy prior gave full .1272. The VB class-conditional mean judge correlations (.55 and .51, missing replaced by .5) are retrospective diagnostics. No held-out labels enter model selection.

The [registered contrast](EA007E_REPORT.md) is inconclusive across items. Ridge had access to response length across arms. [Removing length](../../results/EAR-002/ea007e/access.json) gave .09805 and binarizing the same seven inputs gave .09581 versus unchanged EM .11313. Both crossed intervals include zero. This isolates an access mismatch without replacing P1. Temperature-three EM reached .1020, an 80/20 ridge and softened EM blend .0968. The small gain is exploratory.

The registered gate chooses ridge or vote on a 30% anchor holdback. Secondary seven-way Brier selection using only that holdback chose EM 20/32 times and achieved .1132 versus .1000 for equal stacking. A 16-unit tanh network with three decay candidates achieved .1172 and five-penalty ridge selection .1249 without length. Small validation panels and source shift undermine selection. These controls do not rule out better diagnostic gates. Benchmark gold, selection and measurand differ from D4. This is a separate external test of overconfidence, with no deployment interpretation.

![External panel](../../results/EAR-002/ea007e/figures/03_external.png)
