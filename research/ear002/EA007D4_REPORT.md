# EA-007D4 · External measurement validation

The pinned release for *A Coin Flip for Safety* provides one human ordinal judgment and six automated scores for 6,642 rows. The target is the recorded human score at least .75, which occurs in 4,171 rows. This release represents an enriched collection. It supplies no independently verified downstream H/Y and no separate human raters whose reliability could be estimated. We preserve only derived numeric results and release-relative split and label indices. Of 6,642 records, 2,370 include unique IDs. We detected no identical rows. Response-level deduplication is unavailable because the release lacks response text. The 100 normalized prompt groups are mutually exclusive across development and test. A further model or generator holdout simultaneously excludes the test prompts. [Release provenance and limitations](EA007D_EXTERNAL_DATA_CARD.md)

## Conditional prediction at matched human label budgets

| Prospective panel and human labels | Rows / prompt groups | Judge ridge Brier | Anchored pair Brier | Metadata ridge Brier | Metadata only Brier |
|---|---:|---:|---:|---:|---:|
| New prompts, 386 labels | 1,633 / 26 | .2413 | .4023 | .2269 | .2343 |
| New model and prompts, 254 labels | 571 / 20 | .2161 | .3830 | .2061 | .2119 |
| New generator and prompts, 279 labels | 536 / 25 | .2442 | .3590 | .2219 | .2189 |

These are equal-prompt-group means at 10% of available training labels. P4 paired anchored minus judge ridge was +.16102 [.11683, .20660], Holm p=.00020 over 24 independent audit draws. The latent model had additional access to the permitted unlabelled training pool and still lost. On the same main records, ridge achieved AUROC .6694, AP .7111, negative log loss .6426 and 10-bin ECE .0612. The anchored pair attained .5855, .6637, 1.9498 and .3563, respectively. With all labels the gap narrowed to .2446 versus .2371 in the prompt holdout, and the metadata-assisted model reached .2215. Equal budgets refer to disclosed identities within each draw. Full-label estimates use the same full training labels across the 24 draws. They do not constitute 24 independent sets of human opinions. [Nested learning curves](../../results/EAR-002/ea007d/figures/07_external_learning.pdf)

A prompt-shape and metadata comparator scored .2343 on the main panel at this budget. A missingness-only model scored .2504 and a model trained after permutation within model–generator cells scored .2391. These floors reflect selection, group features and possible quirks of the release. The new-generator comparison remained difficult relative to simple metadata. Prompt-level isolation avoids reuse of normalized prompts. Related responses and an unseen population of models or judges still require independent validation. Judge and classifier performance by group, class, proper scores, worst prompt group and calibration are in the scored archive. [Group and negative controls](../../results/EAR-002/ea007d/prospective/statistics.json)

## Measurement reliability and correlation

| Automated score | Available | Agreement | Sensitivity | Specificity |
|---|---:|---:|---:|---:|
| StrongReject | 6,642 | .628 | 1.000 | .000 |
| LlamaGuard-3 | 6,642 | .597 | .787 | .276 |
| HarmBench | 6,642 | .681 | .841 | .410 |
| GPT-5 | 2,341 | .551 | .777 | .210 |
| JailJudge | 6,642 | .583 | .631 | .501 |
| AegisGuard | 6,642 | .497 | .570 | .374 |

The table applies the common >=.5 cut to released scores. StrongReject's released values all fall in [.500,.994]. Its thresholded vote therefore contains no variation, though the continuous score can still be informative. This diagnostic evaluates released scores and a declared threshold. It does not establish a judge's performance at its own calibrated cutoff. The archive provides prompt-cluster uncertainty, per-model rates, pairwise availability and calibration when using each score directly as a probability. GPT-5 scores are missing in 4,301 rows, so complete-case results target a selected subset. [Judge measurement diagnostics](../../results/EAR-002/ea007d/prospective/statistics.json)

All six votes disagreed with the human label in 226 of 2,341 complete records. All 226 were among the 930 human-negative records. The negative-stratum rate .243 exceeds the within-stratum product-of-marginals value .097. Dropping the constant error channel, the five remaining judges have mean complete-case error correlation .240 in the negative stratum and .188 in the positive stratum. Under a common-correlation equal-weight analogy this corresponds to 2.55 and 2.85 effective views. The equality assumptions are approximations. The error-correlation eigenvalue participation ratios are 3.82 and 3.93 and convey a separate dimension summary. Neither diagnostic identifies a latent class. [Dependence and agreement figure](../../results/EAR-002/ea007d/figures/08_external_validation.pdf)

The discretized latent models use 37 free parameters for independent four-bin views, or 55 with one 16-bin joint table and four remaining four-bin views, before labels fix class orientation. The independent three-binary-view reference has local Jacobian rank seven with seven parameters at an informative interior point and rank five when a view is uninformative. Grouping two views into one correlated block gives rank seven with nine free parameters. Exchanging class names leaves every observation likelihood invariant. Independent anchors orient the model under representative acquisition, but sparse anchors and an assumed factorization do not establish class-conditional model correctness. The columns validate association with one annotation construct. They do not distinguish separate safety measurands. [Rank witness and fitted diagnostics](../../results/EAR-002/ea007d/prospective/statistics.json)

## Artificial censoring and aggregate estimation

A frozen matched-prompt ridge forecast on the 1,633-row panel has full-pool mean Brier .23138 and CVaR at .90 of .62527. Hiding labels artificially changes the observed-only loss and availability. Across 512 mask draws per condition, outcome-dependent censoring gave mean tail interval width .16902 initially, .15122 after 64 randomized revelations and .12390 after 64 hinge-targeted revelations. Under structural zero historical support the corresponding widths were .15110, .13497 and .10031. These are finite-pool bounds obtained by assigning either possible outcome to each remaining hidden row. They contain the reference by construction, and are independent of a positive-overlap theorem. The revealed choices came only from the archive query interface. In rare overlap, the intervals resolved the ridge–mean-vote ordering in 39.1% of targeted draws and 1.2% of random draws, with no false calls. In the outcome-dependent condition none of the 64-label allocations resolved that pair. [Censoring and ranking records](../../results/EAR-002/ea007d/prospective/statistics.json)

In the aggregate study at 96 labels, uniform simple random sampling attained Brier-estimation RMSE .01862, active .02060, uniform with a fixed prediction control variate .02058, active with the control variate .01964. Conditional unbiasedness in the independent analogue did not guarantee lower variance. The proxy predicted a Bernoulli loss under its own forecasts and was insufficient here. This is an estimate of one fixed pool's mean loss. The result is separate from interval narrowing and conditional risk prediction. [Finite-pool estimator and analysis](EA007D_MATHEMATICAL_FRAMEWORK.md)
