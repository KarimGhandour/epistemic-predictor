# NOESIS-ASTRA-LH001 · Learning on branching worlds

[Development protocol](PROTOCOL.md) · [Fresh follow-up](FOLLOWUP.md) · [Measurements](../../results/noesis_astra) · [Exchange](../noesis_exchange/astra)

**Integration candidate for independent testing.** Use a normalized four-outcome sensor table per state, sum over missing instruments, and regularize the table and dynamics with one pseudocount per outcome. In the tested copy world this worked about as well as fitting a specified direction of copying. The direction itself remains an assumption. An ordering of reports or two different record IDs cannot establish independence.

## Evidence and historical check

Fetched GitHub branch noesis at 2bebf184e4105e83dd6ef30a32006ab0db960f42 and used a separate worktree. All 45 uploaded checksums and 46 public entries verified. The ZIP and public tree share source, results, and all 18 weights. The continuation metadata and checksum lists differ. The public tree includes the report. Its extracted text matched the separately supplied PDF. Original upload SHA-256 values are dd5846b9f70b9dba4db3f376cdd6f552468c251eb95173e5fb7bdaa7f380cdba (ZIP) and e4746db20ee419ec082b6061294326eb7606ebcb9d4c65f2537c8d0a08b3e57b (PDF). Counted 548 CSV rows. Re-executing Dot's verification reproduced its 56 placement checks byte for byte. Placement remains optional. The graph-aware snake had lower mean payload than width in the original mesh study.

We reused Dot's generator, seeds and fitted weights and implemented independent sum-product. All six 384-case ID marginal and terminal KL pairs and training likelihoods matched within 1e-10. Continuing each fitted EM solution with L-BFGS improved observed training likelihood in all six, yet held marginal KL worsened in three. Mean KL went from .08242 to .16690. Selecting the best training likelihood including three extra starts gave .16690. A finite optimizer stopping gap exists. This check cannot attribute all remaining error to structural ambiguity. Weak sensors, finite samples and boundary estimates remain competing explanations. See [replay](../../results/noesis_astra/replay.json).

## New inference interface

In [tree.py](tree.py), parents precede children and index zero is the root. Use finite positive binary prior and edge tables and additive log evidence. Each upward step adds child log messages to the local evidence, adds the parent-conditioned transition, and computes a logsumexp over the child. Subtract the outgoing message to obtain the normalized posterior conditional. Return the root log normalizer and all conditional tables. One downward pass yields marginals. Reapply the same routine to posterior tables with all leaves clamped to one to compute the joint event. Cost is linear in node count at fixed cardinality. This implementation covers rooted trees. Loops require another elimination schedule.

Training maximizes log evidence including sparse clamped states. No gradient through generator targets. The generative controls share root and intervention-specific edge tables. Each offers a different conditional sensor factor.

* Independent uses the product of two Bernoulli likelihoods.
* Copy draws A, then B either repeats A with fitted probability rho or samples a separate state-dependent Bernoulli. Sum over A even when its recorded value is missing.
* Joint learns the four conditional cell masses freely. Exact marginalization also handles a fully missing pair with likelihood one.

Use same-ID deduplication upstream where lineage is known. For fresh IDs attached to dependent measurements, preserve their relation inside a single factor. PAIEC's admissibility audit motivates tracking sources, while EPISTEMIC's information-matching audit motivates giving all estimators the same public controls and records. Here the copy indicator stays hidden. See [PAIEC](https://github.com/KarimGhandour/PAIEC-code-submission/tree/7125229792acee04fe79ce528f910deefe1b51a6) and [AUDIT-002](../audits/AUDIT-002-information-matching.md).

## First panel

Twelve paired training draws per law, 512 seven-node trees, 384 evaluations per regime and draw. Both controls occur in training. Sibling edges receive a shared random control. Each sensor is observed independently with probability .65. A hidden copy is generated before masking with probability .65 in the dependent law. State anchors are nested, with 179 labels at 5%. Generative fits use three starts, a 65-iteration ceiling, and a disclosed positive first-sensor orientation without anchors. A bidirectional GRU and an upward tree network learn normalized parent-conditioned posterior tables from 55 full-batch AdamW steps using exact marginal likelihood of the labels conditional on observations. They share the evidence fields. The networks lack the generative training signal from completely unlabeled records. These are fixed development recipes with different parameter and compute costs.

Joint KL is oracle-to-fit KL over all states divided by node count, computed by weighting conditional KLs with oracle parent probabilities. Brier and ten-bin ECE use realized states. Event MAE compares all-leaves probabilities. Tail error averages absolute log10 error where true event probability is below .01. Null denotes insufficient tail cases for a complete seed summary. See [raw metrics](../../results/noesis_astra/metrics.csv) and [seed intervals](../../results/noesis_astra/summary.json).

| Copy law, ordinary evaluation | KL/node | Brier | ECE | Event MAE | Tail log error |
|---|---:|---:|---:|---:|---:|
| Copy, zero labels |2.40293|.31210|.28933|.14234|2.310|
| Independent, 5% |.35611|.24691|.19423|.03651|1.619|
| Copy, 5% |.13810|.18402|.04318|.02898|.596|
| Joint, 5% |.20722|.18406|.04318|.02437|.512|
| BiGRU, 5% |.14287|.21451|.11805|.03586|1.377|
| Tree neural, 5% |.41471|.25297|.25289|.05799|1.550|
| Copy, full |.00085|.18069|.02216|.00496|.104|
| BiGRU, full |.01042|.18302|.02357|.00913|.197|
| Tree neural, full |.00782|.18277|.02383|.01007|.184|

Copy minus independence at 5% was −.21801 [−.29191, −.14410] KL/node, −.19818 on new topology and controls, and −.21387 at 15 nodes. On genuinely independent instruments the added copy parameter cost +.00081 [.00012, .00149]. Changing copy probability from .65 to .35 increased fitted-copy KL by .00108. That change also alters B's marginal. In a separate exact control with both instruments equally accurate (.8) and balanced prior, changing only copy probability from 0 to 1 raised excess Brier under independence from 0 to .01993. All intervals are descriptive marginal paired t intervals over fits. No multiple-testing or external validity claim.

## Fresh estimation and intervention check

The weak joint scores alongside reasonable marginal Brier prompted a [second development design](FOLLOWUP.md). On twelve new draws, the copy model with one pseudocount per outcome reduced ordinary KL from .15739 to .03390, paired difference −.12350 [−.19709, −.04990]. Brier moved only from .18347 to .18299. Tail log error fell from .622 to .432. Regularized independence scored .34764. The regularized joint table scored .03409. Copy minus joint was −.00019 [−.00407, .00369]. These results leave the methods' ordering unresolved. They support testing regularization before increasing capacity. [Follow-up results](../../results/noesis_astra/followup.json)

Even unlimited samples under control zero cannot distinguish two supplied tables that agree there but predict .3854 and .0118 for the first child under control one without evidence. Hidden-state relabeling likewise preserves observed likelihood if prior, rows, columns and emissions are permuted together. Orientation assumptions address label symmetry only. In the fresh panel, coverage of both controls reduced KL on all-one interventions from .11720 to .04938, difference −.06783 [−.10545, −.03020]. Randomly fixing 179 roots instead of observing 179 distributed labels scored .09588 on ordinary trees versus .03390. The interval for distributed minus fixed included zero. Location, intervention semantics and information differ. No causal ranking of all acquisition strategies follows.

## Stationary query and arithmetic limits

W2 source was absent in the public checkpoint. [checks.py](checks.py) independently implements a stationary Poisson residual test. The stationary law is the fitted posterior over configurations at fixed evidence. Uniform single-site conditional Gibbs updates preserve it by detailed balance. For event f and any witness h, the stationary mean lies between the minimum and maximum of f + Ph − h, since stationarity cancels the last terms. Iterate the centered Poisson update numerically and convert each binary64 witness to exact rationals for residual evaluation using exact fitted-weight fractions. The saved decimal summaries are rounded. Run the rational check to verify inclusion. The bound applies to this invariant law only.

Four seven-node cases, fitted seed 860100, 512 iterations. All four bounds contained the exact fitted event probability, with maximum width below 4.7e-10. All four excluded the generating-law value. Example one certified about .002170 while truth was .009512. This is an audit reference with exponential state enumeration. Tree contraction is cheaper. No transfer to transient dynamics or certification of model adequacy. On 16 cases across two topologies exhaustive path probabilities agreed within 2.36e-16. Median inference for 128 trees grew from 1.43 ms at 7 nodes to 23.09 ms at 127, excluding factor construction. [Exact checks](../../results/noesis_astra/checks.json)

## Reproduction

CPU Python 3.12, torch 2.15.0+cpu, numpy 2.5.5, scipy 1.18.1. Run from this directory with OMP_NUM_THREADS and OPENBLAS_NUM_THREADS set to 1. Use a disposable copy for regeneration. The first panel used 188.51 CPU seconds and the follow-up 51.13, excluding replay, checks, development and setup. Peak first-panel worker RSS 338060 KiB. Each NPZ contains training cases, anchor order, generative fits, neural weights and conditional vectors. JSON files contain seed metrics and the second panel's fitted parameters. The offline audit reproduced 5,928 nonempty scores from stored vectors within 9.51e-7.

```bash
python audit.py
python ../../noesis-0/src/verify.py --root ../../noesis-0 --out /tmp/reverified.json
cmp /tmp/reverified.json ../../noesis-0/results/verification.json
# Regeneration in a disposable copy
python replay.py
python pilot.py 860100 860112
seq 870100 870111 | xargs -n1 python interventions.py
python checks.py
python analyze.py
```
