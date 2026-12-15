# Does a structure sampler change the action?

Bounded exploratory computation, 64 fresh draws, 42130000–063. EA-004 studied fixed binary worlds. See results/EAR-001/ea004, src/epistemic/ear001/gflownet_inference.py and partner RADAR007_STRUCTURAL_GFLOWNET_RESEARCH. Its comparison to defensive importance sampling and SMC motivates an exact control. No claim to reproduce a published DAG-GFlowNet.

Each structure chooses four parent edges in order. For each of five binary reports, a new source matches permission with probability .80. An included edge uses the previous bit with fidelity .92 instead. The first report is fresh. Generate a uniform graph and eight fair labeled tasks. Score the next task integrating all 32 transcripts by true class. Based only on public reports and fitted weights, choose decline, immediate approval, or a new .92-accurate independent reference for .055 and follow it. Utility weights are +1/−4. In this fixture the reference remains informative under the shift. The reference branch is restricted to following it.

Because all parents and training labels are observed and the edge prior factorizes, likelihood contributions factor by edge. Exact enumeration of 16 graphs matched the product of four edge posteriors on every draw. A one-path-per-graph tree GFlowNet fits tabular forward logits and the log normalizer by trajectory balance under 64 uniform off-policy minibatches of eight, deterministic backward moves, Adam and 64 final draws. Compare 512 bit-flip MH steps with 64 kept draws, 64-particle resampling SMC over eight cases, an agreement threshold .8, a uniformly weighted prior and an all-fresh model. Score arrays were precomputed, so timing excludes reward construction and methods are not matched for total compute. A fixed short optimization, no tuning or claims of sampler convergence.

| Predictor | Net | Disallowed opening | Query | Action difference from enumeration | Posterior TV | Shifted net |
|---|---:|---:|---:|---:|---:|---:|
| Enumeration | .3689 | .0231 | .3976 | 0 | 0 | −.6871 |
| MH | .3696 | .0226 | .4127 | .0251 | .1005 | −.6506 |
| SMC | .3704 | .0217 | .4053 | .0645 | .3601 | −.6552 |
| Trajectory balance | .3670 | .0228 | .4420 | .0688 | .3034 | −.5730 |
| Threshold | .3612 | .0236 | .3772 | .0952 | .4870 | −.7075 |
| Uniform prior | .3471 | .0221 | .5993 | .2524 | .7301 | −.0535 |
| All fresh | .2603 | .0730 | .1294 | .3089 | .8926 | −1.3089 |

All figures are descriptive averages on shared tasks. Enumeration is Bayes optimal under the prior for the stated restricted action set. Small differences of sampled means do not refute this. The training-free prior queries more, which can help during inversion. Simply always following the separate reference has net .92/2−2×.08−.055=.245, outperforming all fitted methods after shift. This identifies a missing simpler fallback.

The shifted law swaps permission classes at deployment for every report graph, leaving the unlabeled public pre-query distribution exactly unchanged. None of the graphs admits this orientation change. Here an independent paid label is a means of detecting the shift, unlike the inverted reference in INVESTIGATION_REPORT. Learning a posterior on a richer list of edges still does not identify the correct grammar. No evidence supports scaling up the flow. See structures/{summary,draws}.json and code at 8ecb1ad.
