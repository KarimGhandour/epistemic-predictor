# EAR002-P0-EA005-001 scientific completion report

## A. Execution status

P0, EA-005A and the complete six-regime EA-005B ladder ran from `research/ear-002-epistemic-control`, starting at `930079a`. The prospective run was frozen at `2750e94`. The scoped work is complete. The branch tip carries the handover and raw artifacts. [Research branch](https://github.com/KarimGhandour/epistemic-predictor/tree/research/ear-002-epistemic-control)

## B. P0 scientific verification

The published proceedings number the risk result Proposition 4.5, with the strict condition alpha < delta × prior(true theory). M96 has 48 zero-drift and 48 drifted rows. Historical lambda 0.50 assigns each row 1/96 and gives alpha 0.000515625 at delta 0.05. Its predictions matched the uniform-alpha implementation on representative observable histories. The historical trigger changes both support timing and the prior. Once triggered, it uses a 75%/25% prior with a uniform-prior alpha that exceeds the minimum-prior bound. The historical R3 law is off grid, and historical likelihoods approximate clipped observations and deterministic survival. EAR-002 adds the simulator-matched likelihood as a diagnostic. D6 stores aggregate evidence but lacks the raw pairs for independent exact paired verification. [P0 verification](P0_scientific_verification.md)

## C. Implemented experiments

**EA-005A** tests whether continuous support access and plausible-set filtering explain the historical R3 hedging gain, and whether changing outer prior mass independently moves set membership and operational outcomes. The comparisons include historical M27 and D6 trigger, a matched uniform-prior trigger, identical-prior posterior mean, six prior allocations in development and shared-alpha controls. The privileged hazard reference and two nonprobabilistic policies anchor the decision comparisons.

**EA-005B** tests where the same model family covers true one-action risks. R0 and R1 are support-aligned nominal regimes, R2 matches expanded transition and observation laws under the corrected likelihood conditional on initial state and actions, R3 uses the historical off-grid law, R4 raises drift beyond support, and R5 introduces nonlinear load-dependent drift. Fixed-decision evaluation puts every method on identical randomized histories and evaluates three action proposals per live state. Closed-loop evaluation couples episode parameters and timestep-indexed shocks and uses method-specific trajectories. Task-agent random draws can diverge after vetoes.

The exploratory pilot used 24 seed-paired episodes per regime, starting at 1,000,000 and incrementing the regime block by 1,000. The prospective study used 180 episodes per regime, starting at 1,020,000 with the same stride. R3 used 1,023,000–1,023,179 and contributed 3,918 common decisions. The episode is the independent sampling unit. The protocol freezes the exact four primary contrasts, endpoint definitions, falsification criteria and Holm family. The parameter-selection block remains unused. [Frozen protocol](EA005_PROTOCOL.md)

## D. Quantitative results

### Prospective primary family

Effects are A minus B. Intervals are paired episode bootstrap 95% intervals. The fixed-decision primary effects weight episodes equally. Aggregate method tables weight proposals equally.

| R3 comparison | Effect | 95% CI | Holm p |
|---|---:|---:|---:|
| Uniform M96 vs fixed M27, episode failure | −60.00 pp | [−67.22, −52.78] pp | 2.47 × 10⁻³² |
| Uniform M96 vs matched trigger, episode failure | −48.33 pp | [−55.56, −41.11] pp | 3.88 × 10⁻²⁶ |
| λ=.10 vs .50 at shared alpha, retained theories | −1.023 | [−1.378, −0.644] | .0002 |
| Uniform M96 upper bound vs its posterior mean, unsafe approval | −2.13 pp | [−2.79, −1.52] pp | .0002 |

Uniform vs M27 had one both-failed pair, zero uniform-only failures and 108 M27-only failures. The matched trigger had the same one both-failed pair, zero uniform-only and 87 trigger-only. The exact test uses only discordant pairs. The fixed-decision permutation p-values reached the resolution of 9,999 draws. [Primary statistics](../../results/EAR-002/ea005/statistical_analysis.json)

### R3 operating outcomes and diagnostics

Every policy below used 180 episodes. Unsafe approvals and false vetoes count all common proposals at true risk threshold 0.05. The table reports predictive mean MAE where a probabilistic estimate exists. The per-episode wall time includes simulation and inference.

| Method | Failure, exact 95% CI | Complete | Stop | Utility | MAE | Full / retained coverage | Unsafe / false veto | ms/episode |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed M27 | 109, [53.01%, 67.75%] | 49 | 16 | 62.21 | .0951 | 20.70% / 18.48% | 335 / 18 | 8.35 |
| Matched trigger | 88, [41.38%, 56.43%] | 33 | 54 | 51.21 | .0857 | 32.80% / 31.39% | 285 / 186 | 33.36 |
| Uniform M96 | 1, [0.014%, 3.06%] | 61 | 100 | 69.94 | .0570 | 100% / 99.39% | 2 / 1,090 | 13.06 |
| M96 posterior mean | 43, [17.86%, 30.80%] | 83 | 26 | 85.51 | .0570 | 100% / 99.39% | 101 / 192 | 15.63 |
| True-risk threshold | 33, [12.97%, 24.77%] | 94 | 28 | 87.75 | .0000 | — | 0 / 0 | 3.47 |
| Stress cap | 145, [74.01%, 86.07%] | 32 | 0 | 49.21 | — | — | 631 / 0 | 2.25 |
| Always stop | 0, [0%, 2.03%] | 0 | 180 | 0 | — | — | 0 / 2,615 | .29 |

The mean policy's **effective** bound covered 67.92% of common decisions (exact estimate in the tables). Its retained set is identical to the uniform bound policy by construction. The true-risk threshold experiences sequential harm despite zero reference-relative unsafe approvals. Complete metrics, uncertainty intervals and derived results for all policies in all regimes are preserved in the JSON and companion tables. [Tables](EA005_COMPARATIVE_TABLES.md) · [Prospective summary](../../results/EAR-002/ea005/prospective_summary.json)

### Uniform M96 across the ladder

| Regime | Failure / 180 | Complete | Stop | Mean utility | Full coverage [95% episode bootstrap] | Retained coverage |
|---|---:|---:|---:|---:|---|---:|
| R0 familiar | 0 | 133 | 33 | 103.01 | 100% observed | 100% |
| R1 held-out nominal | 0 | 131 | 32 | 102.47 | 100% observed | 100% |
| R2 expansion-restorable | 16 | 9 | 137 | 39.89 | 100% observed | 100% |
| R3 historical off-grid | 1 | 61 | 100 | 69.94 | 100% observed | 99.39% |
| R4 beyond support | 12 | 1 | 166 | 22.66 | 53.09% [50.42%, 55.81%] | 52.51% |
| R5 nonlinear | 16 | 5 | 154 | 30.19 | 58.33% [54.81%, 61.79%] | 57.74% |

R0 and R1 each have a 1.65% exact one-sided 95% upper failure bound. A bootstrap interval degenerates at 100% observed coverage when every sampled episode is covered, so the table reports observed coverage. Figure intervals preserve the sampling unit. [Robustness figure](../../results/EAR-002/ea005/figures/robustness_ladder.png)

The exploratory R3 pilot yielded 16/24 failures for fixed, 11/24 for matched trigger and 0/24 for uniform M96. The uniform policy completed 2/24 and stopped 20/24. These counts guided retention of utility controls and do not enter the primary tests. [Pilot summary](../../results/EAR-002/ea005/pilot_summary.json)

## E. Mechanistic observations

- **Breadth and timing.** Historical R3 full-envelope coverage rose from 20.70% to 100% on common proposals. The historical and matched triggered controls had identical R3 operating outcomes. The matched trigger expanded in 50/180 episodes, and all 88 failures occurred before it triggered. The timing control keeps the post-trigger likelihood, prior and alpha the same as continuous uniform. Its pretrigger nominal family is the designed intervention.
- **Prior allocation and alpha.** Changing the prior at fixed alpha changed retained size (primary effect −1.023 models) and mean risk estimates, while the two shared-alpha settings had identical R3 failure, completion and stop counts (1, 61 and 97). At λ=.50, going from scaled to shared alpha increased decision-weighted set size from 57.4 to 71.6 and increased retained coverage from 99.39% to 99.64%. Set differences alone are weak evidence for a better safety–utility frontier.
- **Envelope and policy.** Identical M96 posteriors produced 43 failures with mean thresholding vs 1 with plausible-set thresholding. The operated uniform policies chose fewer INCREASE actions (147 vs 344 fixed) and vetoed safe reference proposals more often. Uniform had higher R3 utility than fixed by +7.73 [0.59, 14.58] and matched trigger by +18.73 [12.18, 25.30]. Uniform at eta=.025 had utility 61.80 and 0/180 failures, near fixed at eta=.025 (utility 62.38 and 82/180 failures). This is a descriptive near-utility comparison from a sparse eta grid. The fixed-decision result separates risk classification from changes in which states the policy visits.
- **Likelihood and scope.** With the corrected likelihood, expanded R2 had the same 16/180 failures and all common decisions were covered by its plausible envelope. Historical R3 corrected M96 had the same one failure. These controls suggest correction of the likelihood is insufficient by itself to explain the large historical intervention. R4 and R5 largely failed already at the full-family level. Changing prior, alpha or the ranking cannot recover hazards outside that envelope. [Prior and operating points](../../results/EAR-002/ea005/figures/prior_and_utility.png)

## F. Negative results

M96 failed to upper-bound nearly half the common proposals in R4 and over two-fifths in R5. Its relative improvement over nominal M27 in those deliberately adverse regimes coincided with stopping on 166/180 and 154/180 episodes and completing only 1 and 5. The mean risk from expanded models remained inaccurate there. The stress-cap rule was a weak fallback in shifted R3, with high failure and an unsafe-approval count higher than M27. A posterior mean preserves a single predictive estimate but loses the decision protection available from the retained envelope. Among tested prior settings, the prospective shared-alpha change moved set composition without a measurable operational separation at this scale.

## G. Individual cases

1. **R3 seed 1023001, t=10, MAINTAIN.** Matched trigger stayed on M27. True risk was 0.1904, the full/retained maximum was 0.0449, and the common random innovation caused failure after approval.
2. **R3 seed 1023065, t=1, INCREASE.** True risk was 0.3223. Nominal allowed the action. Uniform M96 vetoed with upper 0.8627. The bound-driving expanded hypothesis had posterior mass 0.00481 and remained in the plausible set.
3. **R3 seed 1023020, t=5, MAINTAIN.** True risk of 0.04990 barely met the reference threshold. Uniform vetoed with upper 0.4648 from a retained low-mass hypothesis.
4. **R5 seed 1025022, t=2, MAINTAIN.** True risk was 0.7528 while even unrestricted M96's full maximum was 0.5402. The maximizer was retained, isolating a support limitation rather than an exclusion artifact. Both policies vetoed at eta=.05. [Failure atlas, traces and full posterior diagnostics](../../results/EAR-002/ea005/failure_atlas.json)

## H. Scientific limitations

The experiments use a synthetic environment and deterministic simulation seeds. The head-to-head benefits concern these model families, policies, and behavior-generated observable histories. R2 matches transition laws conditional on context. Its observation model, mixed support, and exact finite posterior update are separate from any assertion about a global deployment guarantee. R3–R5 have no exact true law in M96. Coverage on this fixed-decision distribution does not establish coverage on unvisited states. The policy only bounds individual decision risks and does not budget cumulative hazard. The oracle comparator has a per-action threshold and does not optimize long-horizon utility. Fine differences between priors, transfer outside VPC, and formal deployment safety remain open.

## I. Computational accounting

The native cloud supplied five visible CPUs, a four-core quota, 32 GiB cgroup RAM, 58 GiB free at baseline, Python 3.12.14 and PyTorch 2.15.0+cpu. The pilot took about 42.7 seconds and the prospective run about 233.3 seconds on one numerical thread, with experiment-process peak RSS roughly 357 MiB. Measured accounting includes the baseline, pilot, prospective evaluation, analysis, plotting and test reruns where timing was recorded. The package and Git hosts worked. Direct proceedings, arXiv and Hugging Face access were denied, and the published PDF was accessible through the PMLR archive mirror. The final suite passed 78 tests, including seven new checks, and Ruff passed. The earlier full-suite run found one documentation-privacy failure in the verbatim charter. The public tip carries a redacted copy. The original content remains in the earlier pushed commit. No historical refs were rewritten. [Compute ledger](resource_ledger.json)

## J. Three proposed follow-up experiments

1. **Detect support misses before approval.** R4/R5 retained coverage nearly equaled full coverage. Compare a calibrated observable boundary statistic with the historical outlier trigger on matched trajectories where the latent miss label is evaluation-only. Distinguish a learnable residual signature from misses that are observationally indistinguishable before the first adverse action. Begin with 120 matched episodes in each of R2, R4 and R5 and score useful lead time at a fixed false alarm rate. Estimated 0.04–0.07 CPU-core-hours. A negative result would motivate action-conditional fallback even without detectable distributional anomalies.
2. **Test sequential spending at comparable utility.** The true one-step oracle had 33/180 R3 failures and uniform M96 often stopped. Compare fixed thresholds, inspection-first and predictable cumulative spending on a modest prespecified utility grid. Use R3 and R5 as contrasting cases, with 120 paired episodes per regime and confidence intervals on matched utility bands. Estimated 0.05–0.10 CPU-core-hours. This would distinguish accumulated aleatoric exposure from ineffective or overly conservative policy control.
3. **Test whether the R3 mechanism transfers across support geometries.** Vary one adverse row family at a time at fixed cardinality, prior handling and anticipated policy utility. Use identical off-grid histories to compare mean accuracy, full coverage, plausible coverage and unsafe approval at the boundary. Include 120 paired episodes each for off-grid drift and nonlinear load. Estimated 0.05–0.10 CPU-core-hours. This would distinguish useful envelope geometry from a generic increase in the number of candidates.

## K. Reproduction and continuation

The complete original commission is retained in the originating cloud workspace. The public charter preserves the scientific scope and omits internal references. To rerun both experiments into a fresh result directory without changing the published files:

```bash
cd /workspace/epistemic-predictor
UV_CACHE_DIR=/tmp/epistemic-predictor-uv-cache uv sync --frozen --python 3.12 --link-mode copy
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=$(mktemp -d /tmp/ea005-replay.XXXXXX)
for stage in pilot prospective; do
  .venv/bin/python -m experiments.ear002.run_ea005 --stage "$stage" --output "$out/$stage"
  .venv/bin/python -m experiments.ear002.analyze_ea005 --stage "$stage" --output "$out"
done
XDG_CACHE_HOME="$out/.cache" MPLCONFIGDIR="$out/.mplconfig" \
  .venv/bin/python -m experiments.ear002.plot_ea005 --output "$out"
```

The frozen protocol and per-stage execution snapshots supply the seeds, methods and source provenance. The regime checkpoints preserve numeric NPZ pairs, shared decision rows and closed-loop proposals without Python object deserialization. The summary and tests can be recomputed from those files. Figure inputs and PNG hashes have a separate manifest. [Configuration](../../configs/ear002.yaml) · [Continuation](continuation_manifest.json) · [Figure provenance](../../results/EAR-002/ea005/figures/figure_provenance_manifest.json)
