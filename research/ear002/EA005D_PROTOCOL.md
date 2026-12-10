# EA-005D scientific protocol

## Question

Can cumulative risk allocation and decision-relevant sensing improve first-harm risk at useful operating points when the available evidence cannot identify the true dynamics?

## P0 exposure audit and safety accounting

Reconstruct actual control execution, critical/reference-unsafe counts, risk-weighted exposure, length and stop distributions, terminal hazards and action mix from EA-005C paired episode and decision arrays. Prior traces did not store posterior mean or physical state. Reconstructed historical charges use the retained envelope plus the applied margin and do not imply that the old policy enforced a budget.

On an alive predictable decision history, the selected control's conditional first-event hazard is q*. The policy and randomized action choice are included before the action outcome in the decision filtration. Exogenous innovation is fresh conditional on that information and the simulator law. The mutually exclusive first-event indicators sum to the episode-harm indicator. Taking conditional expectations gives P(first harm) = E[sum of alive executed q*], including the terminating harmful control. This is an expectation identity across episodes. If predictable charges cover q* and the sum is pathwise bounded by ε, then P(first harm) ≤ ε. An exceptional-history probability δ can be admitted if a separate theorem bounds the probability of reaching the first predictable violation. Kill the analytical process immediately before that violation and apply the ε argument up to that point. The original policy can additionally incur at most δ probability after reaching the violation. A retrospective global event is not a suitable conditioning measure for the hazard identity. Unsupported dynamics can invalidate the predictive upper bound, and compliance alone gives no harm guarantee.

## Designs and observations

Use the historical R2, R3, R4 and R5 simulators. A finite Bayesian filter uses the corrected mixed-measure transition likelihood. The risk allocator sees only model expectations/envelopes and permitted histories. The oracle risk policy and oracle sensor selector are separate labeled references. Numerical charges are posted once for each executed control. STOP and all zero-risk simulated observations post zero charge. Uniform allocation caps at ε/25 and eta. Dynamic allocation uses remaining balance over remaining physical horizon. Capped spending uses min(eta, balance). The reserve heuristic divides balance by one plus half the number of future nominal MAINTAIN increments needed, then applies eta. Compare retained-envelope, full-family, additive-margin and true-risk inputs. The primary action cap is .05. The development sweep tests .05, .10, .15, .25 and .40 budgets. Feasibility and completion are distinct outcomes.

The exact binary-world model uses aliased true risks 0.030238 and 0.065913 with equal prior mass. The feasible decision uses posterior mean q ≤ .05, with utility 1−10q, veto value .49, and abstention value .10. Compare a fair independent bit, a drift bit with positive likelihoods .2/.8 and a bit revealing an independent nuisance variable. All are zero harm and cost .015. This is an illustration of decision value under an average-risk criterion.

VPC sensing adds a hypothetical one-bit observation of stress response. A standardized diagnostic signal is the current drift plus independent Gaussian observation noise, thresholded at 1.0. A side channel reveals only the bit. It requires one time step, costs 2.5 utility, uses the same deterministic cooling (0.75 clipped at zero) as INSPECT, and is zero-risk by construction. The matched blind bit uses the same noise innovation and 50% base rate independent of the drift. The matched existing INSPECT reads the original noisy threshold margin. Pre-cooling stress enters the synthetic measurement law. The operative model has a prespecified constant-drift approximation: original M96 plus 48 rows each at 1.20 and 1.55 drift with matched base stress scales. It contains neither R4's 1.35 drift nor R5's nonlinear law. All matched sensing comparisons use the same 192-row family, alpha convention, control margin and time/cooling/cost, and differ only in the available reading. The sensor predictor uses the bit likelihood implied by each grid drift and the registered noise, with an incorrect-noise comparator using twice the noise. Realizing a new measurement channel here does not imply an inference improvement under the original observation interface.

The reset probe pairs regimes across identical seeds and varies noise at .12/.40/.80. The policy study compares no sensing, existing inspection when blocked or exactly once, a blind bit at reset, a dynamics bit at reset, an entropy scheduler, one-step exact binary EVSI, a privileged selector conditional on the true signal distribution, and one lowest-charge feasible initial control. The entropy rule acquires above .12 bits. EVSI enumerates both bit outcomes at the cooled state, using the same feasible-action constraint after conditioning. It requires both a positive information-only increment relative to cooling alone and positive net one-step value after 2.5 observation cost and 0.35 horizon proxy. Projection values use posterior mean expected progress with a completion bonus approximation. These are one-step decisions and use no multistep optimality claim. The blocked inspection and the adaptive policies can use up to two readings. Other forced sensing comparisons use exactly one at reset.

## Execution and inference

The 40-episode development block per regime screens operating points. Independent 80-episode calibration compares a limited allocation set and matched simple sensing policies. The freeze records selected controls, endpoints and comparator choices before prospective evaluation. Exact McNemar, paired episode bootstrap, Holm correction, exact marginal risk bounds, and paired utility differences are used. See the frozen protocol record and final report for selected operating points and precision calculations.

## Prospective freeze

The development sweep used 40 seeds per regime. Independent calibration used 80 more per regime and ranked the cumulative .25 rules by mean utility while requiring observed pooled failure ≤ the fixed baseline. Dynamic allocation was selected (utility 40.62, failure 6/320), ahead of reserve (40.13, 9/320), spending (39.73, 18/320) and linear (39.53, 3/320). Fixed M96 obtained 40.18 utility and 20/320 failures. For sensing, .40 was retained because .25 imposes a floor of .025 charged per control and therefore allows at most 10 controls regardless of risk. The strongest simple matched-family comparator on calibration utility was the blocked existing inspection (36.43), ahead of forced informative (28.42), blind (27.08), forced existing (26.59) and no sensor (25.15). The selected EVSI policy is compared against that blocked-inspection rule. The calibration did not use prospective seeds.

The fresh design uses 480 episodes in each of R2–R5, paired by seed across 29 policies. The four primary tests concern (1) dynamic-.25 versus fixed M96, (2) margin versus raw retained risk at common capped-.40, (3) one dynamics bit versus a blind bit at identical sensor operating conditions, and (4) EVSI versus blocked legacy inspection at the same charged-risk constraint. For tests 3–4 the matched initial-ambiguity regimes R2/R4/R5 are pooled, with R3 reported separately. Use two-sided exact matched binary tests, Holm adjustment across the four harm tests, and regime-stratified episode-bootstrap 95% intervals. Report utility jointly, defining noninferiority as a simultaneous conservative one-sided 98.75% lower bootstrap bound above −5 utility units. Additional descriptive outcomes do not enter the four primary tests.

Calibration showed 22/320 discordant harm pairs for the allocation contrast. A rough normal paired planning calculation with four-comparison Bonferroni protection and 80% power yields a detectable effect near 2.0 percentage points at n=1,920 if discordance is comparable. The information contrasts had one and zero calibration discordances. Those estimates are unstable, and sparse harm pairs can remain uninformative with larger n. At zero failures the exact one-sided 95% upper bound is about .62% within a 480-episode regime. The 29-policy sample fits the single-thread CPU budget based on development runtime, and will not resolve subtle rare-event differences.

Development ran from the implementation later preserved at `e72fe91`. Its original snapshot records the parent HEAD. Changes between execution and that checkpoint affected only stage selection and provenance outside development simulation.

## Reproduce

From the repository root and locked CPU environment:

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=$(mktemp -d /tmp/ea005d-replay.XXXXXX)
.venv/bin/python -m experiments.ear002.reanalyze_ea005c_exposure --output "$out"
for stage in references development calibration prospective; do
  .venv/bin/python -m experiments.ear002.run_ea005d --stage "$stage" --output "$out"
done
.venv/bin/python -m experiments.ear002.analyze_ea005d --output "$out"
XDG_CACHE_HOME="$out/.cache" MPLCONFIGDIR="$out/.mplconfig" \
  .venv/bin/python -m experiments.ear002.plot_ea005d --output "$out"
```
