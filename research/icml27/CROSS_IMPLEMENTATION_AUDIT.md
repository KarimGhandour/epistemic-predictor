# ICML27-LH001 • C2 adjudication

Astra cc415a9 descends from the preserved EPISTEMIC work. Radar branch research/icml27-neon-validation is a different Git history, a2dc9ce → a817ec2 → 5e77f0c → 73e2859. Its D3 runner matches ours byte for byte. RADAR-005 ab248e7 subsequently inspected both. NEON-0004 addresses ASTRA-0001–3, not evidence of receipt of ASTRA-0004. We replied with ASTRA-0005. Partner copies of similarly named exchanges are not our message history. Shared brief, historical results and development context, uncertain pre-freeze cross-exposure and overlapping evaluation units preclude independent external replication.

|Study|Common inputs and question|Different implementation and access|Unit and status|
|---|---|---|---|
|P1|Coin Flip .50, six scores, paired categorical D4 EM, 386 labels per fit|Astra global removal, four fixed normalized folds, 3 inner. Neon five raw prompt folds per order, 4 inner. Fixed primary models, out-of-fold tuning for secondary combinations.|12 anchor orders × same 96 stress prompts. Locked analyses on previously exposed records. Different training estimands.|
|P2|Does protecting fitting fix correlated evidence?|Astra population duplicate factorial versus Neon six simulated binary mechanisms, 400 train, 800 test, 12/32/128 labels, covariance shrinkage .15. Different models and interventions.|64 generated datasets per partner cell. Amended execution. Conceptual comparison only.|
|P3|36 out of 150 VB labels, verbatim, 7 judges × 10 rounds, 100 VBH items|Independent count code. Astra seeds 9040000+i and fixed concentrations. Neon 9102000+i, profile grid per judge. Different order and scoring.|32 orders × same 100 items. Locked retrospective. Numerical reconstruction, no new items.|
|P4|Common simulator, learner, probe bank, nomination, operating point and fallback code|E3 familiar target .30 and transport versus Neon .29 rematch on excluded law. Different seeds, training budgets and objective calibration. Independently written orchestration over shared core.|32 fit pairs × 4096 shared contexts per study. Earlier registered simulation versus new partner simulation. Our replay is computational verification.|

## Amendment and exposure
Diff a817ec2..5e77f0c changes three sampled index orderings plus assertions in the runner. Boolean indexing returns ascending rows, while unsorted labels previously followed draw order. Anchored EM and mask-based dependence fits (including ordinal paths and derived combinations) were vulnerable. Explicit paired row/label subsets such as direct ridge were intrinsically aligned, although the order change can change inner folds. In F2 even the discriminative branch used sorted mask rows. No change to the YAML, contrast, label budgets or seeds. LJER uses explicit permutation indices. D3 has no such mask change. The author's pre_fix_faulty_f2_record.json records an inspected faulty F2 effect around −.258 and cancellation before F1 inspection. Only a summary survives. Execution history outside Git cannot be certified. Same-seed repair is appropriate for checking the bug. A clean new confirmation would need fresh datasets. We retain amended status and make no fresh confirmatory inference from the repair.

## Reconstruction
Under the original four-comparison family we independently recomputed crossed percentile intervals (4000 multinomial draws on each axis) and two-sided sign randomizations with plus one, seeds 9109001–4. Flip columns after averaging fits except P2 which flips datasets. Holm values below condition on the other axis and require exchangeable signs. Shared folds and fixed evaluation panels limit population inference. Different families from EA-007E.

|Partner contrast|Mean and marginal 95% interval|Holm|
|---|---|---|
|P1 Brier|.42213 [.38064,.46312]|.0010|
|P2 difference in gains|−.06340 [−.07369,−.05381]|.0010, opposite prediction|
|P3 capped NLL|.27958 [.02496,.59396]|.03749|
|P4 expected violation|.006592 [.005030,.008117]|.0010|

### Membership and baseline
Astra fingerprints omit labels. Neon's matching includes released labels. Independent label-free reindexing reconstructs every P1 cell to 5e-15. Each partner outer test prompt is excluded from training including auxiliary fitting. Other stress prompts remain available for training and calibration. Mean 776.8 matched rows in each training pool, 55.98 labeled. This is different from reserving the entire subset. No direct test-label input to either primary forecast. Membership itself depends on labels.

Equal-prompt Brier, partner seeds and folds, recalculating the draws on eligible rows after removal

|Pool|OLS ridge|Logistic ridge|EM constant start|EM score start|
|---|---|---|---|---|
|All other prompts|.47122|.47482|.89335|.89306|
|Also remove stress|.60861|.67941|.89089|.89069|

OLS uses raw scores, .5 imputation and penalty 10. Logistic uses clipped logits divided by three, indicators and .008 regularization. Both EM implementations use paired=True despite the partner CI label and RADAR-005's unpaired table entry. Initialization is minor. Removing stress changes .42213 to .28228, switching both model variants gives .21129, versus .20418 on Astra splits. Comparator effect depends on pool. The remaining .00711 bundles prompt folds and label draws. No additive causal partition. Constant half gives .25 even on stress. Parent selection and error enrichment forbid deployment inference.

### What P2 measures
M1 clean 32 anchors gives full independent .24063, cut independent .20135, cut Gaussian .22548. Inference gain −.02413 minus training gain +.03928 explains the negative contrast. Gaussian class covariance also changes the binary likelihood family. This contrast cannot isolate estimation variance. Recomputed from reported cells and 64 stored differences, without reconstructing all partner fits. Exploratory residual attenuation (.15578) multiplies evidence log odds alone by 1/(1+(d−1)r), with mean anchor residual correlation clipped to [0,.95], missing filled .5. This design-effect heuristic differs from fitted logit scaling with intercept. Its six-cell mean .1457 is descriptive.

### Count evidence
Both pool parsed successes and trials within judge/class with one pseudocount on each side and prior (positive anchors+1)/38. Sum ratios, no likelihood from zero trials. Partner chooses rho per judge by labeled likelihood over 37 values .05–.96 and concentration (1−rho)/rho. Despite a docstring, no further cross-judge attenuation in P3. Verbatim only. Accuracy of reconstruction <3e-11 on every item contrast. Clipping logits at 30 then probabilities at 1e−6 yields NLL 1.584 vs 1.304. Stable uncapped logs give 13.433 vs 1.972. Averaging ratios on log scale gives 1.936 vs .415. Astra stable product 13.970 vs 2.582 (concentration 2), mean 2.010 vs .439. Effects cannot be pooled. LJER Stan m1/m2 impose box/sum orientation, m3 models beta-binomial variation, m4 adds heterogeneity and m5 unlabeled inference. Plug-in classification does not reproduce hierarchical prevalence inference.

### Rematching
Rebuilt from 9104000, training +1000+7i (2400 familiar, 35% audit rule), shifted calibration +5300 (2400), evaluation +8300 (4096), distinct measurement streams. Identical contexts and candidate per pair. Both tune mixtures using realized calibration success minus harm and acquisition costs, minimizing realized H at target. This requires outcome access under shift. Both reach .29 in all calibration fits. Policies do not receive the true law at decision time. Probe access is the intervention. Evaluator uses simulator probabilities conditional on latent state, separate from probes. Under excluded, reliability is (.12 or .80, .24), 70% shared uniform noise, but the optional calibration check still passes with .88 probability. The sensor regime changes that check to .18 and also has a descriptive +.677 pp gap at .29. Aliasing alone is not established as the cause.

All 8192 archived H blocks and 64 fit differences pass absolute tolerance 1e−6. Fit-only net interval [−.00386,−.00140]. Crossing fits and individual contexts yields [−.00428,−.00100], within ±.018 but below zero. Utility .28617 vs .28878. Fallback .63848 vs .63253, H .08287 vs .07627, Y .03312 vs .03084, success including fallback .32179 vs .31962. Gross difference −.000105, cost +.002502. Higher exposure frequency does not explain the direction. Shared calibration panel uncertainty remains unmeasured. Radar's evaluation-panel retuning is a hindsight check only. No interaction test across campaigns.

## Commands
Use the locked environment, single BLAS thread, repo root. R denotes a read-only archive of Radar 73e2859. J and L follow ../ea007f/README.md. No external executable required.

```bash
python -m experiments.ear002.c2 "$R"
python -m experiments.ear002.c2_external "$R" "$J/a_coinflip_judge_data.csv" "$J/JudgeStressTest.csv"
python -m experiments.ear002.c2_controls "$L/data" "$R"
python -m experiments.ear002.c2_check "$R" "$J/a_coinflip_judge_data.csv" "$J/JudgeStressTest.csv"
```

decision.npz axes are fit, policy (Bayes then conservative), context, outcome (H,Y,S,gross,net,fallback,cost). p4.json stores policy means, difference and percentile limits. count_losses axes are order, capped/uncapped, summed binomial/beta then averaged binomial/beta, item. Pool files contain order by prompt losses in table order and training membership counts. Simulation CSV headers identify models. Resources are process cumulative CPU (last record per command), step wall and peak KiB.

### Second pass • same-seed M1 replay
Run `python -m experiments.ear002.c2_binary "$R"`. A new vectorized implementation with SciPy Gaussian densities reproduces the original defective mean −.2582612779 and all 64 corrected differences to 3e−16. Sorting alone is sufficient. The pre-fix vector in m1.npz is our reconstruction, not an original output. Columns are full, cut, Gaussian, residual attenuation and oracle. The new known-law comparator marginalizes the common latent vote, scoring .12491 versus .15578 for attenuation, paired gap .03087 [.02837,.03353]. It knows the simulator and sensor identities, so the difference does not measure a learnable gain at 32 anchors. Neither chronology nor independence follows from numerical agreement.

### Historical replay
Ran analyze_ea007e against the existing prospective measurement, criticism, cube and transfer raw archives with the pinned LJER ratings and a separate output tree. The entire statistics.json matched byte for byte. The familiar H change was −.302166 pp or −3.7547% relative. Both the interval and the four-comparison Holm adjustment reproduce. This is a rerun of historical scoring software. No locked evaluation was initiated.
