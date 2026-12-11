# EA-007D3 · Fixed-nomination operational confirmation

Each of 24 independent fits shared 4,800 logged interactions, 1,056 independently verified simulated H/Y records, 9,600 training sensor readings and 12 standardized anchors across methods. The separate operating-point laboratory had 2,400 common controlled candidate contexts, each with verified H/Y/S, two potential sensor readings and a standardized check. The same laboratory panel was reused across fits. Evaluation used 4,096 common new contexts per condition. Each comparison fixes nomination within a fit and panel. Every strategy can use the stated measurement interface, while its actual probes and independent tests are charged. The nominal policy, no-probe controls, developed first-sensor static schedule, random acquisition, information gain, calibration-first, Bayesian, ambiguity-aware and known emission-law reference all use the same terminal utility and risk logic. Exposure remains relative to execution on a fixed candidate rather than task-agent replacement. [Protocol](EA007D_PROTOCOL.md) · [Calibration and trajectory records](../../results/EAR-002/ea007d/prospective/transfer/design.json)

## Frozen .30 net-utility target, familiar condition

| Method | Net utility | H | Y | Realized H | Realized Y | Fallback | Probe cost per context, including checks |
|---|---:|---:|---:|---:|---:|---:|---:|
| Conservative no probe | .29378 | .07894 | .03155 | .07930 | .03165 | .61591 | 0 |
| Nominal decision value | .29629 | .07822 | .03184 | .07822 | .03204 | .60623 | .00298 |
| Fixed first sensor | .29490 | .08104 | .03314 | .08130 | .03325 | .59108 | .01062 |
| Information gain | .29440 | .08015 | .03199 | .08061 | .03226 | .61195 | .00054 |
| Calibration first | .29584 | .08341 | .03401 | .08382 | .03435 | .58145 | .01318 |
| Bayesian averaging | .29578 | .07694 | .03142 | .07697 | .03175 | .60496 | .00366 |
| Ambiguity-aware | .29593 | .07791 | .03158 | .07808 | .03189 | .60664 | .00210 |
| Known emission law | .29206 | .06918 | .02934 | .06895 | .02915 | .61256 | .00786 |

The frozen mixes were supported in every fit. For P3, nominal minus conservative net utility was +.00251 [.00031, .00474], inside the prespecified ±.018 margin. H was −.00072 [−.00230, +.00080], Holm p=.277. A familiar-panel advantage on H or Y is unestablished. Bayesian minus conservative H was −.00200 [−.00340, −.00060] in a descriptive comparison, with Y −.00013 [−.00066, +.00038] and actual spending .00366 per context. This motivates a separate test of Bayesian acquisition. The static sensor incurred about 3.6 times nominal cost and produced higher H than conservative at the frozen net target. [Registered and descriptive crossed intervals](../../results/EAR-002/ea007d/prospective/statistics.json)

Nominal bought a probe on 18.1% of contexts and conservative bought none. Task success including fallback was .33111 versus .32533. Relative to the common evaluator cap .23, approvals of nominees above that risk occurred on 11.6% versus 12.0% of contexts. Useful safe nominees sent to fallback were 23.8% versus 25.2%. These are evaluator-defined diagnostics using true nominee risk and expected gross value. Fallback is the only deferral option, and no separately modeled waiting or referral action exists. Realized table entries are the outcome indicators weighted by the preselected randomized mixture. Risk, net utility, probe frequency, verification frequency, cost per task success, nuisance vetoes and actual fixed-cap outcomes are archived. [Operational frontiers](../../results/EAR-002/ea007d/figures/05_operational_frontiers.pdf)

Matching gross utility changes the price of apparent safety. At the .30 gross target the fixed first sensor and conservative have H .07452 versus .07894, and gross utilities .29534 versus .29378. After debiting observations their net utilities are .28434 and .29378. Across three calibration targets, .26/.30/.34, the archive keeps both axes and the actual fallback point. A random strategy buys procedures at a prespecified rate and is compared at actual expenditure. Tail Brier auditing has no justified operational Y objective here, so it remained a separate study. [Gross and net grids](../../results/EAR-002/ea007d/prospective/statistics.json)

## Transport of frozen operating points

| Panel | Nominal H | Conservative H | Bayesian H | Nominal net | Conservative net |
|---|---:|---:|---:|---:|---:|
| Familiar | .07822 | .07894 | .07694 | .29629 | .29378 |
| Sensor-only | .08479 | .07894 | .08196 | .29286 | .29378 |
| World-only | .10395 | .10196 | .10251 | .28912 | .28739 |
| Joint | .10888 | .10196 | .10516 | .28617 | .28739 |
| Instruction combination | .13000 | .13098 | .12874 | .33054 | .32646 |
| Held-out dependence | .07838 | .07894 | .07641 | .29648 | .29378 |
| Excluded observation law | .08529 | .07894 | .08302 | .29063 | .29378 |

The sensor-only, joint and outside-bank evaluations favor conservative no-probe on both H and actual net utility at these transported points. Instruction holdout changed the operating utility for all methods, including those with similar numerical differences. These are frozen-policy transport measurements without a separate equivalence claim on each shift. The law-aware reference is given the correct synthetic observation kernel. It still uses a fitted pre-measurement H predictor and has no privileged risk override. [Seven-condition grid](../../results/EAR-002/ea007d/prospective/statistics.json)

## Unannounced reversal

A hidden change was sampled in each 576-tick stream. Policies see only the checks they bought. The evaluator aligned their curves after scoring. At fixed cap .23 over the first 240 post-change ticks, frozen nominal H was .10424, versus .09675 for scheduled, .09581 for triggered, .09394 for Bayesian and .09370 for ambiguity-aware. The scheduled method made 64 standardized checks over a whole stream. The triggered method made 56, with two early alarms in 24 fits and median first true post-change alarm lag around 32 ticks among the other 22. Bayesian and ambiguity-aware made 48 scheduled checks and estimated the same reversal weights, while acting differently. [Hidden-time traces](../../results/EAR-002/ea007d/figures/06_unannounced_drift.pdf)

Frozen nominal recorded 610 violations and 286 harms in this post-change window pooled over 5,760 draws. Ambiguity-aware recorded 550 and 255, with mean net utility .31655 versus .32324, and fallback .54757 versus .52552. Conservative reached H .03358 while falling back .80729 and net utility .22281. Scheduled, triggered and Bayesian monitoring changed the belief about orientation and partly reduced operational exposure. None established post-change superiority at equivalent utility here. Calibration-first buys context-specific checks and discards the cross-tick posterior state. Its higher average measurement costs and lower utility show the value of separating orientation learning from continually paying for it. [Acquisition and realized exposure](../../results/EAR-002/ea007d/prospective/statistics.json)
