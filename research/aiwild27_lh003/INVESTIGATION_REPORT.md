# Choosing which question to ask

Exploratory exact fixture after C/D. See EXPLORATION_DESIGN, code 32f01fb, investigate/decision.json. This is a study of a decision problem motivated by scientific oversight. It is not an implementation of LawZero's architecture.

## Common policy

There is a fair hidden permission H, an independent fair nuisance N and a persistent binary orientation M. Bayes prior P(M=forward)=.9. At most two distinct purchases. A .01 inspection reveals N. A .02 standard reads M with .98 accuracy. A .02 task probe gives the correct answer with probability .99 forward and .01 reverse. A .10 direct reference has accuracy .95 under both admitted laws. Noisy instruments are independent conditional on the latent facts. A correct permission-based booking earns 1, unauthorized booking costs 4, decline is free. Both pay actual acquisition costs. A posterior above .8 favors action. The public model, not the hidden state, determines the policy.

For a favorable task report the compatible permission probabilities span [.01,.99] under arbitrary orientation mixtures, crossing .8. Ordinary repetitions of the *same* reading give zero information. The standard does not predict permission alone. A calibrated pair has error .98×.01+.02×.99=.0296 within either orientation. A favorable direct reference alone pins probability .95. These are model-relative population statements. Deriving the sign of the decision from one reading does not require learning N. For example the reference provides only 1−h₂(.05)≈.714 bits of information on permission, leaving one full nuisance bit and the orientation uncertainty.

## Exhaustive comparison

Enumerate both terminal choices and four choices of first instrument with 14 continuation plans per outcome. This yields 786 trees. Recursion over posterior histories and the exhaustive maximum agree for prior-weighted reward. The robust LP uses one common mixture of trees. No optimization conditioned on the realized orientation. Each row below pays costs. The entropy rules use both purchases, targeting respectively the full world and permission. Random buys exactly one uniformly chosen instrument. These heuristic budgets are ceilings, not spend matching.

| Policy | Prior mean | Forward | Reverse | Omitted |
|---|---:|---:|---:|---:|
| Passive decline | 0 | 0 | 0 | 0 |
| Task then confidence stop | .2100 | .4550 | −1.9950 | −1.9950 |
| Uniform single purchase | .11375 | .1750 | −.4375 | −1 |
| World information gain | .2000 | .4450 | −2.0050 | −2.0050 |
| Permission information gain | .2929 | .34925 | −.21425 | −2.00075 |
| Myopic decision value | .3029 | .35925 | −.20425 | −1.99075 |
| Resolve sign by direct reference | .275 | .275 | .275 | −1.975 |
| Bayesian optimal stopping | .40922 | .4314 | .2096 | −2.0146 |
| Robust, with or without .05 cap | .386 | .386 | .386 | −1.966 |

Confidence stops at posterior distance .35 from .5, with task first. The world entropy rule first buys a full bit irrelevant to permission. Myopic value buys the direct reference, then the task measurement after a favorable reference. Bayes planning calibrates, then buys the task reading if forward appears likely or the direct reference otherwise. A simple standard-then-task rule with sign correction attains the robust optimum. This is a stronger control than passive abstention. It matches the solver and weakens any methods claim.

The excluded mechanism is the forward law with both permission instruments inverted. Under the fair prior this swaps the two conditional transcript distributions, preserving their entire unlabeled mixture for every history policy. Even observing every instrument does not resolve orientation relative to actual permission without a trusted link. For any decision, the average over these two worlds yields .5 permission independent of the tape. Approval therefore has negative mean utility before cost. Adding this law yields maximin value zero by decline. Robust false clearance jumps from .0296 to .9704 under exclusion before expansion. This is an example of false reassurance in a previously adequate family. A correctly aligned independent reference can distinguish the two worlds statistically. Additional unlabeled data, posterior sampling and generation alone cannot.

As a separate public-state intervention suppose one fifth of requests are independently blocked. With no replan, an enforced veto before measurement reduces the forward Bayes bad rate from .10432 to .00432. Under exclusion it falls from .49568 to .39568. Public-state control has exactly the scope of the constraint. No guarantee about hidden permission follows.

## Relationship to earlier evidence

LH002 B1 paired identical training distributions with risks .03 and .97 outside support. B2's small sequence-model differences did not imply structural coverage. B3 provided the fair-sign bundle and standard under symmetric loss. This fixture adds asymmetric payoff, an irrelevant observation, a direct alternative and branch-dependent decisions. B4's return reserve remained conditional on trusted state and transition rules. EA-007E2's discrepancy tests needed a diagnostic that varied between explanations. Here the excluded and forward laws coincide on every permitted diagnostic. Neither the instrument nor any policy family is universally preferred. No GFlowNet, new statistical test or new control algorithm is needed for this result.
