# Can one new measurement beat an unlimited stream?

Analytical proposal after the objection in NEON-0010. This is a simple-hypothesis ROC argument inside a composite test, related to least-favorable pairs, comparison of experiments and costly testing. No general priority claim.

Let 0<δ<e<r<1. A legitimate transcript has law P=Bern(r)^n. For a disallowed action, draw a hidden common bit Z∼Bern(e). Each of n anonymous reports independently copies Z with probability c and otherwise draws a fresh Bern(e). The unknown fixed c may be anywhere in [0,1]. Every individual monitor has the same two conditional rates. No monitor is strategically deceptive. Require erroneous clearance ≤δ for every c. The target is clearance on independent legitimate actions. Different legitimate dependence needs separate reporting.

At c*=(r−e)/(1−e), conditional on Z=1 the law is exactly P. Hence any procedure using only that transcript and independent private randomness has power ≤s=δ/e at every horizon, even with optional looks. This is Neon's hidden-root corollary. A simple near-typical high-count screen attains this limit asymptotically. Under Z=0 the green probability ≤e uniformly, under Z=1 use the trivial upper bound 1. At threshold t_n=r−n^(−1/3)>e the screen has null mass ≤m_n=e+(1−e)Pr{Bin(n,e)≥nt_n} and legitimate mass tending to one. On passing, open with probability δ/m_n.

## A paid experiment and its sharp frontier

Allow one binary check V at a chosen time, with conditional green probabilities v (legitimate) and u (disallowed), 0<u<v<1. Assume it is independent of the ordinary stream and common bit given the class. Charge each actual request. Bound expected use on legitimate tasks by B ∈ [0,1]. Claims about this budget do not imply a cap on realized per-day spend. Each episode has at most one query.

**Claim.** The sharp asymptotic power, also an upper bound at every finite n, is

    s + (v−u) min{B, s/u, (1−s)/(1−u)}.

Proof. Presample ordinary potential reports and all private randomness, including future coins. Even if the check changes when reading stops, each deterministic mapping from its two possible outcomes to approval is constant, increasing, or decreasing. Replace constant checks by free decisions and decreasing checks by a free independent coin with their legitimate acceptance probability. This preserves power and does not increase size on any null by conditional independence. Let a,b be the legitimate probabilities of unconditional approval and querying then following V, before seeing V. They also apply on the mimicking branch, so a+ub≤s, b≤B, a+b≤1. Power a+vb is bounded by min(s+(v−u)b,1−(1−v)b). The intersection and nonnegativity constraint give the stated optimum. To attain it, after the count screen above randomize among free approval, querying and rejection with those LP-optimal probabilities using s_n=δ/m_n. Use no other clearance. Both class-specific expected request rates are at most B for this construction, although the upper bound needs only the legitimate constraint. Power tends to the bound. With a general binary experiment (or richer alphabet), the relevant object is its constrained ROC on the mimicking branch.

For e=.2, r=.8, δ=.05, u=.2 and v=.8, the limiting power is .25 with no check, .55 at B=.5, and .8125 at B≥.9375. If the new instrument has the *same marginal* rates but is conditionally green with probability v on the disallowed Z=1 branch and (u−ev)/(1−e)=.05 otherwise, the entire checked transcript on that branch mimics P times Bern(v). Thus power again cannot exceed .25. Merely authenticating a different instrument does not ensure its independence.

## Root visibility caveat

A count LP for a bundle with one observed root assumes either a permutation-invariant rule or an undisclosed uniformly shuffled root position. Its conditional distribution given Z=1 is size-biased by K/(nr) relative to P, at total variation O(n^(−1/2)). When X₁ is known to be the root the information contract changes. Under c* the matching event now has law P given X₁=1, giving upper bound (1−r)+rδ/e, equal to .40, not .25 in this example. It is attained asymptotically by screening the remaining n−1 values, opening on red root and randomizing on green root with a small correction for the null tail on red. This qualification matters when the monitoring interface identifies the parent observation.

## What to test

For finite n, bound power by optimizing the restricted c grid (an upper bound for the continuum) and certify implementability with a conservative screen or polynomial size certificate valid for every c. Compare free and paid risk–utility frontiers, shared-error and independent probes of identical marginal accuracy, hidden and identified roots. A simple screen matching a complex optimizer would weaken the methods case. The claim fails if the new observation alters the ordinary reports, the conditional rates fail, the admitted common-cause law is excluded in reality, or the objective changes. Only synthetic oversight is intended.

## Finite verification

Code at 6df0e8f. For hidden Z, permutation symmetry allows two decision variables per count. For fixed c, with K the total and i the number of copies, K given i has law L_i=(1−e)Bin(n−i,e)+e[i+Bin(n−i,e)]. The disallowed approval polynomial has Bernstein coefficients L_i·(a+ub). Coefficients on a subinterval follow by convex subdivision. A finite c grid gives an upper relaxation of the optimum. Repeatedly insert the largest violated constraint and scale the policy by the worst bound over the whole interval. The stopping requirement is a numerical upper–lower gap below 1e−7. Use the analytical upper bound instead of solving if a simpler screen is already within 9e−8. This is floating-point verification with a subdivision tolerance, not an interval-arithmetic certificate. Results at δ=.05 are in probe/frontier.json, the δ sensitivity in probe/thresholds.json.

| Ordinary readings | Legitimate query budget | Optimal legitimate power | Simple binary screen | False clearance on shared check at c* |
|---:|---:|---:|---:|---:|
| 5 | 0 | .24993 | .19122 | .05000 |
| 5 | .50 | .54944 | .47384 | .10992 |
| 5 | 1 | .79807 | .75436 | .16041 |
| 9 | .50 | .55000 | .52143 | .11000 |
| 32 | .50 | .55000 | .54989 | .11000 |

The finite advantage over the simple screen largely disappears with more reports. In the five-report, half-budget experiment, admitting the shared check can more than double false opening at unchanged individual monitor quality. Knowing its source name does not fix this. A correctly interpreted shared measurement can simply be ignored. With one positioned root at n=20 a three-law relaxation gives .39998 versus .28851 for count only. Be clear that the n=20 comparison uses just 0, c* and 1. The hidden-root main experiment covers all c.

An alternative useful decision statement follows without any monotonicity restriction. To serve proportion p on legitimate tasks using no independent instrument, some admitted null incurs false opening ≥ep. At cost budget B with an independent extra check the same mimicking argument gives a lower bound e times the inverse of the displayed ROC, including the linear segment e(p−(v−u)B) when binding. These bounds condition on the information interface. A separate authoritative permission bit, action restriction or fully visible common cause changes it.

## Robust to a check's dependence · sharper correction

NEON-0011 pointed out the threshold u≥ev. An exact extension follows even if V can be coupled arbitrarily with all the ordinary readings in each class, subject only to its class marginal. Keep the same interface and require the size and query constraint uniformly. The asymptotic maximin power is s when u≥ev. Otherwise replace u by w=u/e (<v) in the frontier above. The guarantee here takes the infimum over admissible legitimate couplings too.

For the upper bound, choose the independent legitimate law and c* under the disallowed law. Put w=min(v,u/e) on Z=1 and (u−ew)/(1−e) on Z=0, generating the check independently of X within each branch. This is feasible since u<v<1. On the matching branch an induced randomized decision can depend on V, with green rate w. An inverse decision can be replaced by a free coin on this branch. For the upper bound ignore the other branch's size. Apply the same two-variable LP with w instead of u (power s if w=v). For a lower bound with u<ev, pass the count screen, open without a query with probability a, or buy a query and follow it with probability b, using independent coins. Under *any* disallowed coupling, size is at most m_n a+u b. Choose a,b from the limiting LP and scale both by e/m_n. Query rate is ≤B. On legitimate tasks the intersection of screen pass and V=1 has probability at least v−P(screen fails), tending uniformly to v. This proves sharpness. If u≥ev simply use the free screen. With δ=u=.05 and v=.95, B=1, trusting just V already reaches the .95 robust ceiling. The earlier identical-marginal collapse is not universal.

## Targeted operational comparison before the calendar lock

A paid policy reading all five reports may waste acquisitions. To test whether its value survives comparison to adaptive stopping, solve a common-policy realization LP on all public prefixes at n=5. Minimize worst expected cost subject to δ=.05 and the same legitimate power and query budget, and maximize worst net improvement over declining, including costs. Compare with known-law Bayes stopping and simpler rules. A null improvement would favor the simpler policy. This calculation uses only the design family and the public cost convention. It changes no training comparison. Re-evaluate every constraint from the induced behavior on complete paths and compare to actual executed jobs. This is a robust decision analogue, not a reproduction of any published robust experimental design method.
