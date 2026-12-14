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
