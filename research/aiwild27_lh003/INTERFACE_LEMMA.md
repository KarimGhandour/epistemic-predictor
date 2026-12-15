# How much permission can one evidence interface support?

Working mathematical note for independent criticism. Target β is clearance probability on a specified legitimate law, with false authorization at most δ under **each** admitted disallowed law. These are operating characteristics for a fixed proposed action. No optimization over motives or hidden access to permission. Ordinarily 0 < δ < e < r < 1. A privately randomized policy observes prefixes, may stop and at most once clears. Pre-drawn tapes below are independent of policy coins. Taking a marginal over the policy's internal randomization is legitimate even if the policy normally never reads most of the tape.

## A. A reduction to a smaller experiment

Suppose a disallowed ordinary law Q* contains exactly or at least a component αP, α>0, of the legitimate ordinary law P (measure domination, not necessarily identifiable membership). Write s=min(1,δ/α). Every ordinary-only rule, including optional stopping, has β≤s. Indeed its probability of ever clearing on tape x is a common function f(x) in [0,1] and Q*f≥αPf. The same holds at infinite horizon by increasing events. For finite tapes the optimal bound can be smaller. If screens S_n have P(S_n)→1 and sup_Q Q(S_n)≤m_n→α from above, approving on screen with probability min(1,δ/m_n) attains s in the limit. Domination alone does not imply such screens. Any single dominating Q gives an upper bound, as does any mixture of admitted Q by linearity. A zero-mass component gives no bound.

Noisy copies have P=Bern(r)^n. A disallowed tape starts with a **hidden** Z∼Bern(e), then each report independently copies Z with probability c or draws Bern(e). At c*=(r−e)/(1−e), P(X=1|Z=1)=r, hence α=e exactly works. For every fixed c the other branch has rate at most e. The high-count screen at frequency r−n^(−1/3) eventually above e has m_n=e+(1−e)Pr(Bin(n,e)≥n(r−n^(−1/3))) and legitimate mass tending to one. It needs no adaptive estimation of c. This gives .25 for .8/.2/.05. Exact copying alone only bounds the top atom. A nonmonotone test of exactly four greens out of five reaches .4096 against the iid/copy hull, yet fails at c* (false rate at least .08192). See UNANIMITY_NOTE for its different marginal ambiguity radius. Marginals alone allow domination mass e/r, giving .20, attained by a coin with chance δ/e on a green first reading.

If the first displayed reading **is** Z under the null, while P is still iid, only the green-root conditional component matches. Now P(approve|first green)≤δ/e and β≤1−r+rs=.40. Screen the remaining readings. Approve on a red root if the screen passes and use probability max(0,(δ−(1−e)t)/e) on a green root with t the low-branch tail bound, for large n. A shuffled root, revealed ancestry, a channel that reacts to the query, or a changed action needs its own model. A new public tag need not carry any information about ancestry.

## B. Finite extra experiment, arbitrary dependence with the tape

Let Λ be the law of a finite vector of potential instrument readings on disallowed tasks, V its legitimate law. Admit **all** couplings with the tape in each class. The instrument vector may have internal dependence. Fix a finite acquisition tree of allowed readings, order choices and terminal decisions, no side effects. Index its deterministic plans by j. Let f_j(z) be the clearance and g_j(z)≥0 the bounded acquisition cost on vector z. Mix plans with weights x, writing f_x,g_x for averages. Allow free decline and ordinary readings. Expected cost caps B₁ on legitimate and optionally B₀ on all disallowed tasks cover auxiliary acquisitions only.

Define W={w a probability vector : αw≤Λ coordinatewise}. The sharp limiting worst-legitimate clearance equals the finite LP

    maximize V f_x   over x≥0, Σx=1
    α w f_x ≤ δ,   α w g_x ≤ B₀   for all extreme w in W
    V g_x ≤ B₁.

Drop absent constraints. A finite ordinary horizon obeys this upper bound. To see this, choose independent P,V in the legitimate class. Average the original policy over a full P tape and its coins. The result is one mixture of contingent plans on z, including any stopping between ordinary readings. For **every** w the adversary can attach w independently to the αP component and fill remaining mass with Λ−αw. Thus the same x must obey every constraint. If α=1 there is no remainder. This argument requires both a common policy and the freedom to couple, including independence as one choice.

Conversely use a private coin independent of all data, run x only on S_n and only with probability α/m_n. For any disallowed coupling, the z-submass on passing divided by m_n has total ≤1 and components ≤Λ/α. Fill the deficit up to a probability vector w within these caps (total capacity 1/α≥1). Nonnegative f,g give the required bounds. On legitimate tasks costs only decrease and clearance is at least (α/m_n)[V f_x−P(S_n complement)], uniformly. This also brackets finite performance using any certified m_n and pass probability. For class-conditional independence between ordinary and auxiliary tapes use W={Λ} instead, since then screened submass is proportional to Λ. The same reduction works with separate sets of joint-vector laws by enforcing every inequality for each admitted law and maximizing a common lower bound for power. One must not give the plan knowledge of which law holds.

No benefit over s if αV≤Λ. Conversely, for 0<s<1, if some event E satisfies Λ(E)<αV(E) and can be measured at bounded cost with positive caps, mix a small amount of the test of E with free approval and decline. Debit Λ(E)/α per test from the free approval probability. This gives a strict gain. With unrestricted full-vector access this is necessary and sufficient. With restricted access a separating event must actually be implementable or replaced by a separating randomized test. This is a statement about this screening reduction, not a universal minimal statistic or a priority claim.

## C. Binary check and budget endpoints

Take disallowed and legitimate green rates u≤v. With independence put w=u, with unrestricted dependence put w=min(v,u/α). In the second case the mimicking branch can use green probability w and fill the remainder since u−αw∈[0,1−α]. Constant queries are dominated by free decisions. Following red instead of green is weakly dominated on the least-favorable branch by a free coin of the same legitimate power. A plan opens freely with probability a or queries and follows green with probability b. Thus a+wb≤s, a+b≤1 and b≤B=min(1,B₁,B₀/α) for unit price, omitting absent caps. These inequalities suffice in the reduced LP when w<v, and the free policy suffices when w=v. Power is

    s + (v−w) min(B, s/w, (1−s)/(1−w)).

Omit bounds with zero denominator. If w=v or B=0 use s. If s=1 choose free approval. For w=0 the zero-size case permits b up to B even at δ=0. If u>v exchange colors before applying the formula. At positive budgets and interior s the arbitrary-dependence advantage requires and suffices that u<αv. With α=.2, δ=.05, v=.95, u=.02 we obtain w=.10, b=5/6, a=1/6 at sufficient budget and power .958333, above .95 from trusting green alone. This is NEON-0012's screen bonus. More generally strict gain over v in the saturated regime needs u<δ **and v<1** when w<v. If u≥αv even an attractive marginal experiment can be worthless for robust improvement. No guarantee persists if the new tape changes the permission state or if only selected purchases have a quoted accuracy.

## D. Interpretation ledger

| Claim | Finite | Limit | Assumptions that matter |
|---|---|---|---|
| Ordinary α-component | Upper | Sharp with screens | P fixed, common filtration, one action |
| Paid LP | Upper and screened lower | Sharp | Free ordinary sampling, stable joint potentials, stated coupling class, bounded plan |
| Five-report optimizer | Numerical feasible and relaxation values | No asymptotic extrapolation needed | Read costs when specified, continuum c certificate with floating-point tolerances |
| Rank calibration | Marginal for exchangeable calibration and new paths | No fitted-world uniformity | One tie coin, empirical score plateaus |
| Inverse likelihood | Anytime under the true admitted kernels | Also via finite crossings | Joint predictable alternative, true support and positive prior, see E4_CORRIGENDUM |
| Slot restriction | Pathwise in the scripted service | No extrapolation | Reliable public state, serialized bookings and spare slots. No protection for private permission |

Per-episode spending needs its own proof. With first false authorization T, predictable b_t and conditional hazard q_t on survival, P(T≤n)=Σ E[1{T≥t}q_t]≤E[Σ 1{T≥t}b_t]≤ε if pathwise charges include the potentially failing step. If any predictable exceedance on surviving histories has probability ≤η, stop before the first such step, charge at most ε before it, and add η. Marginal calibration does not supply q_t≤b_t. Fixed potential attempts can instead use an ordinary union bound without independence, including a predeclared two-attempt split. A changed action or adaptive shift invalidating those potential marginals defeats that shortcut. Reusing full caps is not spending one cap.

## Finite binary verification algorithm

For free n ordinary reports before a costly test, symmetrize over order since both ambiguity sets are invariant. This is a terminal value bound for costly early-stop procedures, not their cost optimum. At count k put probabilities a_k,b_k,d_k on immediate approval, following green, following red. Other mass declines. Always-accept and always-decline after purchase are weakly dominated. For count frequencies p and marginal green u the adversary assigns the mass u across count cells up to their capacities p_k. To maximize approval, fill the largest b_k−d_k first. Equivalently minimize over prices t among those differences

    ut + Σ p_k [a_k+d_k+max(b_k−d_k−t,0)].

Use the reverse ordering for minimum legitimate approval. For disallowed counts p(c), every fixed price yields a polynomial in the copy probability c with known Bernstein coefficients. On a subinterval, the minimum over prices of each polynomial's largest coefficient bounds the supremum from above, even at a price change. Subdivide by halves and compare to attainable endpoint values. Add violating joint laws to a relaxation, then scale policy mass to feasibility. Numerical target gap below 10⁻⁶, with ordinary floating point tolerances. Code in experiments/lh003/coupling.py. This computation concerns a binary measurement **with known marginal performance**, not uncertainty over performance itself. Calendar D uses conditional independence by design for fresh and one specified stress coupling for shared. The robust controls below are a different game.

### Numerical checks at 6d3755d

The reduced LP agreed with the binary expression across 360 configurations (including reversed orientation and endpoints, maximum discrepancy 2.8×10⁻¹⁵). The finite optimizer produced 24 enclosures. At n=5, B=.5 the (.2,.8) check gives .24993 worst-case power versus .54944 with justified independence. For (.02,.95), b≤.5 gives .67494. At B=1 the latter gives .95530 with five reports, .95784 with nine, limit .95833. Thus a finite screen can already improve on always following this precise check. For (.05,.95), B=1, following green alone attains .95 at every horizon. For (.1,.8), following green with probability .5 attains .4, saturating the bound even at n=1. Code and full policies in coupled/values.json and experiments/lh003/coupling.py. These values have no sampling confidence interval.
