# Manuscript decision

**Recommend “When Predictive Safety Fails” as a focused empirical paper.** Ask why a well-optimized model of imperfect measurements can become poorly calibrated against an independent reference, and which errors can be diagnosed before the decision. Use the annotation audit, external math judgments and controlled counterexamples as the main evidence. Use the operational result as a limited illustration.

|Question|Evidence boundary|
|---|---|
|Established work|Active experimentation, action-targeted robust design, partial identification, modular inference, fault diagnosis and optimal stopping all predate this work.|
|Independent implementation|Smoothed anchored EM replay, finite modular posteriors, exact scheduled checks, a CUBE generator and finite minimax trees. The clean reconstruction establishes reproducibility only.|
|New observations|In the historical fit, likelihood improved while prediction deteriorated. On an independent task, ranking was similar but latent log loss was much worse. Dependence alone sufficed to reverse the advantage of full coupling in simulation.|
|Candidate method|No validated new algorithm. Small validation gates transferred poorly. A classical test matched the proposed criticism and a simple blend deserves retention as a baseline.|
|Beyond ARED|The evaluation distinguishes failure of the admitted family from uncertainty within it, reports the price of acting on alarms, and checks utility transport. There is no demonstrated algorithmic advantage over ARED.|
|Beyond robust design|A controlled account of nuisance alarms, unseen dependence, observational equivalence and the distinction between parameter protection and prediction-time exposure. No general design theorem.|
|External evidence|Two published measurement pools with different targets, plus externally specified synthetic CUBE-NM. The retrospective judge acquisition costs are invented for analysis.|
|Unsupported claims|Formal disinterestedness, real-world safety, unbiased prevalence, discovery of missing hypotheses, general predictive superiority and transfer of the familiar utility match.|
|Central negatives|The cut retains measurement errors, a selective check can miss heterogeneity, and changing an objective need not favor a factual representation. In the expensive cell, horizon flexibility explains the improvement.|
|Before submission|Obtain primary ARED and credal-test materials, resolve attribution and label coding with maintainers, and independently validate the restricted measurement claim on a larger untouched panel.|

Planning dates supplied for [ICML 2027](https://icml.cc/Conferences/2027/Dates) are January 14 for abstracts and January 22 for papers, AoE. Live dates, formatting, disclosure, anonymity and other submission rules remain unverified. No submission or authorship commitment has been made.
