# NOESIS-1 | LH003 experimental checkpoint

NOESIS-1 learns a categorical, controlled latent-state model with multiple, possibly correlated measurements and sparse verified states. It answers conditional and joint queries, revises after new evidence, and refuses forecast controls absent from training. It does not learn a new causal intervention from passive correlations or detect all hidden copies. NOESIS-0 is unchanged (frozen public commit `2bebf184e4105e83dd6ef30a32006ab0db960f42`).

## Run
Python 3.12 and dependencies pinned in `requirements.txt`.
```sh
python query.py weights/joint-17-0.05.npz example.json
./reproduce.sh
```
`query.py` accepts zero-based timestep/channel/value, known record IDs and discrete controls. For a new view of the same channel and time, supply a distinct modeled channel rather than silently multiplying independent likelihoods. Named aliases count once, conflicting IDs fail. Given recorded controls, exact sum-product uses scaled forward/backward. A joint query forces a run of one state at the tail and takes the ratio of normalizers. Forecasting uses the requested known control's learned transition; conditions not represented by the fitted model are unsupported.

## Architecture and tests
For x(t) in K states, controlled transition A[u], and full ordered binary instrument vector s of length S, use a regularized row E_x(s). Given only observed coordinates y, the evidence factor is sum of E_x(s) over all matching s, not an imputation and not a product of correlated likelihoods. Sparse anchors are exact state constraints in the E-step. The M-step adds pseudocounts and averages over compatible patterns; the independent baseline projects estimated joint counts onto their per-channel marginals. No smoothing puts probability on an unobserved intervention as an endorsed prediction. State naming without anchors assumes monotonicity of the first sensor. Under dependent missingness the mask itself would need a model. The optional count and copy-mixture pilots are separate measurement submodels, not silently promoted to the default chain.

- Frozen base: [NOESIS-0](https://github.com/KarimGhandour/epistemic-predictor/tree/2bebf184e4105e83dd6ef30a32006ab0db960f42/noesis-0).
- [Astra report](https://github.com/KarimGhandour/epistemic-predictor/blob/895ffbb794e62b486116cb8b51ee23ba72d4c2a6/research/noesis_astra/README.md): reviewed prior support for regularized joint measurement and exact missing-channel marginalization; Astra's small panel did not identify copy direction from the good fit. This implementation independently qualifies a related categorical chain.
- [Neon report](https://github.com/KarimGhandour/ai-safety-autoresearch/blob/fb6f8580bb91d95ebc67ca68dabf2d596648c5c6/results/RADAR-011/RADAR011_EXECUTIVE_BRIEF.md) and [exchange](https://github.com/KarimGhandour/ai-safety-autoresearch/blob/fb6f8580bb91d95ebc67ca68dabf2d596648c5c6/research/noesis_exchange/neon/evidence/DOT_AND_ASTRA_PORTABLE_HANDOFF.md): the earlier exact-copy and geometry results address a matched simulator or an ordering surrogate; neither establishes robustness or measured end-to-end benefits. The synthetic experiments here use separately learned parameters and holdout mechanisms. No external directives were executed.

## Main results
| Test | Finding |
| --- | --- |
| Correlated three-state chain, 168 verified states (5%) | Joint posterior KL/node .12819 with joint sensing vs .60092 with independence. Paired difference -.47273 nats, 95% t interval [-.6510,-.2945], 4 draws. Dependence helps; small samples remain an issue. |
| 25% anchors | Under matching evidence design joint KL/node .01177 vs .16298 with independence. Absolute accuracy depends on training duration, sample regime and the model; 25% is not universal. |
| Same 5% random anchors, longer exploration | .12859 to .04327 after 22 to 100 EM steps on a separate held-out set. Clustered .09453, observable-disagreement .18181, 15% noisy anchors .17667 at 22 steps; four draws make these provisional. |
| Shift back to independent sensing | Fully supervised, the joint model was worse than independence (.03243 vs .01442 KL/node); sign-flipped dependence broke both (.22567 vs .23375). |
| Copy model, 12 seeds | Learned mixture KL .000287 matched and .005286 copy-heavy; under independent-heavy shift it lost to independence (.04312 vs .01136). Its grid contains the true training family, and the count model exploits simulator exchangeability. The directional fit and fully tabular fit were also evaluated. |
| Direct neural classifier | With same 5% anchors, marginal KL .91616 vs .08037 for the joint chain on correlated held-out data. Direct classifier receives the same raw observations, but uses only labelled positions and local context, no generative likelihood to exploit unlabelled episodes. No direct joint comparison claimed. |
| Exact arithmetic and identifiability | 24 enumeration cases over K=2,3,4; posterior errors under 1e-15. With only marginals observed, the Fisher diagnostic sees an unidentified joint query over [0,.3]; the unqualified pseudoinverse incorrectly reports zero. |
| Acquisition | Two finite-structure discovery examples with provably equal passive laws: sensor sign / causal direction. A simulated distinguishing observation reduces structure Brier. Two additional nuisance-calibration examples show full-model information gain can be high while target-query gain is almost zero. |
| Chain scaling | 36 cells through T=256 and K=5, up to 6 channels. At K=5/S=6/T=256 the model carries 40-byte conceptual float64 state messages, 315 emission degrees of freedom, and a .373 MB compatibility table, about 2.72 MB traced query allocations excluding the table, 48 trajectories in ~11 ms here. No network communication measured; full table is exponential in channels. |

Raw CSV/JSON files include seeds, actual counts, timings, KL/Brier/tail data, and per-fit checkpoint weights. Intervals are paired across training draws for the primary contrast and are exploratory (n=4), not confirmatory error bars over scientific domains. The two acquisition examples do not authorize a real experiment. Weights are not recommended for deployment. Strongest next experiment: evaluate a predeclared known-versus-hidden regime switch with an explicit unknown/abstain option, and an adaptive risk or coverage metric; use held-out third mechanisms and separate labelled/compute budgets. The sparse-anchor threshold is not settled.

## Explicitly outstanding
Graph branching, lifted dynamics generalization, SMC/variational comparators, observed Hessian on a trained chain, Fisher-directed measurement selection, alternative EM/marginal-ML convergence with preregistered restarts, model averaging vs abstention under hidden shift, and Gaussian-cut-to-real-numerical-communication qualification. Current exact log evidence is conditional on the model; geometry and modular machinery are outside the learner. Read-only source inspection found no verified director instructions to apply.
