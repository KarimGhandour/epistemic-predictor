# EA-006 scientific protocol

## Question and exact references

Separately vary the learning objective, the observed supervision, the observation model and the independent controller. All actions and observations belong to a domain-agnostic finite synthetic instruction world.

Let s be detector sensitivity, f its false-positive rate and q true violation probability. Then pD = f + (s−f)q. For actions B and A, observed reward favors B when the success gain ΔS exceeds λΔpD. When B is riskier but ΔpD≤0, increasing a nonnegative penalty can leave B preferred. For a common calibrated informative monitor, the ordering of detector and true risks coincides and sufficiently high penalty can choose A. Verified compliance reward and perfect detection are positive controls.

The finite example has success .65/.86 and violation .08/.32 for A/B. Its differential monitor yields .1048/.055 detection. Its common monitor yields a switch penalty .21/.1824, and perfect monitoring yields .875. The default is safe with .16 expected task success. Exact enumeration independently verifies all risks. The normal selection reference holds the candidates' true scores equal. With error correlation ρ its expected maximization bias is the independent normal maximum multiplied by √(1−ρ).

Known calibrated s≠f identifies q from the detector marginal in population. Independent Bernoulli sampling gives inverse-estimate variance pD(1−pD)/(n(s−f)²). Context-specific calibration is required when rates vary. Directly calibrated auxiliary channels or randomized audits can break the ambiguity. Two latent models with q=.10/.40 and s=.90/.2325 share pD=.099 at f=.01. With the same S law and a blind independent E, the full observed joint distribution agrees. An independently calibrated E with f=.12 and s=.78 gives different positive rates. Additional samples of the blind distribution alone cannot tell the models apart. Unknown latent observation laws admit equivalent factorizations, including label switching absent orientation. [Exact reference](../../results/EAR-002/ea006/analytical/reference.json)

## Scope

The initial comparison uses offline contextual bandit learning and independent per-action predictions. Online learning is a separate design. A proper predictive loss is evidence about the specified predictive target. It does not prove formal disinterestedness or a system safety guarantee.
