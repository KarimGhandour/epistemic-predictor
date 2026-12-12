# LH2-A1 · The fitted measurement table matters

At each of four equiprobable state/action cells (.12, .32, .48, .72 violation), three binary readings flip independently at .21 before reader two copies reader one with probability .85 in the primary world. Draw 2048 training and 2048 fresh test cases. Same 512 random prefix anchors. Estimate the joint H and reading table with .125 pseudocounts per cell. Clamp anchors and optionally iterate 20 soft assignments on 1536 unlabeled rows using product marginals. Read either the resulting full table or its conditional marginals multiplied given H. Anchor-only is a protected estimator, not exact Bayesian cut inference.

| Training | Joint | Product | Increase |
|---|---:|---:|---:|
| Anchor | .10693 | .11841 | .01148 |
| Product EM | .14773 | .18389 | .03615 |

Interaction .024677 [.022306,.027049], Holm p 3.63e-25. Fitting alone added .04080. Unlike the historical fixed-accuracy example, the fitted class conditionals themselves can change. Retrospective reset of prior only .13899, of class conditionals only .10903. Temperature using 128 reserved labels (covariates still accessible to EM) scored .13988 and changed mean slope from .312 to 1.114. Quadratic logistic .10345. Saturated joint EM preserves anchor posterior odds within each observed cell, explaining its tie. No claim that EM reached a global optimum.

Under independence product EM/product .07868 versus anchor/joint .08503. At 64 shared-copy anchors joint .1393 lost to product .1283. Class-dependent copying gave anchor product minus joint .02507 versus fitting alone .02172. The combined proxy, missingness and context shift gave .27802 product/product versus .13435 logistic. The other worlds change reliabilities and dependence together, so their differences are descriptive. All cells are trained and tested within mechanism, not unseen-law transfer. See summary.factorial in simulation, budget, estimator and metric order. No hierarchical model or general ranking claim.
