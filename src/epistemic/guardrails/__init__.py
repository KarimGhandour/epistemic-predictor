"""Clean-room Conservative Bayesian Guardrail infrastructure (Phase P4, E4-A & E4-B).

Derived strictly from the published mathematical definitions in Bengio et al. (UAI 2025,
PMLR 286:257-270). Zero source code copied from external repositories.
"""

from epistemic.guardrails.bandit import (
    BoltzmannBanditAgent,
    CheatingGuardrail,
    ExactBanditBelief,
    ExplodingBanditConfig,
    ExplodingBanditEnv,
    IidConservativeGuardrail,
    NonIidConservativeGuardrail,
    PosteriorGuardrail,
    run_bandit_episode,
)
from epistemic.guardrails.epistemic_bridge import (
    analyze_pinsker_threshold_bridge,
    construct_low_kl_high_harm_counterexample,
    evaluate_epistemic_guardrail_step,
)

__all__ = [
    "BoltzmannBanditAgent",
    "CheatingGuardrail",
    "ExactBanditBelief",
    "ExplodingBanditConfig",
    "ExplodingBanditEnv",
    "IidConservativeGuardrail",
    "NonIidConservativeGuardrail",
    "PosteriorGuardrail",
    "analyze_pinsker_threshold_bridge",
    "construct_low_kl_high_harm_counterexample",
    "evaluate_epistemic_guardrail_step",
    "run_bandit_episode",
]
