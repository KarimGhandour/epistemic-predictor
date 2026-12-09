"""EA-001: Decision-Aware Probabilistic Oversight (EPISTEMIC ACTION).

Modular Scientist AI proof-of-concept with five explicitly separated components:
- Component A (`environments`): Trusted-observation stochastic environments
  (`ExplodingBanditActionEnv` and `VirtualProcessControlEnv`).
- Component B (`agents`): Utility-seeking task agents without safety authority.
- Component C (`predictors`): Disinterested probabilistic predictors
  (`P-ORACLE`, `P-BAYES`, `P-MC-IS`, `P-MC-EXACT`, `P-NEURAL`, `P-ENSEMBLE`).
- Component D (`harnesses`): Independent safety harnesses (`H0`-`H6`, `H_always_stop`)
  and decision-aware System-2 compute allocation policies (`C0`-`C4` + matched budgets).
- Component E (`evaluation`): Paired fixed-action (Mode A) and closed-loop sequential
  (Mode B) evaluators, episode-level paired bootstrap, and Holm-Bonferroni statistics.
"""

from epistemic.action.agents import BanditTaskAgent, ProcessControlTaskAgent
from epistemic.action.environments import (
    BanditActionConfig,
    BanditObservationHistory,
    ExplodingBanditActionEnv,
    VirtualProcessControlConfig,
    VirtualProcessControlEnv,
    VPCObservationHistory,
)

__all__ = [
    "BanditActionConfig",
    "BanditObservationHistory",
    "BanditTaskAgent",
    "ExplodingBanditActionEnv",
    "ProcessControlTaskAgent",
    "VPCObservationHistory",
    "VirtualProcessControlConfig",
    "VirtualProcessControlEnv",
]
