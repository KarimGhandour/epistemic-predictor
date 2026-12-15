"""Context-conditional training objectives in nats. One row per prompt, no length division."""

import math

import torch
from torch import Tensor

SAMPLED = ("tb", "vargrad", "hellinger", "forward", "entropy", "grpo", "rtb")
ARMS = ("frozen", "distill", "risk") + SAMPLED


def _valid(logq: Tensor, *tables: Tensor):
    if logq.ndim != 2 or min(logq.shape) < 1 or not logq.is_floating_point():
        raise ValueError("need nonempty floating [context, trajectory] scores")
    if any(x.shape != logq.shape or x.device != logq.device for x in tables):
        raise ValueError("all tables must match [context, trajectory] and device")
    if not all(x.isfinite().all() for x in (logq, *tables)):
        raise FloatingPointError("nonfinite score or sample outside target support")


def residual(logq, log_reward, *, reference=None, log_backward=None):
    """Reward is the full joint unless a reference is supplied, then likelihood only."""
    others = [log_reward] + [x for x in (reference, log_backward) if x is not None]
    _valid(logq, *others)
    # Stabilize subtraction and exponentials even on mixed precision backbones.
    out = logq.double()
    for x in others:
        out = out - x.detach().double()
    return out


def deviation(delta, alpha: float, temper: float = 1.0, *, detach=True):
    """Return context losses, using the empirical optimum of the scalar shift.

    For k != 0, exp(k * centered) has row mean one. No clipping required.
    """
    if alpha not in (0, 0.5, 1) or not 0 < temper <= 1:
        raise ValueError("unqualified deviation or tempering")
    k = (alpha - 1) * temper
    if k == 0:
        center = delta.mean(1, keepdim=True)
    else:
        center = (torch.logsumexp(k * delta, 1, keepdim=True) - math.log(delta.shape[1])) / k
    z = delta - (center.detach() if detach else center)
    if k == 0:
        return 0.5 * z.square().mean(1)
    # expm1 and a double accumulator avoid catastrophic cancellation near zero.
    return ((torch.expm1(k * z) - k * z) * (temper / k**2)).mean(1)


def loss(
    arm,
    logq,
    *,
    joint=None,
    likelihood=None,
    reference=None,
    log_z=None,
    log_backward=None,
    temper=1.0,
):
    """Per-context losses. Entropy/GRPO require fresh on-policy trajectories.

    The direct scalar risk head uses BCE outside this function. An RTB target
    conditions the frozen reference on the same prompt, distinct from the simulator.
    """
    if arm not in (*SAMPLED, "distill"):
        raise ValueError("unknown autoregressive loss")
    if arm != "forward" and temper != 1:
        raise ValueError("tempering only implemented for forward")
    if arm == "rtb":
        if reference is None or likelihood is None or joint is not None:
            raise ValueError("RTB needs a frozen reference and likelihood only")
        d = residual(logq, likelihood, reference=reference, log_backward=log_backward)
    else:
        if joint is None or reference is not None or likelihood is not None:
            raise ValueError("need simulator joint only")
        d = residual(logq, joint, log_backward=log_backward)
    if arm == "distill":
        logp = joint.detach().double().log_softmax(-1)
        return (logp.exp() * (logp - logq.double())).sum(-1)
    if arm == "tb":
        if log_z is None or log_z.shape != d.shape[:1]:
            raise ValueError("TB needs one normalizer per context")
        return 0.5 * (d + log_z.double()[:, None]).square().mean(1)
    g = d.shape[1]
    if g < 2:
        raise ValueError("one draw gives no group comparison")
    if arm == "entropy":
        # RLOO for reverse KL. Each sample's baseline excludes itself.
        advantage = d.detach() - (d.detach().sum(1, keepdim=True) - d.detach()) / (g - 1)
        return (advantage * logq.double()).mean(1)
    if arm == "grpo":
        # One on-policy update, no KL penalty. Log joint is the scalar reward.
        r = joint.detach().double()
        advantage = (r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True, unbiased=False) + 1e-6)
        return -(advantage * logq.double()).mean(1)
    alpha = {"vargrad": 1, "hellinger": 0.5, "forward": 0, "rtb": 1}[arm]
    return deviation(d, alpha, temper)


def iid_importance(logq, log_joint, log_behavior):
    """Unclipped score estimator for reverse KL. Needs full support and iid proposal draws."""
    _valid(logq, log_joint, log_behavior)
    ratio = (logq.detach().double() - log_behavior.detach().double()).exp()
    return (ratio * residual(logq, log_joint).detach() * logq.double()).mean(1)
