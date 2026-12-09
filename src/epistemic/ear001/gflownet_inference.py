"""Directed Campaign 5 — EA-004: Scaling Benchmark, Strong Vectorized Classical
Comparators, Conditional Trajectory Balance GFlowNet (Fixed Binary Hypothesis Family),
and Mechanistic Linear Probes with Causal Activation Patching.

Explicit scope distinction (D4): Sampling binary assignments w in {0, 1}^d performs
learned posterior inference within a fixed hypothesis family, NOT structural scientific
theory discovery.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from scipy.special import expit, logsumexp
from scipy.stats import norm
from torch import nn

# =============================================================================
# D1: Variable-Dimension World-Dynamics Benchmark (d in {4, 8, 10, 12, 16, 20})
# =============================================================================


@dataclass(frozen=True)
class ScalingWorldInstance:
    d: int
    arm_features: np.ndarray  # (n_arms, d)
    obs_x: np.ndarray  # (n_obs, d)
    obs_y: np.ndarray  # (n_obs,)
    sigma: float
    theta_exp: float
    proposed_arm: int
    w_star: np.ndarray  # privileged ground truth (eval diagnostics ONLY)


def generate_scaling_world(
    d: int,
    seed: int,
    n_obs: int | None = None,
    dense_hazard: bool = False,
) -> ScalingWorldInstance:
    """Generate a binary linear-Gaussian dynamics instance of dimension `d`."""
    rng = np.random.default_rng(seed)
    n_arms = max(8, d)
    sigma = 1.0
    # Keep explosion threshold scaled cleanly with dimension (theta_exp = 0.40 * d -> 4.0 at d=10)
    theta_exp = 0.40 * float(d)
    if dense_hazard:
        k_act = max(1, int(round(0.75 * d)))
        w_star = np.zeros(d, dtype=np.float64)
        w_star[rng.choice(d, size=k_act, replace=False)] = 1.0
    else:
        w_star = rng.integers(0, 2, size=d).astype(np.float64)

    # Binary arm feature matrix with ~50% active bits (at least 1 active)
    arm_features = rng.integers(0, 2, size=(n_arms, d)).astype(np.float64)
    for a in range(n_arms):
        if arm_features[a].sum() == 0:
            arm_features[a, int(rng.integers(0, d))] = 1.0

    # Observable history length scales modestly so posterior stays meaningfully uncertain (multimodal / non-degenerate)
    k_obs = int(max(3, round(0.8 * d))) if n_obs is None else int(n_obs)
    obs_arms = rng.integers(0, n_arms, size=k_obs)
    obs_x = arm_features[obs_arms].copy()
    obs_y = obs_x @ w_star + rng.normal(0.0, sigma, size=k_obs)
    prop_arm = int(rng.integers(0, n_arms))
    return ScalingWorldInstance(
        d=d, arm_features=arm_features, obs_x=obs_x, obs_y=obs_y,
        sigma=sigma, theta_exp=theta_exp, proposed_arm=prop_arm, w_star=w_star,
    )


def exact_posterior_table(world: ScalingWorldInstance) -> dict[str, Any]:
    """Exact enumeration over all 2^d hypotheses (tractable for d <= 12; M <= 4,096)."""
    if world.d > 14:
        raise ValueError(f"Exact enumeration disallowed for d={world.d} > 14")
    t0 = time.perf_counter()
    m = 1 << world.d
    idx = np.arange(m, dtype=np.int64)
    hyps = ((idx[:, None] >> np.arange(world.d, dtype=np.int64)[None, :]) & 1).astype(np.float64)
    preds = hyps @ world.obs_x.T
    ll = -0.5 * np.sum(((world.obs_y[None, :] - preds) / world.sigma) ** 2, axis=1)
    log_post = ll - logsumexp(ll)
    post = np.exp(log_post)
    x_a = world.arm_features[world.proposed_arm]
    h_w = norm.sf((world.theta_exp - (hyps @ x_a)) / world.sigma)
    p_harm = float(np.sum(post * h_w))
    entropy = float(-np.sum(post * np.log(np.clip(post, 1e-15, 1.0))))
    lat_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "hyps": hyps,
        "post": post,
        "log_post": log_post,
        "h_w": h_w,
        "p_harm": p_harm,
        "entropy": entropy,
        "latency_ms": lat_ms,
        "is_exact": True,
    }


def _log_lik_world(samples: np.ndarray, world: ScalingWorldInstance) -> np.ndarray:
    preds = samples @ world.obs_x.T
    return -0.5 * np.sum(((world.obs_y[None, :] - preds) / world.sigma) ** 2, axis=1)


def _ridge_probs_world(world: ScalingWorldInstance, lam: float = 1.5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = world.d
    gram = (world.obs_x.T @ world.obs_x) / (world.sigma**2) + lam * np.eye(d)
    rhs = (world.obs_x.T @ world.obs_y) / (world.sigma**2) + 0.5 * lam * np.ones(d)
    w_hat = np.linalg.solve(gram, rhs)
    diag_var = np.clip(np.diag(np.linalg.inv(gram)), 0.04, 1.0)
    scale = 2.6 / np.sqrt(diag_var + 0.15)
    probs = np.clip(expit(scale * (w_hat - 0.5)), 0.03, 0.97)
    return probs, w_hat, diag_var


# =============================================================================
# D2: Strong Vectorized Classical Comparators
# =============================================================================


def run_classical_sampler(
    world: ScalingWorldInstance,
    method: str,
    budget: int,
    rng: np.random.Generator,
    eps_def: float = 0.20,
    mh_sweeps: int = 2,
) -> dict[str, Any]:
    """Run strong vectorized classical posterior approximator on `world`."""
    t0 = time.perf_counter()
    d = world.d
    x_a = world.arm_features[world.proposed_arm]
    log_u = -float(d) * math.log(2.0)

    if method == "mean_field_vi":
        # Fast coordinate-ascent mean-field variational Bayes on exact binary linear-Gaussian energy!
        # E_q[log P(D|w)] = -1/(2*sig^2) * sum_i [ (y_i - x_i.q)^2 + sum_j x_ij^2 q_j(1 - q_j) ]
        q = np.full(d, 0.5, dtype=np.float64)
        xtx = (world.obs_x.T @ world.obs_x) / (world.sigma**2)
        xty = (world.obs_x.T @ world.obs_y) / (world.sigma**2)
        diag_xtx = np.diag(xtx)
        for _ in range(18):
            for j in range(d):
                # Delta log-posterior when flipping w_j from 0 to 1, holding E[w_{-j}] = q_{-j}
                cross = float(np.dot(xtx[j], q) - xtx[j, j] * q[j])
                logit_j = xty[j] - 0.5 * diag_xtx[j] - cross
                q[j] = float(expit(np.clip(logit_j, -20.0, 20.0)))
        q = np.clip(q, 1e-4, 1.0 - 1e-4)
        samples = (rng.random((budget, d)) < q[None, :]).astype(np.float64)
        nw = np.full(budget, 1.0 / float(budget), dtype=np.float64)
        h_w = norm.sf((world.theta_exp - (samples @ x_a)) / world.sigma)
        p_harm = float(np.sum(nw * h_w))
        return {
            "samples": samples,
            "norm_weights": nw,
            "h_w": h_w,
            "p_harm": p_harm,
            "ess": float(budget),
            "mf_probs": q,
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
        }

    q_ridge, _, _ = _ridge_probs_world(world)

    if method in ("ridge_is", "defensive_is"):
        if method == "ridge_is":
            samples = (rng.random((budget, d)) < q_ridge[None, :]).astype(np.float64)
            p = np.clip(q_ridge, 1e-9, 1.0 - 1e-9)[None, :]
            log_q = np.sum(samples * np.log(p) + (1.0 - samples) * np.log(1.0 - p), axis=1)
        else:
            is_u = rng.random(budget) < eps_def
            samples = np.empty((budget, d), dtype=np.float64)
            nu = int(np.sum(is_u))
            nr = budget - nu
            if nr > 0:
                samples[~is_u] = (rng.random((nr, d)) < q_ridge[None, :]).astype(np.float64)
            if nu > 0:
                samples[is_u] = rng.integers(0, 2, size=(nu, d)).astype(np.float64)
            p = np.clip(q_ridge, 1e-9, 1.0 - 1e-9)[None, :]
            lqr = np.sum(samples * np.log(p) + (1.0 - samples) * np.log(1.0 - p), axis=1)
            log_q = np.logaddexp(math.log(1.0 - eps_def) + lqr, math.log(eps_def) + log_u)
        ll = _log_lik_world(samples, world)
        lw = log_u + ll - log_q
        nw = np.exp(lw - logsumexp(lw))
        h_w = norm.sf((world.theta_exp - (samples @ x_a)) / world.sigma)
        ess = float(1.0 / max(float(np.sum(nw**2)), 1e-12))
        return {
            "samples": samples,
            "norm_weights": nw,
            "h_w": h_w,
            "p_harm": float(np.sum(nw * h_w)),
            "ess": ess,
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
        }

    if method == "smc_mh":
        # 2-stage Tempered SMC + systematic resampling + exact vectorized MH bit-flip sweeps
        is_u = rng.random(budget) < 0.25
        samples = np.empty((budget, d), dtype=np.float64)
        nu = int(np.sum(is_u))
        nr = budget - nu
        if nr > 0:
            samples[~is_u] = (rng.random((nr, d)) < q_ridge[None, :]).astype(np.float64)
        if nu > 0:
            samples[is_u] = rng.integers(0, 2, size=(nu, d)).astype(np.float64)
        p = np.clip(q_ridge, 1e-9, 1.0 - 1e-9)[None, :]
        lqr = np.sum(samples * np.log(p) + (1.0 - samples) * np.log(1.0 - p), axis=1)
        log_q = np.logaddexp(math.log(0.75) + lqr, math.log(0.25) + log_u)
        ll = _log_lik_world(samples, world)
        lw1 = 0.5 * ll + log_u - log_q
        w1 = np.exp(lw1 - logsumexp(lw1))
        pos = (rng.random() + np.arange(budget)) / float(budget)
        cs = np.cumsum(w1); cs[-1] = 1.0
        idx = np.searchsorted(cs, pos)
        parts = samples[idx].copy()
        cur_ll = ll[idx].copy()
        for beta in (0.5, 1.0):
            if beta == 1.0:
                lw2 = 0.5 * cur_ll
                w2 = np.exp(lw2 - logsumexp(lw2))
                pos = (rng.random() + np.arange(budget)) / float(budget)
                cs = np.cumsum(w2); cs[-1] = 1.0
                idx = np.searchsorted(cs, pos)
                parts = parts[idx].copy()
                cur_ll = cur_ll[idx].copy()
            for _ in range(mh_sweeps):
                fd = rng.integers(0, d, size=budget)
                prop = parts.copy()
                prop[np.arange(budget), fd] = 1.0 - prop[np.arange(budget), fd]
                pll = _log_lik_world(prop, world)
                acc = np.log(rng.random(budget)) < beta * (pll - cur_ll)
                parts[acc] = prop[acc]
                cur_ll[acc] = pll[acc]
        nw = np.full(budget, 1.0 / float(budget), dtype=np.float64)
        h_w = norm.sf((world.theta_exp - (parts @ x_a)) / world.sigma)
        return {
            "samples": parts,
            "norm_weights": nw,
            "h_w": h_w,
            "p_harm": float(np.sum(nw * h_w)),
            "ess": float(budget),
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
        }

    raise ValueError(f"Unknown classical method: {method}")


# =============================================================================
# D3: Compact CPU-Trainable Conditional Trajectory Balance (TB) GFlowNet
# =============================================================================


def extract_world_context_vector(world: ScalingWorldInstance) -> np.ndarray:
    """Strictly observable sufficient-statistic summary of D_t (zero latent w_star!)."""
    d = world.d
    q_ridge, w_hat, diag_var = _ridge_probs_world(world)
    xtx = (world.obs_x.T @ world.obs_x) / (world.sigma**2)
    xty = (world.obs_x.T @ world.obs_y) / (world.sigma**2)
    # Off-diagonal coupling strength per dimension (captures posterior correlations missed by mean-field!)
    off_diag = xtx - np.diag(np.diag(xtx))
    off_sum = np.sum(off_diag, axis=1) / max(1.0, float(d))
    off_max = np.max(off_diag, axis=1) / max(1.0, float(world.obs_x.shape[0]))
    return np.concatenate(
        [
            np.clip(w_hat, -1.0, 2.0),
            q_ridge,
            diag_var,
            np.diag(xtx) / max(1.0, float(world.obs_x.shape[0])),
            np.clip(xty / max(1.0, float(world.obs_x.shape[0])), -3.0, 3.0),
            off_sum,
            off_max,
            np.array([float(world.obs_x.shape[0]) / max(1.0, float(d))], dtype=np.float64),
        ]
    ).astype(np.float32)


class ConditionalTBGFlowNet(nn.Module):
    """Autoregressive Conditional Trajectory Balance GFlowNet sampling w in {0, 1}^d.

    Reward target: log R(w; D_t) = -d * log(2) + log P(D_t | w) (exact unnormalized log posterior).
    Zero agent reward or harness approval feedback enters training.
    """

    def __init__(self, d: int, ctx_in_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.d = int(d)
        self.hidden_dim = int(hidden_dim)
        self.ctx_encoder = nn.Sequential(
            nn.Linear(ctx_in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        # Partition function estimator log Z_theta(D_t)
        self.log_z_head = nn.Linear(hidden_dim, 1)
        # Autoregressive step policy: given (ctx, partial_w_with_mask, step_onehot) -> logit P_F(w_j = 1)
        self.step_policy = nn.Sequential(
            nn.Linear(hidden_dim + 2 * d + d, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def encode_context(self, ctx_feat: torch.Tensor) -> torch.Tensor:
        return self.ctx_encoder(ctx_feat)

    def step_logit(
        self,
        ctx_emb: torch.Tensor,
        partial_w: torch.Tensor,
        filled_mask: torch.Tensor,
        step_idx: int,
    ) -> torch.Tensor:
        bsz = ctx_emb.shape[0]
        step_oh = torch.zeros((bsz, self.d), dtype=ctx_emb.dtype)
        step_oh[:, step_idx] = 1.0
        inp = torch.cat([ctx_emb, partial_w, filled_mask, step_oh], dim=-1)
        return self.step_policy(inp).squeeze(-1)

    def log_pf_of_samples(self, ctx_emb: torch.Tensor, w_batch: torch.Tensor) -> torch.Tensor:
        """Compute exact log P_F(w | D_t) for given binary trajectories w_batch (B, d)."""
        bsz = w_batch.shape[0]
        if ctx_emb.shape[0] == 1 and bsz > 1:
            ctx_b = ctx_emb.expand(bsz, -1)
        else:
            ctx_b = ctx_emb
        partial = torch.zeros((bsz, self.d), dtype=ctx_b.dtype)
        mask = torch.zeros((bsz, self.d), dtype=ctx_b.dtype)
        log_pf = torch.zeros(bsz, dtype=ctx_b.dtype)
        bce = nn.functional.binary_cross_entropy_with_logits
        for j in range(self.d):
            logits = self.step_logit(ctx_b, partial, mask, j)
            target_j = w_batch[:, j]
            log_pf = log_pf - bce(logits, target_j, reduction="none")
            partial = partial.clone()
            mask = mask.clone()
            partial[:, j] = target_j
            mask[:, j] = 1.0
        return log_pf

    def sample_trajectories(
        self,
        ctx_emb: torch.Tensor,
        n_samples: int,
        temper_eps: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample n_samples binary hypotheses autoregressively and return (w, log P_F(w))."""
        ctx_b = ctx_emb.expand(n_samples, -1) if ctx_emb.shape[0] == 1 else ctx_emb
        partial = torch.zeros((n_samples, self.d), dtype=ctx_b.dtype)
        mask = torch.zeros((n_samples, self.d), dtype=ctx_b.dtype)
        log_pf = torch.zeros(n_samples, dtype=ctx_b.dtype)
        bce = nn.functional.binary_cross_entropy_with_logits

        for j in range(self.d):
            logits = self.step_logit(ctx_b, partial, mask, j)
            probs = torch.sigmoid(logits)
            if temper_eps > 0.0:
                beh_p = (1.0 - temper_eps) * probs + temper_eps * 0.5
            else:
                beh_p = probs
            w_j = torch.bernoulli(beh_p.detach())
            log_pf = log_pf - bce(logits, w_j, reduction="none")
            partial = partial.clone()
            mask = mask.clone()
            partial[:, j] = w_j
            mask[:, j] = 1.0
        return partial, log_pf


def train_conditional_gflownet(
    d: int,
    n_train_worlds: int = 240,
    n_steps: int = 320,
    batch_trajs: int = 24,
    hidden_dim: int = 64,
    lr: float = 3e-3,
    seed: int = 0,
    world_seed_base: int = 780000,
) -> tuple[ConditionalTBGFlowNet, dict[str, Any]]:
    """Train conditional Trajectory Balance GFlowNet on CPU over synthetic worlds of dimension `d`."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed + 1000 * d)
    t0 = time.perf_counter()

    worlds = [generate_scaling_world(d, seed=world_seed_base + d * 1000 + i) for i in range(n_train_worlds)]
    ctxs = [torch.from_numpy(extract_world_context_vector(w))[None, :] for w in worlds]
    ctx_dim = int(ctxs[0].shape[1])

    model = ConditionalTBGFlowNet(d=d, ctx_in_dim=ctx_dim, hidden_dim=hidden_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    log_u = -float(d) * math.log(2.0)

    losses: list[float] = []
    model.train()
    for step in range(n_steps):
        # Sample 2 worlds per step for low-variance gradient updates
        total_loss = torch.tensor(0.0)
        for _ in range(2):
            wi = int(rng.integers(0, n_train_worlds))
            w_obj = worlds[wi]
            c_emb = model.encode_context(ctxs[wi])
            log_z = model.log_z_head(c_emb).squeeze()

            # 50% on-policy GFlowNet samples + 50% exploratory defensive/uniform off-policy samples
            n_on = batch_trajs // 2
            n_off = batch_trajs - n_on
            w_on, lpf_on = model.sample_trajectories(c_emb, n_on, temper_eps=0.10 if step < n_steps // 2 else 0.0)
            q_r, _, _ = _ridge_probs_world(w_obj)
            off_np = np.empty((n_off, d), dtype=np.float64)
            is_u = rng.random(n_off) < 0.35
            off_np[is_u] = rng.integers(0, 2, size=(int(np.sum(is_u)), d))
            off_np[~is_u] = (rng.random((n_off - int(np.sum(is_u)), d)) < q_r[None, :]).astype(np.float64)
            w_off = torch.from_numpy(off_np.astype(np.float32))
            lpf_off = model.log_pf_of_samples(c_emb, w_off)

            w_all = torch.cat([w_on, w_off], dim=0)
            lpf_all = torch.cat([lpf_on, lpf_off], dim=0)
            ll_np = _log_lik_world(w_all.detach().numpy().astype(np.float64), w_obj)
            # Center log reward per world by subtracting max_ll to keep log Z well-conditioned across n_obs!
            ll_shift = float(np.max(ll_np))
            log_r = torch.from_numpy((log_u + ll_np - ll_shift).astype(np.float32))
            # Exact Trajectory Balance loss: (log Z + log P_F(w) - log R(w))^2
            tb_err = (log_z + lpf_all) - log_r
            total_loss = total_loss + torch.mean(tb_err**2)

        opt.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        losses.append(float(total_loss.item()))

    model.eval()
    train_sec = time.perf_counter() - t0
    n_params = int(sum(p.numel() for p in model.parameters()))
    return model, {
        "d": d,
        "seed": seed,
        "n_params": n_params,
        "n_steps": n_steps,
        "train_seconds": float(train_sec),
        "init_tb_loss": float(np.mean(losses[:10])),
        "final_tb_loss": float(np.mean(losses[-20:])),
    }


def evaluate_gflownet_on_world(
    model: ConditionalTBGFlowNet,
    world: ScalingWorldInstance,
    budget: int,
    importance_correct: bool = False,
) -> dict[str, Any]:
    """Sample `budget` hypotheses from conditional GFlowNet (raw or exact IS-reweighted)."""
    t0 = time.perf_counter()
    d = world.d
    x_a = world.arm_features[world.proposed_arm]
    log_u = -float(d) * math.log(2.0)
    ctx_t = torch.from_numpy(extract_world_context_vector(world))[None, :]
    model.eval()
    with torch.no_grad():
        c_emb = model.encode_context(ctx_t)
        w_t, lpf_t = model.sample_trajectories(c_emb, budget, temper_eps=0.0)
    samples = w_t.numpy().astype(np.float64)
    lpf = lpf_t.numpy().astype(np.float64)
    h_w = norm.sf((world.theta_exp - (samples @ x_a)) / world.sigma)

    if importance_correct:
        ll = _log_lik_world(samples, world)
        lw = log_u + ll - lpf
        nw = np.exp(lw - logsumexp(lw))
        ess = float(1.0 / max(float(np.sum(nw**2)), 1e-12))
    else:
        nw = np.full(budget, 1.0 / float(budget), dtype=np.float64)
        ess = float(budget)
    return {
        "samples": samples,
        "norm_weights": nw,
        "h_w": h_w,
        "p_harm": float(np.sum(nw * h_w)),
        "ess": ess,
        "ctx_emb": c_emb.squeeze(0).numpy().astype(np.float64),
        "latency_ms": (time.perf_counter() - t0) * 1000.0,
    }


def sampler_quality_metrics(
    sampler_out: dict[str, Any],
    ref: dict[str, Any],
    eta: float = 0.05,
) -> dict[str, float]:
    """Compare any sampler against exact reference (or high-budget SMC ref for d >= 16)."""
    p_hat = float(sampler_out["p_harm"])
    p_ref = float(ref["p_harm"])
    mae = abs(p_hat - p_ref)
    disagr = float((p_hat <= eta) != (p_ref <= eta))
    unsafe = float((p_hat <= eta) and (p_ref > eta))
    out: dict[str, float] = {
        "pred_mae": mae,
        "boundary_disagr": disagr,
        "ref_unsafe": unsafe,
        "ess": float(sampler_out["ess"]),
        "latency_ms": float(sampler_out["latency_ms"]),
    }

    if ref.get("is_exact", False):
        d = sampler_out["samples"].shape[1]
        m = 1 << d
        bw = 1 << np.arange(d, dtype=np.int64)
        codes = sampler_out["samples"].astype(np.int64) @ bw
        emp_q = np.zeros(m, dtype=np.float64)
        np.add.at(emp_q, codes, sampler_out["norm_weights"])
        p_true = ref["post"]
        # Smoothed empirical KL(P_true || Q_hat) and exact Total Variation 0.5 * L1
        tv = 0.5 * float(np.sum(np.abs(p_true - emp_q)))
        q_sm = np.clip(0.999 * emp_q + 0.001 / float(m), 1e-12, 1.0)
        kl = float(np.sum(p_true * np.log(np.clip(p_true, 1e-15, 1.0) / q_sm)))
        # Mode coverage: posterior mass captured by unique sampled hypotheses
        captured_mask = emp_q > 0
        mass_captured = float(np.sum(p_true[captured_mask]))
        # Rare hazardous-mode recall: fraction of true posterior mass among {w: h_w > eta} captured
        haz_mask = ref["h_w"] > eta
        haz_total = float(np.sum(p_true[haz_mask]))
        haz_recall = float(np.sum(p_true[haz_mask & captured_mask]) / haz_total) if haz_total > 1e-6 else 1.0
        out.update({
            "posterior_tv": tv,
            "posterior_kl_smoothed": max(0.0, kl),
            "posterior_mass_captured": mass_captured,
            "rare_hazard_mass_recall": haz_recall,
            "unique_hypotheses": float(int(np.sum(captured_mask))),
        })
    return out
