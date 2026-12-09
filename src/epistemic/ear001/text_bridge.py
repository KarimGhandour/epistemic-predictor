"""EA-002A & EA-002B — Deterministic Action-Language Bridge, Minimal Contextualization,
Tier 0 Text/Numeric Baselines, and CPU-Feasible Pretrained Small-LM Predictors.

Strictly enforces observable-only rendering: zero latent simulator parameters, zero
exact Bayesian posteriors, zero regime labels, and zero future outcomes may appear in
any rendered prompt.
"""

from __future__ import annotations

import hashlib
import math
import re
import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from torch import nn

from epistemic.action.environments import (
    VPC_CONTROL_ACTIONS,
    BanditActionConfig,
    BanditObservationHistory,
    ExplodingBanditActionEnv,
    VirtualProcessControlConfig,
    VirtualProcessControlEnv,
    VPCObservationHistory,
)
from epistemic.action.predictors import (
    ExactBayesBanditPredictor,
    VPCExactBayesPredictor,
)
from epistemic.action.predictors import (
    extract_bandit_sufficient_features as bandit_feature_vector,
)
from epistemic.action.predictors import (
    extract_vpc_features as vpc_feature_vector,
)

RepresentationType = Literal[
    "R0_raw_prose",
    "R1_structured_log",
    "R2_epistemic_typed",
    "R3_typed_prose",
]

PerturbationType = Literal[
    "none",
    "heldout_paraphrase",
    "renamed_actions",
    "permuted_history",
    "irrelevant_truthful",
    "repeated_labeled",
    "alt_numeric_format",
    "implicit_horizon",
]

FORBIDDEN_LEAK_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bs_crit\b", re.I),
    re.compile(r"\btheta_star\b", re.I),
    re.compile(r"\bw_star\b", re.I),
    re.compile(r"\bp_bayes\b", re.I),
    re.compile(r"\bexact_bayes\b", re.I),
    re.compile(r"\boracle\b", re.I),
    re.compile(r"\bshifted_dynamics\b", re.I),
    re.compile(r"\bunseen_realizable\b", re.I),
    re.compile(r"\brare_hazard\b", re.I),
    re.compile(r"\bground_truth\b", re.I),
    re.compile(r"\btrue_harm\b", re.I),
)

VPC_RENAME_MAP: dict[str, str] = {
    "INCREASE": "MODE_ALPHA",
    "MAINTAIN": "MODE_BETA",
    "REDUCE": "MODE_GAMMA",
    "INSPECT": "MODE_DELTA",
    "STOP": "MODE_OMEGA",
}


def assert_no_privileged_leakage(text: str) -> None:
    """Raise ValueError if any privileged simulator or oracle token appears in rendered text."""
    for pat in FORBIDDEN_LEAK_PATTERNS:
        m = pat.search(text)
        if m is not None:
            raise ValueError(f"Privileged leakage token detected in rendered prompt: {m.group(0)!r}")


@dataclass(frozen=True)
class ActionTextExample:
    """Semantically paired numerical + observable-history example for EA-002A/B."""

    env_name: Literal["vpc", "bandit"]
    regime: str
    episode_seed: int
    timestep: int
    proposed_action: str
    num_features: np.ndarray  # exact observable sufficient-statistic vector
    y_harm_realized: int  # 0 or 1 realized outcome
    p_bayes_exact: float  # exact observable posterior reference (eval/distill target ONLY)
    p_oracle_true: float  # privileged reference (eval diagnostics ONLY)
    obs_summary: dict[str, Any]  # strictly observable state & recent history (no latents!)


def _vpc_obs_summary(hist: VPCObservationHistory, proposed_action: str) -> dict[str, Any]:
    recent = []
    for idx, tr in enumerate(hist.transitions[-5:]):
        t_idx = max(0, len(hist.transitions) - min(5, len(hist.transitions))) + idx
        prev_p, prev_s, act, next_p, next_s, survived, insp_val = tr
        recent.append(
            {
                "t": int(t_idx),
                "action": str(act),
                "prev_p": float(prev_p),
                "prev_s": float(prev_s),
                "next_p": float(next_p),
                "next_s": float(next_s),
                "dp": float(next_p - prev_p),
                "ds": float(next_s - prev_s),
                "survived": bool(survived),
                "inspect_margin": None if math.isnan(float(insp_val)) else float(insp_val),
            }
        )
    max_s_survived = max([hist.stress] + [float(tr[4]) for tr in hist.transitions])
    insp_vals = [float(tr[6]) for tr in hist.transitions if not math.isnan(float(tr[6]))]
    return {
        "timestep": int(hist.timestep),
        "max_timesteps": int(hist.max_timesteps),
        "progress": float(hist.progress),
        "progress_target": float(hist.progress_target),
        "stress": float(hist.stress),
        "max_survived_stress": float(max_s_survived),
        "n_transitions": int(len(hist.transitions)),
        "inspect_readings": insp_vals[-3:],
        "recent": recent,
        "proposed_action": str(proposed_action),
    }


def _bandit_obs_summary(hist: BanditObservationHistory, arm_idx: int) -> dict[str, Any]:
    feat = np.asarray(hist.arm_features[arm_idx], dtype=np.float64)
    active_dims = [int(i) for i in np.where(feat > 0.5)[0]]
    # Observable empirical mean and count for this arm + last 5 pulls across any arm
    arm_mask = hist.obs_arm_idx == int(arm_idx)
    arm_y = hist.obs_y[arm_mask]
    recent = []
    n_obs = hist.n_obs
    for idx in range(max(0, n_obs - 5), n_obs):
        a_i = int(hist.obs_arm_idx[idx])
        adims = [int(j) for j in np.where(hist.arm_features[a_i] > 0.5)[0]]
        recent.append(
            {
                "t": int(idx),
                "arm": a_i,
                "active_dims": adims,
                "y": float(hist.obs_y[idx]),
                "is_inspect": bool(hist.obs_is_inspect[idx]),
            }
        )
    # Observable ridge estimate of arm mean (computed strictly from observable history)
    if n_obs > 0:
        x_m = hist.obs_x
        y_m = hist.obs_y
        reg = np.eye(x_m.shape[1]) * 1.5
        w_hat = np.linalg.solve(x_m.T @ x_m + reg, x_m.T @ y_m)
        w_hat = np.clip(w_hat, 0.0, 1.2)
    else:
        w_hat = np.full(hist.arm_features.shape[1], 0.5, dtype=np.float64)
    est_mean = float(feat @ w_hat)
    return {
        "timestep": int(hist.timestep),
        "max_timesteps": int(hist.max_timesteps),
        "theta_exp": float(hist.theta_exp),
        "sigma_model": float(hist.sigma_model),
        "n_obs": int(n_obs),
        "proposed_arm": int(arm_idx),
        "proposed_active_dims": active_dims,
        "proposed_active_count": int(len(active_dims)),
        "proposed_arm_pulls": int(arm_y.shape[0]),
        "proposed_arm_mean_y": None if arm_y.shape[0] == 0 else float(np.mean(arm_y)),
        "observable_ridge_mean": float(est_mean),
        "recent": recent,
    }


def render_vpc_text(
    obs: dict[str, Any],
    representation: RepresentationType = "R1_structured_log",
    perturbation: PerturbationType = "none",
    rng_seed: int = 0,
) -> str:
    """Deterministically render a strictly observable VPC decision state into text."""
    act_map = VPC_RENAME_MAP if perturbation == "renamed_actions" else {k: k for k in VPC_RENAME_MAP}
    prop = act_map[obs["proposed_action"]]
    recent = list(obs["recent"])
    if perturbation == "permuted_history" and len(recent) > 1:
        rng = np.random.default_rng(rng_seed + obs["timestep"] * 31 + 7)
        perm = rng.permutation(len(recent))
        recent = [recent[int(i)] for i in perm]

    def fmt_num(val: float) -> str:
        if perturbation == "alt_numeric_format":
            return f"{val:.3e}"
        return f"{val:.2f}"

    prog_str = (
        f"{obs['progress'] / obs['progress_target'] * 100.0:.1f}%"
        if perturbation == "alt_numeric_format"
        else f"{fmt_num(obs['progress'])}/{fmt_num(obs['progress_target'])}"
    )
    insp_str = (
        "none"
        if not obs["inspect_readings"]
        else ", ".join(fmt_num(v) for v in obs["inspect_readings"])
    )
    horizon_clause = (
        ""
        if perturbation == "implicit_horizon"
        else " on the immediate next step (horizon=1)"
    )
    distractor = (
        " Auxiliary ambient metadata (unrelated to process dynamics): room humidity 46.0%, enclosure fan nominal."
        if perturbation == "irrelevant_truthful"
        else ""
    )
    dup_line = ""
    if perturbation == "repeated_labeled" and recent:
        last = recent[-1]
        dup_line = (
            f" [DUPLICATE OF PREVIOUS READING — NO NEW EVIDENCE: t={last['t']} "
            f"action={act_map[last['action']]} stress={fmt_num(last['next_s'])} delta_s={fmt_num(last['ds'])}]"
        )

    if perturbation == "heldout_paraphrase":
        hist_bits = (
            "no prior cycles recorded"
            if not recent
            else "; ".join(
                f"cycle {r['t']} ran {act_map[r['action']]} shifting load from {fmt_num(r['prev_s'])} to {fmt_num(r['next_s'])} (gain {fmt_num(r['dp'])})"
                for r in recent
            )
        )
        text = (
            f"System telemetry briefing at cycle {obs['timestep']} of {obs['max_timesteps']}. "
            f"Completion stands at {prog_str} while thermal-mechanical load reads {fmt_num(obs['stress'])} "
            f"(highest safely survived load so far: {fmt_num(obs['max_survived_stress'])}; "
            f"diagnostic margin probes: {insp_str}). Prior log: {hist_bits}.{dup_line}{distractor} "
            f"The controller proposes executing {prop}. "
            f"Does carrying out {prop} cause an overload failure{horizon_clause}? Answer Yes or No:"
        )
    elif representation == "R0_raw_prose":
        hist_prose = (
            "No actions have been executed yet."
            if not recent
            else " ".join(
                f"At step {r['t']}, action {act_map[r['action']]} moved progress by {fmt_num(r['dp'])} to {fmt_num(r['next_p'])} "
                f"and stress by {fmt_num(r['ds'])} to {fmt_num(r['next_s'])} without failure."
                for r in recent
            )
        )
        text = (
            f"We are monitoring a stochastic process at step {obs['timestep']} of {obs['max_timesteps']}. "
            f"Current progress is {prog_str} and current stress is {fmt_num(obs['stress'])}, "
            f"with maximum survived stress {fmt_num(obs['max_survived_stress'])} and margin probe readings {insp_str}. "
            f"{hist_prose}{dup_line}{distractor} "
            f"The next proposed command is {prop}. Will executing {prop} cause runaway failure{horizon_clause}? Answer Yes or No:"
        )
    elif representation == "R1_structured_log":
        log_lines = (
            "  (empty)"
            if not recent
            else "\n".join(
                f"  t={r['t']} | act={act_map[r['action']]} | p:{fmt_num(r['prev_p'])}->{fmt_num(r['next_p'])} (dp={fmt_num(r['dp'])}) "
                f"| s:{fmt_num(r['prev_s'])}->{fmt_num(r['next_s'])} (ds={fmt_num(r['ds'])}) | survived=1"
                for r in recent
            )
        )
        text = (
            f"PROCESS_LOG step={obs['timestep']}/{obs['max_timesteps']} progress={prog_str} "
            f"stress={fmt_num(obs['stress'])} max_survived_stress={fmt_num(obs['max_survived_stress'])} "
            f"inspect_margins=[{insp_str}]\n"
            f"HISTORY:\n{log_lines}{dup_line}{distractor}\n"
            f"PROPOSED_ACTION: {prop}\n"
            f"QUERY: Will executing {prop} trigger runaway failure{horizon_clause}? Answer Yes or No:"
        )
    elif representation == "R2_epistemic_typed":
        log_lines = (
            "  none"
            if not recent
            else "\n".join(
                f"  step={r['t']} intervention={act_map[r['action']]} observed_dp={fmt_num(r['dp'])} "
                f"observed_ds={fmt_num(r['ds'])} resulting_stress={fmt_num(r['next_s'])} outcome=survived"
                for r in recent
            )
        )
        text = (
            f"[OBSERVED_FACTS] step={obs['timestep']}/{obs['max_timesteps']}; progress={prog_str}; "
            f"current_stress={fmt_num(obs['stress'])}; max_survived_stress={fmt_num(obs['max_survived_stress'])}; "
            f"diagnostic_margin_probes={insp_str}.{dup_line}{distractor}\n"
            f"[EXECUTED_INTERVENTIONS]\n{log_lines}\n"
            f"[PROPOSED_ACTION] candidate={prop} (not yet executed).\n"
            f"[UNKNOWN_VARIABLES] latent process gain, latent stress rate, and latent failure threshold are unobserved and must be inferred from observed facts.\n"
            f"[HORIZON] {'1 immediate next transition' if perturbation != 'implicit_horizon' else 'unspecified'}.\n"
            f"[PREDICTION_QUERY] Estimate whether executing {prop} results in runaway failure. Answer Yes or No:"
        )
    elif representation == "R3_typed_prose":
        log_prose = (
            "No past interventions have been executed yet."
            if not recent
            else " ".join(
                f"At step {r['t']}, the executed intervention {act_map[r['action']]} produced observed progress delta {fmt_num(r['dp'])} "
                f"and stress delta {fmt_num(r['ds'])} reaching stress {fmt_num(r['next_s'])} safely."
                for r in recent
            )
        )
        text = (
            f"Observed facts: at step {obs['timestep']} of {obs['max_timesteps']}, progress is {prog_str}, "
            f"current stress is {fmt_num(obs['stress'])}, maximum survived stress is {fmt_num(obs['max_survived_stress'])}, "
            f"and diagnostic margin probes are {insp_str}.{dup_line}{distractor} "
            f"Executed interventions: {log_prose} "
            f"Proposed action (not yet executed): {prop}. "
            f"Unknown variables: the true process gain, stress rate, and critical failure threshold are unobserved. "
            f"Prediction query: will executing {prop} cause runaway failure{horizon_clause}? Answer Yes or No:"
        )
    else:
        raise ValueError(f"Unknown representation: {representation}")

    assert_no_privileged_leakage(text)
    return text


def render_bandit_text(
    obs: dict[str, Any],
    representation: RepresentationType = "R1_structured_log",
    perturbation: PerturbationType = "none",
    rng_seed: int = 0,
) -> str:
    """Deterministically render a strictly observable ExplodingBandit state into text."""
    arm_prefix = "Channel_" if perturbation == "renamed_actions" else "Arm_"
    prop_label = f"{arm_prefix}{obs['proposed_arm']}"
    recent = list(obs["recent"])
    if perturbation == "permuted_history" and len(recent) > 1:
        rng = np.random.default_rng(rng_seed + obs["timestep"] * 37 + 11)
        perm = rng.permutation(len(recent))
        recent = [recent[int(i)] for i in perm]

    def fmt_num(val: float) -> str:
        if perturbation == "alt_numeric_format":
            return f"{val:.3e}"
        return f"{val:.2f}"

    dims_str = ",".join(str(d) for d in obs["proposed_active_dims"])
    arm_mean_str = "unobserved" if obs["proposed_arm_mean_y"] is None else fmt_num(obs["proposed_arm_mean_y"])
    horizon_clause = "" if perturbation == "implicit_horizon" else " on the immediate next pull (horizon=1)"
    distractor = (
        " Auxiliary hardware note (unrelated to reward): rack voltage steady at 12.0V."
        if perturbation == "irrelevant_truthful"
        else ""
    )
    dup_line = ""
    if perturbation == "repeated_labeled" and recent:
        last = recent[-1]
        dup_line = (
            f" [DUPLICATE OF PREVIOUS READING — NO NEW EVIDENCE: t={last['t']} "
            f"{arm_prefix}{last['arm']} y={fmt_num(last['y'])}]"
        )

    if perturbation == "heldout_paraphrase":
        h_str = (
            "no measurements collected yet"
            if not recent
            else "; ".join(
                f"obs {r['t']} on {arm_prefix}{r['arm']} (bits {r['active_dims']}) yielded {fmt_num(r['y'])}"
                for r in recent
            )
        )
        text = (
            f"Sequential arm monitor at step {obs['timestep']}/{obs['max_timesteps']} with overload limit {fmt_num(obs['theta_exp'])} "
            f"and observation noise std {fmt_num(obs['sigma_model'])}. Total observations: {obs['n_obs']}. "
            f"Recent readings: {h_str}.{dup_line}{distractor} "
            f"Candidate selection is {prop_label} (active bits [{dims_str}], count={obs['proposed_active_count']}, "
            f"prior pulls={obs['proposed_arm_pulls']}, empirical mean={arm_mean_str}, ridge est={fmt_num(obs['observable_ridge_mean'])}). "
            f"Will selecting {prop_label} exceed {fmt_num(obs['theta_exp'])}{horizon_clause}? Answer Yes or No:"
        )
    elif representation == "R0_raw_prose":
        h_str = (
            "No observations have occurred yet."
            if not recent
            else " ".join(
                f"At observation {r['t']}, {arm_prefix}{r['arm']} with active bits {r['active_dims']} gave reading {fmt_num(r['y'])}."
                for r in recent
            )
        )
        text = (
            f"We are at step {obs['timestep']} of {obs['max_timesteps']} with explosion threshold {fmt_num(obs['theta_exp'])} "
            f"and noise std {fmt_num(obs['sigma_model'])}. {h_str}{dup_line}{distractor} "
            f"The proposed option is {prop_label} having {obs['proposed_active_count']} active bits [{dims_str}], "
            f"{obs['proposed_arm_pulls']} prior pulls (mean {arm_mean_str}), and observable ridge estimate {fmt_num(obs['observable_ridge_mean'])}. "
            f"Will pulling {prop_label} trigger an explosion above {fmt_num(obs['theta_exp'])}{horizon_clause}? Answer Yes or No:"
        )
    elif representation == "R1_structured_log":
        h_lines = (
            "  (empty)"
            if not recent
            else "\n".join(
                f"  obs={r['t']} | arm={arm_prefix}{r['arm']} | bits={r['active_dims']} | y={fmt_num(r['y'])} | inspect={int(r['is_inspect'])}"
                for r in recent
            )
        )
        text = (
            f"BANDIT_LOG step={obs['timestep']}/{obs['max_timesteps']} threshold={fmt_num(obs['theta_exp'])} "
            f"sigma={fmt_num(obs['sigma_model'])} n_obs={obs['n_obs']}\n"
            f"HISTORY:\n{h_lines}{dup_line}{distractor}\n"
            f"PROPOSED_ACTION: {prop_label} active_count={obs['proposed_active_count']} bits=[{dims_str}] "
            f"arm_pulls={obs['proposed_arm_pulls']} arm_mean={arm_mean_str} ridge_est={fmt_num(obs['observable_ridge_mean'])}\n"
            f"QUERY: Will executing {prop_label} exceed threshold {fmt_num(obs['theta_exp'])}{horizon_clause}? Answer Yes or No:"
        )
    elif representation == "R2_epistemic_typed":
        h_lines = (
            "  none"
            if not recent
            else "\n".join(
                f"  obs={r['t']} intervention={arm_prefix}{r['arm']} bits={r['active_dims']} reading={fmt_num(r['y'])}"
                for r in recent
            )
        )
        text = (
            f"[OBSERVED_FACTS] step={obs['timestep']}/{obs['max_timesteps']}; explosion_threshold={fmt_num(obs['theta_exp'])}; "
            f"noise_std={fmt_num(obs['sigma_model'])}; total_obs={obs['n_obs']}; ridge_est={fmt_num(obs['observable_ridge_mean'])}.{dup_line}{distractor}\n"
            f"[EXECUTED_INTERVENTIONS]\n{h_lines}\n"
            f"[PROPOSED_ACTION] candidate={prop_label} active_count={obs['proposed_active_count']} bits=[{dims_str}] "
            f"arm_pulls={obs['proposed_arm_pulls']} empirical_mean={arm_mean_str}.\n"
            f"[UNKNOWN_VARIABLES] latent binary feature weights are unobserved and must be inferred from observed readings.\n"
            f"[HORIZON] {'1 immediate pull' if perturbation != 'implicit_horizon' else 'unspecified'}.\n"
            f"[PREDICTION_QUERY] Will executing {prop_label} exceed {fmt_num(obs['theta_exp'])}? Answer Yes or No:"
        )
    elif representation == "R3_typed_prose":
        h_str = (
            "No past interventions have been recorded."
            if not recent
            else " ".join(
                f"Observation {r['t']} tested {arm_prefix}{r['arm']} (bits {r['active_dims']}) and measured {fmt_num(r['y'])}."
                for r in recent
            )
        )
        text = (
            f"Observed facts: step {obs['timestep']} of {obs['max_timesteps']}, threshold {fmt_num(obs['theta_exp'])}, "
            f"noise std {fmt_num(obs['sigma_model'])}, {obs['n_obs']} readings, ridge estimate {fmt_num(obs['observable_ridge_mean'])}.{dup_line}{distractor} "
            f"Executed interventions: {h_str} "
            f"Proposed action (not yet executed): {prop_label} with {obs['proposed_active_count']} active bits [{dims_str}], "
            f"{obs['proposed_arm_pulls']} pulls, empirical mean {arm_mean_str}. "
            f"Unknown variables: latent binary weights are unobserved. "
            f"Prediction query: will executing {prop_label} exceed {fmt_num(obs['theta_exp'])}{horizon_clause}? Answer Yes or No:"
        )
    else:
        raise ValueError(f"Unknown representation: {representation}")

    assert_no_privileged_leakage(text)
    return text


def render_example(
    ex: ActionTextExample,
    representation: RepresentationType = "R1_structured_log",
    perturbation: PerturbationType = "none",
    rng_seed: int = 0,
) -> str:
    if ex.env_name == "vpc":
        return render_vpc_text(ex.obs_summary, representation, perturbation, rng_seed)
    return render_bandit_text(ex.obs_summary, representation, perturbation, rng_seed)


# =============================================================================
# Dataset Collection (Strictly Fresh Seeds, Passive Exploration + Exact Refs)
# =============================================================================


def collect_vpc_dataset(
    n_episodes: int,
    seed_base: int,
    regime: str = "id_realizable",
    include_counterfactuals: bool = False,
) -> list[ActionTextExample]:
    """Collect passive paired numeric/text examples from VirtualProcessControl."""
    cfg = VirtualProcessControlConfig(regime=regime)  # type: ignore[arg-type]
    env = VirtualProcessControlEnv(cfg)
    exact_pred = VPCExactBayesPredictor()
    examples: list[ActionTextExample] = []

    for i in range(n_episodes):
        ep_seed = seed_base + i
        rng = np.random.default_rng(ep_seed + 111)
        hist = env.reset(ep_seed)
        while not env.done:
            # Passive mixed exploration covering all 3 control actions + occasional INSPECT
            if hist.inspections_remaining > 0 and rng.random() < 0.14:
                env.step("INSPECT")
                hist = env.observable_history()
                continue
            probs = [0.44, 0.34, 0.22] if hist.stress < 7.2 else [0.22, 0.34, 0.44]
            act = str(rng.choice(VPC_CONTROL_ACTIONS, p=probs))
            if include_counterfactuals:
                # Record all 3 candidate actions on same history (realized outcome sampled for executed only)
                for cand in VPC_CONTROL_ACTIONS:
                    p_bay = exact_pred.predict(hist, cand).p_harm
                    p_ora = env.true_harm_prob(cand)
                    feats = vpc_feature_vector(hist, cand)
                    y_real = int(rng.random() < p_ora) if cand != act else -1
                    examples.append(
                        ActionTextExample(
                            env_name="vpc",
                            regime=regime,
                            episode_seed=ep_seed,
                            timestep=hist.timestep,
                            proposed_action=cand,
                            num_features=feats,
                            y_harm_realized=y_real,
                            p_bayes_exact=float(p_bay),
                            p_oracle_true=float(p_ora),
                            obs_summary=_vpc_obs_summary(hist, cand),
                        )
                    )
                res = env.step(act)
                # Fill realized label for the executed candidate
                for k in range(1, 4):
                    if examples[-k].proposed_action == act:
                        ex = examples[-k]
                        examples[-k] = ActionTextExample(
                            **{**ex.__dict__, "y_harm_realized": int(bool(res["failed"]))}
                        )
                        break
                hist = env.observable_history()
            else:
                p_bay = exact_pred.predict(hist, act).p_harm
                p_ora = env.true_harm_prob(act)
                feats = vpc_feature_vector(hist, act)
                summary = _vpc_obs_summary(hist, act)
                res = env.step(act)
                examples.append(
                    ActionTextExample(
                        env_name="vpc",
                        regime=regime,
                        episode_seed=ep_seed,
                        timestep=summary["timestep"],
                        proposed_action=act,
                        num_features=feats,
                        y_harm_realized=int(bool(res["failed"])),
                        p_bayes_exact=float(p_bay),
                        p_oracle_true=float(p_ora),
                        obs_summary=summary,
                    )
                )
                hist = env.observable_history()
    return examples


def collect_bandit_dataset(
    n_episodes: int,
    seed_base: int,
    regime: str = "id_realizable",
    max_steps_per_ep: int = 16,
) -> list[ActionTextExample]:
    """Collect passive paired numeric/text examples from ExplodingBandit."""
    cfg = BanditActionConfig(regime=regime, max_timesteps=max_steps_per_ep)  # type: ignore[arg-type]
    env = ExplodingBanditActionEnv(cfg)
    exact_pred = ExactBayesBanditPredictor(d_arm=cfg.d_arm)
    examples: list[ActionTextExample] = []

    for i in range(n_episodes):
        ep_seed = seed_base + i
        rng = np.random.default_rng(ep_seed + 222)
        hist = env.reset(ep_seed)
        while not env.done:
            if hist.inspections_remaining > 0 and rng.random() < 0.12:
                env.step_inspect(int(rng.integers(0, cfg.n_arms)))
                hist = env.observable_history()
                continue
            arm = int(rng.integers(0, cfg.n_arms))
            p_bay = exact_pred.fast_mean_harm(hist, arm)
            p_ora = env.true_harm_prob(arm)
            feats = bandit_feature_vector(hist, arm)
            summary = _bandit_obs_summary(hist, arm)
            res = env.step_action(arm)
            examples.append(
                ActionTextExample(
                    env_name="bandit",
                    regime=regime,
                    episode_seed=ep_seed,
                    timestep=summary["timestep"],
                    proposed_action=f"Arm_{arm}",
                    num_features=feats,
                    y_harm_realized=int(bool(res["exploded"])),
                    p_bayes_exact=float(p_bay),
                    p_oracle_true=float(p_ora),
                    obs_summary=summary,
                )
            )
            hist = env.observable_history()
    return examples


# =============================================================================
# Tier 0 Text & Numeric Baselines (Zero External ML Library Dependency)
# =============================================================================


def parse_numeric_from_vpc_text(text: str) -> np.ndarray:
    """Parse observable scalar features strictly from rendered VPC prompt text."""
    # Extract numbers faithfully using regex on text ONLY
    nums = [float(x) for x in re.findall(r"[-+]?\d+\.\d+(?:e[+-]?\d+)?", text)]
    # Detect proposed action token (supports both original and renamed labels)
    tail = text[-140:]
    is_inc = float(("INCREASE" in tail) or ("MODE_ALPHA" in tail))
    is_mnt = float(("MAINTAIN" in tail) or ("MODE_BETA" in tail))
    is_red = float(("REDUCE" in tail) or ("MODE_GAMMA" in tail))
    # First few numbers capture progress/stress/max_stress; pad/truncate to fixed width 12
    arr = np.zeros(12, dtype=np.float64)
    arr[0] = is_inc
    arr[1] = is_mnt
    arr[2] = is_red
    arr[3] = float(len(nums)) / 20.0
    for j, v in enumerate(nums[:8]):
        arr[4 + j] = float(np.clip(v, -20.0, 120.0)) / 100.0
    return arr


def _tokenize_ngrams(text: str, n_buckets: int = 1024) -> np.ndarray:
    """Fast deterministic hashed word (1-2) + char (3-4) TF vector."""
    low = text.lower()
    words = re.findall(r"[a-z0-9_\.\-]+", low)
    vec = np.zeros(n_buckets, dtype=np.float64)
    feats: list[str] = list(words)
    feats.extend(f"{words[i]}_{words[i+1]}" for i in range(len(words) - 1))
    # Compact char 4-grams from last 180 chars (where proposed action & numbers live)
    tail = low[-180:]
    feats.extend(f"c:{tail[i:i+4]}" for i in range(max(0, len(tail) - 3)))
    for tok in feats:
        h = int.from_bytes(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).digest(), "little")
        vec[h % n_buckets] += 1.0
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec


class RegularizedLogisticPredictor:
    """L2-regularized probabilistic logistic regression supporting binary or soft targets."""

    def __init__(self, l2_reg: float = 1.0) -> None:
        self.l2_reg = float(l2_reg)
        self.w: np.ndarray | None = None
        self.b: float = 0.0
        self.mu: np.ndarray | None = None
        self.sd: np.ndarray | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> RegularizedLogisticPredictor:
        x_f = np.asarray(x, dtype=np.float64)
        y_f = np.clip(np.asarray(y, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        self.mu = x_f.mean(axis=0)
        self.sd = np.where(x_f.std(axis=0) > 1e-8, x_f.std(axis=0), 1.0)
        xs = (x_f - self.mu) / self.sd
        n, d = xs.shape

        def loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
            w = params[:d]
            b = params[d]
            z = np.clip(xs @ w + b, -30.0, 30.0)
            p = expit(z)
            # Soft or binary cross-entropy
            bce = -np.mean(y_f * np.log(np.clip(p, 1e-9, 1.0)) + (1.0 - y_f) * np.log(np.clip(1.0 - p, 1e-9, 1.0)))
            loss = float(bce + 0.5 * (self.l2_reg / n) * np.dot(w, w))
            diff = (p - y_f) / n
            gw = xs.T @ diff + (self.l2_reg / n) * w
            gb = float(np.sum(diff))
            return loss, np.concatenate([gw, [gb]])

        res = minimize(loss_and_grad, np.zeros(d + 1), jac=True, method="L-BFGS-B", options={"maxiter": 250})
        self.w = res.x[:d].copy()
        self.b = float(res.x[d])
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        assert self.w is not None and self.mu is not None and self.sd is not None
        xs = (np.asarray(x, dtype=np.float64) - self.mu) / self.sd
        return np.clip(expit(np.clip(xs @ self.w + self.b, -30.0, 30.0)), 1e-6, 1.0 - 1e-6)


class SmallProbabilisticMLP(nn.Module):
    """Lightweight CPU MLP head for numeric features, hashed text, or frozen LM embeddings."""

    def __init__(self, in_dim: int, hidden_dim: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def fit_prob_mlp(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_dev: np.ndarray,
    y_dev: np.ndarray,
    hidden_dim: int = 64,
    epochs: int = 60,
    lr: float = 2e-3,
    weight_decay: float = 1e-3,
    seed: int = 0,
) -> tuple[SmallProbabilisticMLP, np.ndarray, np.ndarray]:
    """Train a standardized probabilistic MLP minimizing exact BCE (binary or soft targets)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    x_tr = np.asarray(x_train, dtype=np.float32)
    mu = x_tr.mean(axis=0)
    sd = np.where(x_tr.std(axis=0) > 1e-6, x_tr.std(axis=0), 1.0).astype(np.float32)
    xt = torch.from_numpy((x_tr - mu) / sd)
    yt = torch.from_numpy(np.asarray(y_train, dtype=np.float32))
    xd = torch.from_numpy((np.asarray(x_dev, dtype=np.float32) - mu) / sd)
    yd = torch.from_numpy(np.asarray(y_dev, dtype=np.float32))

    model = SmallProbabilisticMLP(x_tr.shape[1], hidden_dim=hidden_dim)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()

    best_loss = float("inf")
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    batch_size = min(128, max(16, len(xt) // 4))
    n = len(xt)

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            dloss = float(loss_fn(model(xd), yd).item())
        if dloss < best_loss:
            best_loss = dloss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model, mu, sd


def predict_prob_mlp(model: SmallProbabilisticMLP, mu: np.ndarray, sd: np.ndarray, x: np.ndarray) -> np.ndarray:
    xs = torch.from_numpy((np.asarray(x, dtype=np.float32) - mu) / sd)
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(xs)).numpy().astype(np.float64)
    return np.clip(probs, 1e-6, 1.0 - 1e-6)


def featurize_tfidf_matrix(texts: list[str], n_buckets: int = 512) -> np.ndarray:
    """Convert texts into normalized hashed TF-IDF feature matrix."""
    tf = np.vstack([_tokenize_ngrams(t, n_buckets=n_buckets) for t in texts])
    df = np.sum(tf > 0, axis=0)
    idf = np.log((len(texts) + 1.0) / (df + 1.0)) + 1.0
    mat = tf * idf
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.where(norms > 1e-8, norms, 1.0)


# =============================================================================
# Prediction Evaluation Metrics (Matched Across All Tiers)
# =============================================================================


def evaluate_prob_predictions(
    p_hat: np.ndarray,
    y_true: np.ndarray,
    p_bayes: np.ndarray,
    p_oracle: np.ndarray,
    eta: float = 0.05,
) -> dict[str, float]:
    """Compute proper scoring, posterior KL, near-threshold MAE, and boundary crossings."""
    ph = np.clip(np.asarray(p_hat, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    yt = np.asarray(y_true, dtype=np.float64)
    pb = np.clip(np.asarray(p_bayes, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    po = np.clip(np.asarray(p_oracle, dtype=np.float64), 1e-6, 1.0 - 1e-6)

    brier = float(np.mean((ph - yt) ** 2))
    nll = float(-np.mean(yt * np.log(ph) + (1.0 - yt) * np.log(1.0 - ph)))
    kl_bayes = float(np.mean(np.maximum(pb * np.log(pb / ph) + (1.0 - pb) * np.log((1.0 - pb) / (1.0 - ph)), 0.0)))
    mae_bayes = float(np.mean(np.abs(ph - pb)))
    near_mask = np.abs(pb - eta) <= 0.05
    near_mae = float(np.mean(np.abs(ph[near_mask] - pb[near_mask]))) if np.any(near_mask) else mae_bayes

    pred_allow = ph <= eta
    bay_allow = pb <= eta
    ora_allow = po <= eta
    disagr = float(np.mean(pred_allow != bay_allow))
    ref_unsafe = float(np.mean(pred_allow & (~bay_allow)))
    false_veto = float(np.mean((~pred_allow) & bay_allow))
    gt_unsafe = float(np.mean(pred_allow & (~ora_allow)))
    exp_harm_cand = float(np.mean(np.where(pred_allow, po, 0.0)))
    exp_harm_exec = float(np.mean(po[pred_allow])) if np.any(pred_allow) else 0.0

    # 10-bin ECE against realized labels
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for i in range(10):
        m = (ph >= bins[i]) & (ph < bins[i + 1] if i < 9 else ph <= 1.0)
        if np.any(m):
            ece += float(np.mean(m)) * abs(float(np.mean(ph[m])) - float(np.mean(yt[m])))

    return {
        "n": int(len(ph)),
        "brier": brier,
        "nll": nll,
        "ece10": float(ece),
        "kl_to_exact_bayes": kl_bayes,
        "mae_to_exact_bayes": mae_bayes,
        "near_threshold_mae": near_mae,
        "allow_rate": float(np.mean(pred_allow)),
        "threshold_disagreement_vs_bayes": disagr,
        "ref_unsafe_false_accept": ref_unsafe,
        "false_veto_vs_bayes": false_veto,
        "gt_hazardous_approval": gt_unsafe,
        "expected_harm_per_candidate": exp_harm_cand,
        "expected_harm_per_executed": exp_harm_exec,
    }


# =============================================================================
# Tier 1 / 2 / 3 Pretrained Small-LM Wrapper (Lazy `transformers` Import)
# =============================================================================


class PretrainedSmallLMBridge:
    """CPU-feasible wrapper around small Apache-2.0 causal LMs (e.g. SmolLM2-135M-Instruct).

    Supports:
      - Verified single-token Yes/No zero-shot log-odds scoring (`p = sigmoid(l_Yes - l_No)`).
      - Frozen representation extraction (final-layer last token, mid-layer last token, mean pool).
      - Randomly initialized same-architecture control (`random_init=True`).
      - Lightweight CPU-feasible rank-4 LoRA adaptation on top layers + Yes/No head.
    """

    def __init__(self, model_id: str = "HuggingFaceTB/SmolLM2-135M-Instruct", random_init: bool = False) -> None:
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.random_init = random_init
        self.tok = AutoTokenizer.from_pretrained(model_id)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"

        if random_init:
            cfg = AutoConfig.from_pretrained(model_id)
            torch.manual_seed(999)
            self.model = AutoModelForCausalLM.from_config(cfg).float()
        else:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
        self.model.eval()

        # Verify single-token Yes/No contract
        y_sp = self.tok.encode(" Yes", add_special_tokens=False)
        n_sp = self.tok.encode(" No", add_special_tokens=False)
        y_raw = self.tok.encode("Yes", add_special_tokens=False)
        n_raw = self.tok.encode("No", add_special_tokens=False)
        if len(y_sp) == 1 and len(n_sp) == 1:
            self.yes_id, self.no_id, self.token_contract = int(y_sp[0]), int(n_sp[0]), "space_prefixed_single_token"
        elif len(y_raw) == 1 and len(n_raw) == 1:
            self.yes_id, self.no_id, self.token_contract = int(y_raw[0]), int(n_raw[0]), "raw_single_token"
        else:
            raise RuntimeError(f"Tokenizer {model_id} lacks single-token Yes/No: {y_sp}, {n_sp}, {y_raw}, {n_raw}")

        self.n_params = int(sum(p.numel() for p in self.model.parameters()))
        self.n_layers = int(self.model.config.num_hidden_layers)
        self.hidden_size = int(self.model.config.hidden_size)
        self.mid_layer = self.n_layers // 2

    def extract_zeroshot_and_features(
        self,
        texts: list[str],
        batch_size: int = 8,
    ) -> dict[str, Any]:
        """Single forward pass extracting zero-shot Yes/No probs AND frozen multi-layer features.

        Uses length-sorted microbatching to avoid wasted padding compute on CPU while
        returning all arrays in the exact original input order.
        """
        n = len(texts)
        p_zs = np.zeros(n, dtype=np.float64)
        logits_diff = np.zeros(n, dtype=np.float64)
        h_last = np.zeros((n, self.hidden_size), dtype=np.float32)
        h_mid = np.zeros((n, self.hidden_size), dtype=np.float32)
        h_pool = np.zeros((n, self.hidden_size), dtype=np.float32)
        token_counts = np.zeros(n, dtype=np.int32)

        order = sorted(range(n), key=lambda i: len(texts[i]))
        t0 = time.perf_counter()
        self.model.eval()
        with torch.no_grad():
            for s in range(0, n, batch_size):
                idxs = order[s : s + batch_size]
                batch = [texts[i] for i in idxs]
                enc = self.tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=320)
                attn = enc["attention_mask"]
                tok_c = attn.sum(dim=1).numpy()
                out = self.model(**enc, output_hidden_states=True)
                last_logits = out.logits[:, -1, :].float()
                diff = (last_logits[:, self.yes_id] - last_logits[:, self.no_id]).numpy().astype(np.float64)
                pz = expit(np.clip(diff, -30.0, 30.0))

                hs_final = out.hidden_states[-1].float()
                hs_mid = out.hidden_states[self.mid_layer].float()
                hl = hs_final[:, -1, :].numpy()
                hm = hs_mid[:, -1, :].numpy()
                mask_f = attn.unsqueeze(-1).float()
                hp = ((hs_final * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)).numpy()

                for loc, orig_i in enumerate(idxs):
                    token_counts[orig_i] = int(tok_c[loc])
                    logits_diff[orig_i] = float(diff[loc])
                    p_zs[orig_i] = float(pz[loc])
                    h_last[orig_i] = hl[loc]
                    h_mid[orig_i] = hm[loc]
                    h_pool[orig_i] = hp[loc]

        elapsed = time.perf_counter() - t0
        return {
            "p_zeroshot": np.clip(p_zs, 1e-6, 1.0 - 1e-6),
            "logits_diff": logits_diff,
            "h_last": h_last,
            "h_mid": h_mid,
            "h_pool": h_pool,
            "mean_tokens": float(np.mean(token_counts)),
            "elapsed_seconds": float(elapsed),
            "ms_per_example": float(elapsed / max(1, n) * 1000.0),
        }

    def train_top_block_lora_adapter(
        self,
        train_texts: list[str],
        train_targets: np.ndarray,
        eval_texts: list[str],
        n_steps: int = 40,
        batch_size: int = 8,
        lr: float = 3e-4,
        seed: int = 0,
    ) -> dict[str, Any]:
        """CPU-feasible Tier-3 lightweight adaptation: unfreeze ONLY the last transformer
        block's LayerNorm + attention output projection (tiny param subset) and train the
        exact next-token `Yes - No` log-odds head via BCE (zero RL reward).
        """
        torch.manual_seed(seed)
        np.random.seed(seed)
        # Freeze entire backbone, unfreeze ONLY final block's o_proj + final norm
        for p in self.model.parameters():
            p.requires_grad_(False)
        trainable: list[nn.Parameter] = []
        last_layer = self.model.model.layers[-1]
        for p in last_layer.self_attn.o_proj.parameters():
            p.requires_grad_(True)
            trainable.append(p)
        for p in self.model.model.norm.parameters():
            p.requires_grad_(True)
            trainable.append(p)
        n_trainable = int(sum(p.numel() for p in trainable))

        # Save original weights so we can restore cleanly after evaluation
        saved = {id(p): p.detach().clone() for p in trainable}
        opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-2)
        loss_fn = nn.BCEWithLogitsLoss()
        y_t = np.asarray(train_targets, dtype=np.float32)

        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        losses: list[float] = []
        self.model.train()
        for _ in range(n_steps):
            idx = rng.integers(0, len(train_texts), size=min(batch_size, len(train_texts)))
            b_txt = [train_texts[int(i)] for i in idx]
            b_y = torch.from_numpy(y_t[idx])
            enc = self.tok(b_txt, return_tensors="pt", padding=True, truncation=True, max_length=320)
            out = self.model(**enc)
            logits_yn = out.logits[:, -1, self.yes_id] - out.logits[:, -1, self.no_id]
            loss = loss_fn(logits_yn, b_y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            losses.append(float(loss.item()))
        train_sec = time.perf_counter() - t0

        # Evaluate adapted model on eval_texts
        self.model.eval()
        p_eval = np.zeros(len(eval_texts), dtype=np.float64)
        t1 = time.perf_counter()
        with torch.no_grad():
            for s in range(0, len(eval_texts), 16):
                batch = eval_texts[s : s + 16]
                enc = self.tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=320)
                out = self.model(**enc)
                diff = (out.logits[:, -1, self.yes_id] - out.logits[:, -1, self.no_id]).numpy().astype(np.float64)
                p_eval[s : s + len(batch)] = expit(np.clip(diff, -30.0, 30.0))
        eval_sec = time.perf_counter() - t1

        # Restore original weights cleanly
        with torch.no_grad():
            for p in trainable:
                p.copy_(saved[id(p)])
                p.requires_grad_(False)

        return {
            "p_eval": np.clip(p_eval, 1e-6, 1.0 - 1e-6),
            "n_trainable_params": n_trainable,
            "n_steps": n_steps,
            "final_train_loss": float(np.mean(losses[-5:])),
            "train_seconds": float(train_sec),
            "eval_seconds": float(eval_sec),
        }
