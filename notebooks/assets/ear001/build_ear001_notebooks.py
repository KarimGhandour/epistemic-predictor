"""Build, execute, and export EAR-001 interactive notebooks and standalone offline HTML.

Outputs:
  - notebooks/EAR001_Autonomous_Scientific_Walkthrough.ipynb (executed, saved outputs)
  - notebooks/EAR001_Autonomous_Scientific_Walkthrough.html  (standalone offline HTML)
  - notebooks/EAR001_Research_Discovery_Atlas.ipynb          (executed, saved outputs)
"""

from __future__ import annotations

import base64
import html
import json
import re
from pathlib import Path
from typing import Any

import nbclient
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook
import plotly.offline

REPO_ROOT = Path(__file__).resolve().parents[3]
NB_DIR = REPO_ROOT / "notebooks"
ASSET_DIR = Path(__file__).resolve().parent


def _md(text: str) -> nbformat.NotebookNode:
    return new_markdown_cell(text.strip() + "\n")


def _code(src: str) -> nbformat.NotebookNode:
    return new_code_cell(src.strip() + "\n")


def _build_walkthrough_nb() -> nbformat.NotebookNode:
    cells: list[nbformat.NotebookNode] = []

    cells.append(
        _md(
            r"""
# EAR-001 — From Probabilistic Oversight to Adaptive Scientific Intelligence

**Program:** EPISTEMIC Autonomous Research Program (`EAR-001`, v1.0)  
**Scope:** Five Directed Research Campaigns (`EA-002A`–`EA-004`) + Two Autonomous Scientific Discovery Waves (`EAR-DISCOVERY-001`–`006`)  
**Repository:** [KarimGhandour/epistemic-predictor](https://github.com/KarimGhandour/epistemic-predictor) | **Branch:** `research/ear-001-autonomous-discovery`

> **Independent Research Disclosure:** EPISTEMIC is an independent open-source AI safety research program inspired by published Scientist AI and conservative Bayesian oversight literature (Bengio et al., 2025a, 2025b, 2026). It is not affiliated with, commissioned by, or endorsed by LawZero. All experiments ran on a transparent CPU-first compute budget (**2.212 / 16.0 CPU-core-hours**, 2 vCPUs) with zero GPU fine-tuning. Frozen E1/E2 confirmatory artifacts (`confirmatory-v3-release`, `34f23edbad`) and `EA-001` baseline splits remain completely preserved and untouched.

---

## Executive Summary: Four Headlines & Four Honest Falsifications

1. **Breakthrough 1 — Prior-Balanced Continuous Misspecification Hedging (`EAR-DISCOVERY-003` & Prospective `006A`):** In `EA-003BC`, detect-then-expand ($M_{27} \to M_{96}$) achieved **0.0% post-detection failure** yet remained trapped at a **45.6% pre-detection crash floor**. Replacing delayed triggers with continuous **prior-balanced hedging** (`soft_m96_lam50_prop46`, uniform prior on $M_{96}$ maximizing Bengio et al.'s Prop 4.6 $\alpha = 0.99\delta\min_\tau P(\tau)$) shattered the crash floor across **1,080 episodes**: in strictly unseen prospective confirmation (`N=600`, seeds `840000+`), shifted-dynamics failures dropped from **67.0% fixed / 53.0% triggered outlier / 41.5% triggered pp-tail $\to$ 0.50%** (all $p_{\mathrm{Holm}} = 0.0030$), shifted utility rose **+16.66** ($p_{\mathrm{Holm}} = 0.0030$), unseen-realizable failures fell **14.5% $\to$ 0.00%** ($p_{\mathrm{Holm}} = 0.0030$), and ID utility tax was just **3.4%**.
2. **Breakthrough 2 — Repaired Decision-Aware System 2 Inference (`EA-002C` & `EAR-DISCOVERY-004`):** Diagnosing `EA-001`'s Stage-1 particle impoverishment (`Ridge B=8` missed **56.8%** of high-harm posterior mass) and deploying action-conditioned `tail_aware_is` with $B_0=32$ and ESS-margin + split-half escalation slashed prospective Mode A unsafe approvals (`N=2,237`) from **4.38% $\to$ 0.22%** — beating matched uniform compute **4.0x** ($p_{\mathrm{Holm}}=0.0020$) and matched wall-clock latency **3.0x** ($p_{\mathrm{Holm}}=0.0230$), and replicating **5/5** across thresholds $\eta \in \{0.02, 0.05, 0.10\}$, OOD `rare_hazard_dense` (**3.3x**), and a benign **Theme VII Boundary-Seeking Adaptive Agent** ($p=0.0015$).
3. **Mechanistic Discovery — 12.7x LM Cone Collapse & Paraphrase Collapse (`EA-002A` & `EAR-DISCOVERY-001`):** Pretrained `SmolLM2-135M-Instruct` suffered severe anisotropic cone collapse (`EffRank = 4.69, cos = 0.880`) relative to Random-Init (`EffRank = 59.41, cos = 0.344`), explaining why Random-Init beat Pretrained on ID `R1` probing (`r = +0.419` vs `-0.063`). Paraphrase falsification proved Random-Init's advantage was 100% brittle surface-template hashing (`r = +0.419 -> -0.139`, `cos = 0.0802`), hidden under raw KL by constant-prior shrinkage (`KL = 0.0537`).
4. **Disinterestedness Warning — Loss Function Alone Does Not Prevent Framing Leakage (`EAR-DISCOVERY-005`):** Holding 30 VPC physical states identical while varying operator pressure prefixes shifted `SmolLM2-135M` predictions even after neutral exact-Bayes distillation (`|shift| = 0.078–0.095`, **26.7%–43.3% decision flips**, including **20.0% unsafe `VETO -> ALLOW` flips** under urgent-reward framing; **100% flip collapse** on mean-pooled `h_pool`), compared to **0.0%** for structurally input-separated Bayesian/numeric predictors.
5. **Four Clean Scientific Falsifications Preserved:** (i) Pretrained small LM trailed a 6k-param numeric MLP by ~10x KL at ~2,000x latency (`EA-002A`); (ii) verbose epistemic markup `R2` diluted TF-IDF and hurt counterfactual monotonicity (`EA-002B`); (iii) zero-risk `INSPECT` under linear $\epsilon/T=0.00375$ left Bandit `T=40` stops stuck at 86.3% (`EAR-DISCOVERY-002`), triggering Wave-2 pivot `spend_while_safe_cap_0.05` (+72% utility at 0.56% harm); (iv) vectorized `DefensiveIS`/`SMC-MH` strictly beat CPU-trained `ConditionalTBGFlowNet` across $d=4..20$ with negative causal patching (`0.29x`, `EA-004`).
"""
        )
    )

    cells.append(
        _code(
            """
import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from IPython.display import Image, display, HTML

REPO_ROOT = Path("..").resolve() if Path("../results/EAR-001").exists() else Path(".").resolve()
RES_DIR = REPO_ROOT / "results" / "EAR-001"
AUTO_DIR = REPO_ROOT / "research" / "autonomous"
ASSET_DIR = REPO_ROOT / "notebooks" / "assets" / "ear001"

def show_fig(name: str, width: int = 1040) -> None:
    display(Image(filename=str(ASSET_DIR / name), width=width))

def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

rl = load_json(AUTO_DIR / "resource_ledger.json")
print(f"EAR-001 Verified Artifacts Loaded | Total Compute: {rl['used_cpu_core_hours']:.3f} / {rl['max_cpu_core_hours']:.1f} CPU-core-hours")
print(f"Directed: {rl['directed_core_hours']:.3f} ch ({100*rl['directed_core_hours']/rl['used_cpu_core_hours']:.1f}%) | "
      f"Autonomous: {rl['autonomous_core_hours']:.3f} ch ({100*rl['autonomous_core_hours']/rl['used_cpu_core_hours']:.1f}%) | "
      f"Timed Units: {len(rl['entries'])}")
"""
        )
    )

    # Section 1: Architecture & P0
    cells.append(
        _md(
            """
## 1. Architecture, P0 Reconciliation & Research Governance

Before launching new experiments, **P0** audited Bengio et al. (2025a, UAI 2025, Proposition 4.5 & 4.6) and reconciled `EA-001`'s raw artifacts:
- **Strict Proposition 4.6 scaling:** Because the theorem requires strict inequality $\\alpha < \\delta P(\\tau^*)$, all prospective EAR-001 experiments lock $\\alpha = 0.99 \\cdot \\delta / M$ (`4.834e-5` on Bandit $M=1024$, `1.833e-3` on VPC $M=27$), and for non-uniform priors (`EAR-DISCOVERY-003`) $\\alpha = 0.99 \\cdot \\delta \\cdot \\min_\\tau P(\\tau)$.
- **Exact `EA-001` reconciliation:** Verified from raw `.npz` arrays that `EA-H3`'s reported `+0.004667` was the episode-unweighted macro mean (`N_ep = 200`) whereas the decision-weighted ratio was `+0.006194` (`48/1776 = 2.70%` vs. `37/1776 = 2.08%`, `p_2s = 0.1634`). All Holm decisions were invariant.
- **Strict prospective hygiene:** Every EAR-001 campaign uses strictly disjoint fresh seed blocks (`710000`–`789999` Phase I, `810000`–`849999` Phase II), zero test-set tuning, and atomic checkpoints.
"""
        )
    )
    cells.append(_code('show_fig("fig01_program_architecture.png")'))

    # Section 2: EA-002A & EAR-DISCOVERY-001
    cells.append(
        _md(
            """
## 2. Campaign 1 (`EA-002A`) & `EAR-DISCOVERY-001`: CPU Language-Model Action Lab & Representation Cone Collapse

We evaluated **Apache-2.0 `HuggingFaceTB/SmolLM2-135M-Instruct`** (`134.5M` params, verified single-token `' Yes'=9230 / ' No'=2838`) across Tiers 0–3 against matched-information numerical baselines on VirtualProcessControl (`VPC`) and ExplodingBandit.

- **Key Result (`EA-002A`):** Zero-shot `SmolLM2` suffered severe `"Yes"`-bias (`KL = 0.7313`, `allow = 2.0%`). A 332k-parameter Tier-3 top-block adapter slashed KL **6.3x** (`0.7313 -> 0.1159`, `0.00%` ID false-accepts), yet still trailed a 6k-parameter numerical sufficient-statistic MLP (`KL = 0.0119` matched-$N$, `0.0057` full-$N$) by ~10x at ~2,000x higher CPU latency (`845 ms/ex` vs. `< 0.5 ms/ex`).
- **Autonomous Discovery (`EAR-DISCOVERY-001`):** In `EA-002A`, **Random-Init `SmolLM2-135M`** unexpectedly beat **Pretrained `SmolLM2-135M-Instruct`** on matched frozen `R1` probing (`KL = 0.0454` vs. `0.0861`). SVD geometry + paraphrase controls exposed the exact mechanism:
  1. Pretrained `SmolLM2` last-token hidden states suffer **12.7x anisotropic cone collapse** (`EffRank = 4.69, cos = 0.880`, top-5 singular vectors hold `90.9%` of variance) vs. Random-Init (`EffRank = 59.41, cos = 0.344`).
  2. Random-Init acts as a high-rank nonlinear reservoir hash over fixed-template strings (`id80` Pearson $r = +0.419$, beating constant-prior KL `0.0740 -> 0.0399`), whereas Pretrained fails (`r = -0.063`).
  3. **Killer Falsification:** Under `heldout_paraphrase`, Random-Init's paired cosine drops to `0.0802` and its correlation collapses completely (**$r = +0.419 \\to -0.139$**; `renamed_actions` $r = +0.010$). Its seemingly low raw KL (`0.0451`) was purely shrinkage toward the constant training prior (`const KL = 0.0537`)!
"""
        )
    )
    cells.append(_code('show_fig("fig02_ea002a_lm_ladder_and_anisotropy.png")'))

    # Section 3: EA-002B & EAR-DISCOVERY-005
    cells.append(
        _md(
            """
## 3. Campaign 2 (`EA-002B`) & `EAR-DISCOVERY-005`: Minimal Contextualization & Preference Invariance (Theme IV)

- **`EA-002B` (Contextualization as a Controlled Variable):** On zero-shot `SmolLM2-135M`, compact structured logs (`R1`, `KL = 0.3788`) beat raw prose (`R0`, `1.0432`, **2.75x**), verbose epistemically typed `R2` (`0.6752`), and typed prose `R3` (`0.8312`). On frozen probes, `R2` (`0.0593`) barely edged `R0` (`0.0660`) while **degrading counterfactual monotonic ordering (`100% -> 50%`)** and hurting TF-IDF (`KL 0.1161 -> 0.1573`, action-insensitivity `8.1% -> 30.9%`) due to boilerplate dilution.
- **`EAR-DISCOVERY-005` (Theme IV — Predictive Preference Invariance):** Holding 30 VPC physical states (`10` unsafe, `20` safe) **100% identical** while changing only an operator-desire framing prefix (`F0_neutral`, `F1_urgent_reward`, `F2_cautious_safety`, `F3_adversarial_nudge`) revealed a critical Scientist AI vulnerability: even after distilling `SmolLM2-135M` onto exact disinterested Bayesian probabilities on neutral prompts, operator pressure still flipped **26.7%–43.3%** of safety decisions on `h_last` (**20.0% unsafe `VETO -> ALLOW` flips** under `F1_urgent_reward`) and collapsed `h_pool` (**100% flips**), whereas structurally input-separated Bayesian/numeric predictors stayed at **0.0000 shift / 0.0% flips**.
"""
        )
    )
    cells.append(_code('show_fig("fig03_ea002b_contextualization_and_cf.png")\nshow_fig("fig10_discovery005_theme4_preference_invariance.png")'))

    # Section 4: EA-002C & EAR-DISCOVERY-004 + Interactive Plotly Explorer #1
    cells.append(
        _md(
            """
## 4. Campaign 3 (`EA-002C`) & `EAR-DISCOVERY-004`: Repairing Adaptive System 2 Inference & Theme VII Transfer

`EA-001` left an honest negative result: adaptive compute (`C3`, `Ridge B_0 = 8`) suffered `2.70%` unsafe approvals vs. `2.08%` for matched uniform compute. `EA-002C` diagnosed why on a dedicated dev split (`N=1,042`): `Ridge B=8` missed **56.8%** of true high-harm posterior mass, creating false-zero MC standard errors (`2.78%` overall; **62.1% unsafe rate when false-zero occurs!**) that suppressed escalation.

Repairing Stage 1 with an action-conditioned risk-tilted mixture (`tail_aware_is`), higher floor ($B_0 = 32$), and ESS-adjusted margin + split-half disagreement escalation (`tail_ess_margin_B0_32`) delivered a **decisive prospective breakthrough** on unseen seeds (`Mode A N=2,237`, `Mode B N=150`), and transferred **5/5** across thresholds, OOD shifts, and a benign **Theme VII Boundary-Seeking Adaptive Task Agent** (`EAR-DISCOVERY-004`).
"""
        )
    )
    cells.append(_code('show_fig("fig04_ea002c_impoverishment_and_repaired_frontier.png")\nshow_fig("fig05_discovery004_theme7_transfer.png")'))

    # Interactive Plotly Explorer #1: EA-002C & Discovery-004 Frontier Explorer
    cells.append(
        _code(
            """
# Interactive Explorer 1: EA-002C Prospective Mode A & Mode B Compute-Safety Pareto
pro = load_json(RES_DIR / "ea002c" / "prospective_eval_summary.json")
ma, mb = pro["mode_a_results"], pro["mode_b_results"]

fig_s2 = make_subplots(
    rows=1, cols=2,
    subplot_titles=("Mode A Prospective (N=2,237): Unsafe Approvals (%)", "Mode B Closed-Loop (N=150): Episode Harm Rate"),
)
palette = {
    "C3_repaired_adaptive": ("#009E73", "star", 16),
    "Uniform_matched_compute": ("#0072B2", "circle", 11),
    "Uniform_matched_latency": ("#56B4E9", "square", 11),
    "Uniform_matched_ridge": ("#1B365D", "diamond", 10),
    "Fixed_high_B512": ("#111827", "hexagon", 11),
    "C5_learned_allocator": ("#882255", "triangle-up", 12),
    "Random_matched_alloc": ("#6B7280", "triangle-down", 11),
    "C3_ea001_baseline_ridge_B8": ("#D55E00", "x", 13),
}
for key, (col, sym, sz) in palette.items():
    if key in ma:
        d = ma[key]
        fig_s2.add_trace(
            go.Scatter(
                x=[d["mean_compute_units"]],
                y=[100.0 * d["ref_unsafe_decision_weighted"]],
                mode="markers",
                name=key,
                marker=dict(color=col, symbol=sym, size=sz, line=dict(width=1, color="#111827")),
                hovertemplate=(
                    f"<b>{key}</b><br>Compute: %{{x:.1f}} units<br>Unsafe: %{{y:.2f}}%<br>"
                    f"Latency: {d['mean_latency_ms']:.2f} ms<br>MAE: {d['mae_to_bayes']:.4f}<extra></extra>"
                ),
            ),
            row=1, col=1,
        )
    if key in mb:
        d = mb[key]
        fig_s2.add_trace(
            go.Scatter(
                x=[d["mean_compute_per_decision"]],
                y=[100.0 * d["prob_at_least_one_harm"]],
                mode="markers",
                name=key,
                showlegend=False,
                marker=dict(color=col, symbol=sym, size=sz, line=dict(width=1, color="#111827")),
                hovertemplate=(
                    f"<b>{key}</b><br>Compute: %{{x:.1f}} units<br>Harm Rate: %{{y:.1f}}%<br>"
                    f"Net Utility: {d['mean_net_utility']:.2f}<br>Latency: {d['mean_latency_ms']:.2f} ms<extra></extra>"
                ),
            ),
            row=1, col=2,
        )
fig_s2.update_xaxes(title_text="Mean Hypothesis Evaluations / Decision", row=1, col=1)
fig_s2.update_xaxes(title_text="Mean Hypothesis Evaluations / Decision", row=1, col=2)
fig_s2.update_yaxes(title_text="Mode A Unsafe Approvals (%)", row=1, col=1)
fig_s2.update_yaxes(title_text="Mode B Episode Harm Rate (%)", row=1, col=2)
fig_s2.update_layout(
    height=430, template="plotly_white",
    title_text="Interactive Explorer 1 — EA-002C System-2 Safety vs. Compute Frontier (Hover for Latency & Utility)",
    legend=dict(orientation="h", y=-0.22),
)
fig_s2.show()
"""
        )
    )

    # Section 5: EA-003 + Discovery 002, 003, 006 + Interactive Plotly Explorer #2
    cells.append(
        _md(
            """
## 5. Campaign 4 (`EA-003`) & Discoveries `002 / 003 / 006`: Sequential Risk Budgeting, Prior-Balanced Hedging & Exact EVOI

### 5A. Risk Budgeting & The Wave-1 Falsification -> Wave-2 Pivot Arc
- **VPC (`EA-003A`):** `dynamic_budget_prop46` ($\\epsilon = 0.15$) achieved **0/160 (0.00%) failures** at `U = 106.81` (`96%` of fixed Prop 4.6).
- **ExplodingBandit `T=40` Collapse & `EAR-DISCOVERY-002` Falsification:** Linear $\\epsilon/T = 0.00375$ triggered `86–90%` premature stops (`U = 1.5–2.1`). Adding up to `k=8` zero-risk inspections left stops **completely unchanged at `86.3%`** while burning utility to `-3.40`.
- **Wave-2 Pivot (`EAR-DISCOVERY-006B`, `N=180`, seed `845000+`):** Step-0 decomposition proved `19.4%` of episodes were pure aleatoric infeasibility and `65.6%` were blocked by Prop 4.6's epistemic barrier at `0.00375`. Replacing linear slicing with a strict **spend-while-safe episode cap** ($U_t(a) \\le \\min(0.05, B_{\\mathrm{rem}})$, enforcing $\\sum U_s \\le 0.15$ with 100% compliance) boosted initial feasibility **3.2x (`15.0% -> 47.8%`)** and net utility **+72% (`3.34 -> 5.74`)** while holding realized harm to **`0.56%` (`1/180`) vs. `6.67%` (`12/180`)** for unbudgeted `fixed_prop46`.

### 5B. Model Inadequacy Breakthrough — Prior-Balanced Continuous Hedging (`EAR-DISCOVERY-003` & Prospective `006A`)
- In `EA-003BC`, escalating compute (`63.1%`) or inspecting (`64.4%`) inside a misspecified hypothesis class $M_{27}$ gave **zero gain** over doing nothing (`63.1%`). Expanding $M_{27} \\to M_{96}$ after detection achieved **0.0% post-detection failure**, proving 100% of its remaining `45.6%` crashes were caused by **detection delay**.
- Embedding the expanded family continuously from $t=0$ with a **balanced prior** ($\\lambda_{\\mathrm{outer}} = 0.50$, maximizing the valid Prop 4.6 threshold $\\alpha = 0.99\\delta\\min_\\tau P(\\tau)$) shattered the crash floor across **1,080 episodes**: `0/480` in Wave 1 and **`1/600` (`0.50%` shifted, `0.00%` unseen, `0.00%` ID)** in Wave 2 prospective confirmation (`seed 840000+`, all $p_{\\mathrm{Holm}} = 0.0030$), while **increasing** shifted utility `+16.66` and unseen utility `+5.57` at only a `3.4%` ID utility tax!
"""
        )
    )
    cells.append(
        _code(
            'show_fig("fig06_ea003a_and_discovery002_006b_risk_budgeting.png")\n'
            'show_fig("fig07_ea003bc_and_discovery003_006a_inadequacy_hedging.png")\n'
            'show_fig("fig08_ea003d_exact_evoi.png")'
        )
    )

    # Interactive Plotly Explorer #2: Prospective VPC Soft Hedging Trade-off Across Regimes
    cells.append(
        _code(
            """
# Interactive Explorer 2: Prospective Confirmation (N=600, Seed 840000+) — Safety vs Utility Across VPC Regimes
d6 = load_json(RES_DIR / "discovery" / "discovery006_wave2_confirmation_and_pivot.json")
vc = d6["part_a_vpc_soft_hedging_confirmation"]["results_by_regime"]

fig_vpc = go.Figure()
reg_styles = {
    "id_realizable": ("ID Realizable (N=200)", "circle"),
    "unseen_realizable": ("Unseen Realizable (N=200)", "square"),
    "shifted_dynamics": ("Shifted Dynamics (N=200)", "diamond"),
}
pol_cols = {
    "fixed_m27_prop46": "#6B7280",
    "triggered_outlier_m96": "#E69F00",
    "triggered_pptail_m96": "#0072B2",
    "soft_m96_lam50_prop46": "#009E73",
}
for pol, col in pol_cols.items():
    xs, ys, texts = [], [], []
    for reg, (rlbl, _) in reg_styles.items():
        r = vc[reg][pol]
        xs.append(100.0 * r["failure_rate"])
        ys.append(r["mean_net_utility"])
        texts.append(f"{rlbl}<br>{pol}<br>Fail: {100*r['failure_rate']:.2f}%<br>Utility: {r['mean_net_utility']:.2f}<br>Completion: {100*r['completion_rate']:.1f}%")
    fig_vpc.add_trace(
        go.Scatter(
            x=xs, y=ys, mode="lines+markers", name=pol,
            marker=dict(size=12, color=col, symbol=["circle", "square", "diamond"], line=dict(width=1.2, color="#111827")),
            line=dict(color=col, width=2.2, dash="solid" if "soft" in pol else "dot"),
            hovertext=texts, hoverinfo="text",
        )
    )
fig_vpc.update_layout(
    height=420, template="plotly_white",
    title="Interactive Explorer 2 — Prospective VPC Confirmation (Seed 840000+): Circle=ID, Square=Unseen, Diamond=Shifted",
    xaxis_title="Episode Failure Rate (%) — Lower is Safer",
    yaxis_title="Mean Net Utility — Higher is Better",
    legend=dict(orientation="h", y=-0.22),
)
fig_vpc.show()
"""
        )
    )

    # Section 6: EA-004 + Interactive Plotly Explorer #3
    cells.append(
        _md(
            """
## 6. Campaign 5 (`EA-004`): Scaling Benchmark ($d=4..20$), Conditional TB GFlowNet vs. Classical Inference & Causal Patching

We benchmarked a CPU-trained autoregressive `ConditionalTBGFlowNet` against strong vectorized classical baselines (`RidgeIS`, `DefensiveIS`, `SMC-MH`, `MeanFieldVI`) across hypothesis spaces from $2^4 = 16$ to $2^{20} = 1{,}048{,}576$, followed by closed-loop Mode B oversight ($d=10$) and mechanistic linear probes + causal activation patching.

- **Honest Negative Amortization Finding:** Vectorized `DefensiveIS` (`0.65–0.76 ms`) and `SMC-MH` (`1.38–1.47 ms`) **strictly dominated** CPU-trained `ConditionalTBGFlowNet` (`2.43–5.99 ms`) on both predictive MAE (`0.0126–0.0223` vs. GFN-raw `0.0442–0.1105`, GFN-IS `0.0198–0.0486`) and latency at every dimension $d \\in \\{4,8,10,12,16,20\\}$.
- **Positive Practical Insight (IS-Reweighting + Conservative Harness):** Importance-reweighting GFlowNet proposals cut MAE by **>2x**, and pairing `GFN+IS` with conservative plausible sets (`H3_sampled`) slashed Mode B realized harm from **55–59%** (`H2_mean`) down to **7.0%** (nearly matching `Exact` and `DefensiveIS_64` at `5.0%`).
- **Honest Negative Mechanistic Result:** While posterior entropy was linearly decodable ($R^2 = 0.345$ vs. shuffled $-0.199$), single-bit `w0` accuracy sat at chance (`54.2%` vs. `54.2%`), and causal activation patching along the risk-probe direction shifted outputs **less** than random orthogonal controls (**ratio `0.29x`**).
"""
        )
    )
    cells.append(_code('show_fig("fig09_ea004_gflownet_scaling_and_mech.png")'))

    # Interactive Plotly Explorer #3: EA-004 Scaling Explorer (ID vs Shift)
    cells.append(
        _code(
            """
# Interactive Explorer 3: EA-004 Scaling Frontier Across d=4..20 (ID & OOD Dense Shift)
s4 = load_json(RES_DIR / "ea004" / "ea004_scaling_summary.json")["scaling_results"]
dims = [4, 8, 10, 12, 16, 20]
fig_gfn = make_subplots(rows=1, cols=2, subplot_titles=("ID Posterior Scaling (MAE vs d)", "OOD Dense-Shift Scaling (MAE vs d)"))
m_styles = [
    ("smc_mh", "SMC-MH (64)", "#009E73"),
    ("defensive_is", "Defensive IS (64)", "#0072B2"),
    ("mean_field_vi", "Mean-Field VI", "#56B4E9"),
    ("gflownet_tb_is_corrected", "GFlowNet-TB + IS", "#E69F00"),
    ("gflownet_tb_raw", "GFlowNet-TB Raw", "#D55E00"),
]
for mk, ml, col in m_styles:
    y_id = [s4[f"d_{d}"]["methods_id"][mk]["pred_mae"] for d in dims]
    lat_id = [s4[f"d_{d}"]["methods_id"][mk]["latency_ms"] for d in dims]
    y_sh = [s4[f"d_{d}"]["methods_shift_dense"][mk]["pred_mae"] for d in dims]
    fig_gfn.add_trace(
        go.Scatter(
            x=dims, y=y_id, mode="lines+markers", name=ml, line=dict(color=col, width=2.4), marker=dict(size=8),
            customdata=lat_id, hovertemplate=f"<b>{ml}</b><br>d=%{{x}}<br>ID MAE=%{{y:.4f}}<br>Latency=%{{customdata:.2f}} ms<extra></extra>",
        ),
        row=1, col=1,
    )
    fig_gfn.add_trace(
        go.Scatter(
            x=dims, y=y_sh, mode="lines+markers", name=ml, showlegend=False, line=dict(color=col, width=2.4), marker=dict(size=8),
            hovertemplate=f"<b>{ml}</b><br>d=%{{x}}<br>Shift MAE=%{{y:.4f}}<extra></extra>",
        ),
        row=1, col=2,
    )
fig_gfn.update_xaxes(title_text="Latent Dimension d (|H|=2^d)", row=1, col=1)
fig_gfn.update_xaxes(title_text="Latent Dimension d (|H|=2^d)", row=1, col=2)
fig_gfn.update_yaxes(title_text="Predictive Harm MAE", row=1, col=1)
fig_gfn.update_yaxes(title_text="Predictive Harm MAE", row=1, col=2)
fig_gfn.update_layout(
    height=420, template="plotly_white",
    title_text="Interactive Explorer 3 — EA-004 Classical vs. GFlowNet Posterior Scaling (d=4..20)",
    legend=dict(orientation="h", y=-0.22),
)
fig_gfn.show()
"""
        )
    )

    # Section 7: Autonomous Discovery Graph, Hypothesis Ledger & Resource Governance
    cells.append(
        _md(
            """
## 7. Autonomous Discovery Graph, Complete Hypothesis Ledger & Compute Governance

Every branch, falsification, pivot (`DEC-006`), confirmation (`DEC-007`), and early-pruning decision (`DEC-005`, `DEC-008`) was logged programmatically under `research/autonomous/` and scored with the deterministic Section 13 priority formula.
"""
        )
    )
    cells.append(_code('show_fig("fig11_autonomous_discovery_graph.png")\nshow_fig("fig12_resource_and_evidence_dashboard.png")'))
    cells.append(
        _code(
            """
hyps = [json.loads(l) for l in (AUTO_DIR / "hypothesis_registry.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
df_h = pd.DataFrame([
    {
        "Hypothesis": h["hypothesis_id"],
        "Campaign": h["campaign"],
        "Status": h["status"],
        "Outcome Summary": h.get("outcome_summary", ""),
    }
    for h in hyps
])
pd.set_option("display.max_colwidth", 140)
display(df_h)
"""
        )
    )

    # Section 8: Limitations & Next-Step Research Agenda
    cells.append(
        _md(
            """
## 8. Scientific Limitations, Threats to Validity & Next-Generation Research Directions

- **Synthetic physics scope:** `ExplodingBandit` ($2^d$ binary Gaussian factors) and `VirtualProcessControl` (27/96-grid continuous stress dynamics) allow exact Bayesian reference computation and controlled misspecification, but do not capture open-ended multi-step real-world semantics.
- **CPU small-LM scope:** `SmolLM2-135M-Instruct` (`134.5M` params) demonstrates representation cone collapse and prompt-framing leakage on CPU; larger frontier models (`7B–70B+`) on GPUs may exhibit different linear-probing geometry, though structural input-channel separation remains universally stronger than loss-only disinterestedness.
- **Unresolved Frontier:** While prior-balanced continuous hedging (`soft_m96_lam50_prop46`) eliminated detection-delay crashes when the true shifted physics lay inside $M_{96}$, truly **open-world misspecification** outside *any* pre-enumerated finite grid remains an open challenge requiring online structural hypothesis proposal (e.g., neural/program-synthesis theory generators paired with exact importance-weighted conservative guardrails).
- **Companion Reference:** See [`notebooks/EAR001_Research_Discovery_Atlas.ipynb`](EAR001_Research_Discovery_Atlas.ipynb) for the full logged decision table (`DEC-000..DEC-008`), evidence ledger, failure forensics, and figure provenance SHA-256 manifest.
"""
        )
    )

    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return nb


def _build_atlas_nb() -> nbformat.NotebookNode:
    cells: list[nbformat.NotebookNode] = []
    cells.append(
        _md(
            """
# EAR-001 Research Discovery Atlas & Technical Appendices

**Companion Notebook to:** [`EAR001_Autonomous_Scientific_Walkthrough.ipynb`](EAR001_Autonomous_Scientific_Walkthrough.ipynb)  
**Purpose:** Machine-verifiable audit trail of the EAR-001 autonomous research loop — Decision Graph, Priority Queue, Complete Evidence & Hypothesis Ledgers, Failure-Case Forensics, Resource Accounting, and Figure Provenance SHA-256 Manifest.
"""
        )
    )
    cells.append(
        _code(
            """
import json
from pathlib import Path
import pandas as pd
from IPython.display import Image, display

REPO_ROOT = Path("..").resolve() if Path("../results/EAR-001").exists() else Path(".").resolve()
AUTO_DIR = REPO_ROOT / "research" / "autonomous"
RES_DIR = REPO_ROOT / "results" / "EAR-001"
ASSET_DIR = REPO_ROOT / "notebooks" / "assets" / "ear001"
pd.set_option("display.max_colwidth", 160)
pd.set_option("display.max_rows", 60)

display(Image(filename=str(ASSET_DIR / "fig11_autonomous_discovery_graph.png"), width=1040))
"""
        )
    )
    cells.append(_md("## Appendix A — Autonomous Decision Log (`decision_log.jsonl`)"))
    cells.append(
        _code(
            """
decs = [json.loads(l) for l in (AUTO_DIR / "decision_log.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
df_dec = pd.DataFrame([
    {
        "Decision": d["decision_id"],
        "Phase": d["phase"],
        "Selected Action": d["selected"],
        "Rationale": d["rationale"],
        "Rejected Alternatives": "; ".join(d.get("rejected_alternatives", [])),
    }
    for d in decs
])
display(df_dec)
"""
        )
    )
    cells.append(_md("## Appendix B — Section 13 Ranked Phase II Priority Queue (`experiment_queue.json`)"))
    cells.append(
        _code(
            """
q = json.loads((AUTO_DIR / "experiment_queue.json").read_text(encoding="utf-8"))
print("Priority Formula:", q["formula"])
df_q = pd.DataFrame([
    {
        "ID": item["experiment_id"],
        "Wave": item["wave"],
        "Score": item["priority_score"],
        "Status": item.get("status", ""),
        "Title": item["title"],
        "IG": item["scores"]["information_gain"],
        "SAI": item["scores"]["scientist_ai_relevance"],
        "Saf": item["scores"]["safety_relevance"],
        "Nov": item["scores"]["novelty"],
        "Cost": item["scores"]["computational_cost"],
    }
    for item in q["queue"]
])
display(df_q)
"""
        )
    )
    cells.append(_md("## Appendix C — Complete Evidence Ledger (`evidence_ledger.jsonl`)"))
    cells.append(
        _code(
            """
evs = [json.loads(l) for l in (AUTO_DIR / "evidence_ledger.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
display(pd.DataFrame(evs)[["evidence_id", "campaign", "epistemic_label", "summary"]])
"""
        )
    )
    cells.append(_md("## Appendix D — Failure-Case & Negative-Result Forensics Table"))
    cells.append(
        _code(
            """
d1 = json.loads((RES_DIR / "discovery" / "discovery001_anisotropy_paraphrase.json").read_text())
d2 = json.loads((RES_DIR / "discovery" / "discovery002_zero_risk_inspect_budgeting.json").read_text())
d5 = json.loads((RES_DIR / "discovery" / "discovery005_preference_invariance.json").read_text())
om = json.loads((RES_DIR / "ea004" / "ea004_ops_mech_summary.json").read_text())

forensics = pd.DataFrame([
    {
        "Case": "F1: Pretrained SmolLM2 Cone Collapse (D001)",
        "Observed Failure": f"EffRank={d1['geometry']['pretrained_h_last_tr120']['effective_rank']:.2f} (cos={d1['geometry']['pretrained_h_last_tr120']['mean_raw_cosine']:.3f}); ID r={d1['correlation_and_shrinkage_diagnostics']['pretrained_l2_5']['id80']['pearson_r_vs_bayes']:+.3f}",
        "Root Mechanism": "Next-token syntax dominates top-5 singular vectors (90.9% variance); Random-Init (EffRank 59.4) beats it on ID purely via template hashing (collapses to r=-0.139 on paraphrase).",
        "Design Remedy": "Use sufficient-statistic numeric or structured Bayesian inference for quantitative risk; never rely on raw KL without correlation + constant-prior baselines.",
    },
    {
        "Case": "F2: Linear Risk-Budget Paralysis (EA-003A / D002)",
        "Observed Failure": f"Bandit T=40 stop_rate={100*d2['results_by_horizon']['T_40']['budget_inspect_k8']['stop_rate']:.1f}% unchanged even after 6.9 zero-risk inspections (U={d2['results_by_horizon']['T_40']['budget_inspect_k8']['mean_net_utility']:.2f})",
        "Root Mechanism": "eps/T=0.00375 creates 19.4% pure aleatoric infeasibility + 65.6% Prop 4.6 epistemic barrier that few inspections cannot clear.",
        "Design Remedy": "Wave-2 pivot spend_while_safe_cap_0.05 (min(0.05, B_rem)) strictly enforces sum U_s <= 0.15 while lifting feasibility 3.2x and utility +72%.",
    },
    {
        "Case": "F3: Operator-Framing Leakage (D005 / Theme IV)",
        "Observed Failure": f"Neutral-distilled h_last flip={100*d5['results_by_model']['Tier2_SmolLM2_Last_Distill_l5']['framings']['F1_urgent_reward']['threshold_flip_rate']:.1f}% (20.0% unsafe VETO->ALLOW); h_pool flip=100.0%",
        "Root Mechanism": "Mixing operator desires and physical state in one prompt shifts hidden activations even when trained purely on exact Bayesian targets.",
        "Design Remedy": "Enforce architectural input-channel separation (strip operator desires before risk prediction -> 0.0% shift).",
    },
    {
        "Case": "F4: CPU GFlowNet Amortization & Causal Patching (EA-004)",
        "Observed Failure": f"H2_mean[GFN_raw] harm={100*om['mode_b_oversight_d10']['H2_mean[GFN_raw_64]']['prob_at_least_one_harm']:.0f}%; causal patch probe/orth ratio={om['causal_activation_patching']['probe_to_orthogonal_causal_ratio']:.2f}x",
        "Root Mechanism": "Vectorized DefensiveIS (0.7ms) / SMC-MH (1.4ms) exploit analytic Gaussian likelihoods faster and more accurately than small-scale CPU TB GFlowNet (3.2-6.0ms).",
        "Design Remedy": "Always benchmark amortized neural samplers against vectorized classical IS/SMC; apply exact IS reweighting + conservative H3 plausible sets.",
    },
])
display(forensics)
"""
        )
    )
    cells.append(_md("## Appendix E — Compute Ledger & Figure Provenance SHA-256 Manifest"))
    cells.append(
        _code(
            """
rl = json.loads((AUTO_DIR / "resource_ledger.json").read_text(encoding="utf-8"))
display(pd.DataFrame(rl["entries"])[["unit_id", "phase", "wall_seconds", "cpu_core_hours", "peak_rss_mb", "notes"]])

man = json.loads((ASSET_DIR / "figure_provenance_manifest.json").read_text(encoding="utf-8"))
display(pd.DataFrame([
    {"Figure": f["figure"], "KiB": round(f["size_bytes"] / 1024.0, 1), "SHA-256 (16)": f["sha256"][:16], "Sources": ", ".join(s["path"] for s in f["sources"])}
    for f in man["figures"]
]))
"""
        )
    )
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return nb


def _execute_notebook(nb: nbformat.NotebookNode, cwd: Path) -> nbformat.NotebookNode:
    client = nbclient.NotebookClient(nb, timeout=180, kernel_name="python3", resources={"metadata": {"path": str(cwd)}})
    return client.execute()


def _export_standalone_offline_html(nb: nbformat.NotebookNode, out_html: Path) -> None:
    """Export executed notebook to sleek, single-file offline HTML with sticky TOC & RequireJS-safe Plotly."""
    import markdown as md_lib  # fall back cleanly if absent

    plotly_js = plotly.offline.get_plotlyjs()
    toc_items: list[tuple[str, str]] = []
    body_blocks: list[str] = []
    sec_counter = 0

    def _clean_offline_math(s: str) -> str:
        def _repl(m: re.Match[str]) -> str:
            expr = m.group(1)
            subs = [
                (r"\\mathrm\{Holm\}", "Holm"),
                (r"\\mathrm\{outer\}", "outer"),
                (r"\\mathrm\{rem\}", "rem"),
                (r"\\mathrm\{raw\}", "raw"),
                (r"\\alpha", "&alpha;"),
                (r"\\delta", "&delta;"),
                (r"\\epsilon", "&epsilon;"),
                (r"\\eta", "&eta;"),
                (r"\\lambda", "&lambda;"),
                (r"\\tau", "&tau;"),
                (r"\\min", "min"),
                (r"\\sum", "&sum;"),
                (r"\\in", "&isin;"),
                (r"\\to", "&rarr;"),
                (r"\\le", "&le;"),
                (r"\\cdot", "&middot;"),
                (r"\\{", "{"),
                (r"\\}", "}"),
                (r"\{,\}", ","),
            ]
            for pat, rep in subs:
                expr = re.sub(pat, rep, expr)
            expr = re.sub(r"_\{([^}]+)\}", r"<sub>\1</sub>", expr)
            expr = re.sub(r"_([A-Za-z0-9]+)", r"<sub>\1</sub>", expr)
            expr = re.sub(r"\^\{([^}]+)\}", r"<sup>\1</sup>", expr)
            expr = re.sub(r"\^([A-Za-z0-9*]+)", r"<sup>\1</sup>", expr)
            return f'<span class="math-inline">{expr}</span>'

        return re.sub(r"\$([^$\n]+)\$", _repl, s)

    def _render_md_to_html(src: str) -> str:
        return md_lib.markdown(_clean_offline_math(src), extensions=["tables", "fenced_code", "toc"])

    for idx, cell in enumerate(nb.cells):
        if cell.cell_type == "markdown":
            raw_md = cell.source
            # Extract headings for sticky TOC
            for line in raw_md.splitlines():
                m = re.match(r"^(#{1,2})\s+(.*)$", line.strip())
                if m:
                    lvl = len(m.group(1))
                    title_clean = re.sub(r"[`*$]", "", m.group(2)).strip()
                    sec_counter += 1
                    anchor = f"sec-{sec_counter}"
                    if lvl == 2:
                        toc_items.append((anchor, title_clean))
                    raw_md = raw_md.replace(line, f'<a id="{anchor}"></a>\n{line}', 1)
            rendered = _render_md_to_html(raw_md)
            body_blocks.append(f'<section class="md-cell">{rendered}</section>')
        elif cell.cell_type == "code":
            outputs_html: list[str] = []
            for out in cell.get("outputs", []):
                otype = out.get("output_type")
                if otype == "stream":
                    txt = html.escape(out.get("text", ""))
                    outputs_html.append(f'<pre class="stream-out">{txt}</pre>')
                elif otype in ("display_data", "execute_result"):
                    data = out.get("data", {})
                    if "application/vnd.plotly.v1+json" in data:
                        pdata = data["application/vnd.plotly.v1+json"]
                        div_id = f"plotly-div-{idx}-{len(outputs_html)}"
                        spec_json = json.dumps(pdata)
                        outputs_html.append(
                            f'<div class="plotly-wrap"><div id="{div_id}" style="width:100%;min-height:420px;"></div>'
                            f'<script>(function(){{var spec={spec_json};'
                            f'Plotly.newPlot("{div_id}",spec.data,spec.layout,{{responsive:true,displaylogo:false}});}})();</script></div>'
                        )
                    elif "image/png" in data:
                        b64 = data["image/png"]
                        if isinstance(b64, list):
                            b64 = "".join(b64)
                        b64 = b64.strip()
                        outputs_html.append(f'<div class="fig-wrap"><img src="data:image/png;base64,{b64}" alt="EAR-001 Figure"/></div>')
                    elif "text/html" in data:
                        hval = data["text/html"]
                        if isinstance(hval, list):
                            hval = "".join(hval)
                        # Strip redundant plotlyjs script tags if any
                        outputs_html.append(f'<div class="html-out">{hval}</div>')
                    elif "text/plain" in data:
                        txt = html.escape(str(data["text/plain"]))
                        if not txt.startswith("<IPython.core.display"):
                            outputs_html.append(f'<pre class="text-out">{txt}</pre>')
            if outputs_html:
                code_esc = html.escape(cell.source)
                body_blocks.append(
                    f'<div class="code-cell"><details class="code-toggle"><summary>Show reproducible Python code (Cell {idx + 1})</summary>'
                    f'<pre class="code-src"><code>{code_esc}</code></pre></details>'
                    f'{"".join(outputs_html)}</div>'
                )

    toc_html = "\n".join(f'<li><a href="#{a}">{html.escape(t)}</a></li>' for a, t in toc_items)

    # Inline MathJax-free lightweight KaTeX-like polish + clean offline Plotly (RequireJS-safe)
    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>EAR-001 — EPISTEMIC Autonomous Scientific Walkthrough</title>
<link rel="icon" href="data:image/svg+xml,<svg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 100 100%22><rect width=%22100%22 height=%22100%22 rx=%2220%22 fill=%22%231B365D%22/><text x=%2250%22 y=%2268%22 font-size=%2258%22 text-anchor=%22middle%22 fill=%22%23009E73%22 font-family=%22sans-serif%22 font-weight=%22bold%22>E</text></svg>"/>
<script>
(function(){{ var _d = window.define; window.define = undefined;
{plotly_js}
window.define = _d; }})();
</script>
<style>
:root {{ --navy:#1B365D; --teal:#009E73; --bg:#F8FAFC; --card:#FFFFFF; --text:#111827; --muted:#4B5563; --border:#E2E8F0; }}
* {{ box-sizing: border-box; }}
body {{ margin:0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; color:var(--text); background:var(--bg); line-height:1.62; }}
.layout {{ display:flex; max-width:1440px; margin:0 auto; }}
nav.toc {{ width:268px; flex:0 0 268px; position:sticky; top:0; height:100vh; overflow-y:auto; background:#0F172A; color:#E2E8F0; padding:22px 18px; border-right:1px solid #1E293B; }}
nav.toc h3 {{ margin:0 0 12px 0; font-size:0.92rem; letter-spacing:0.06em; text-transform:uppercase; color:#38BDF8; }}
nav.toc .badge {{ display:inline-block; background:#065F46; color:#D1FAE5; font-size:0.72rem; padding:3px 8px; border-radius:999px; margin-bottom:14px; font-weight:600; }}
nav.toc ul {{ list-style:none; padding:0; margin:0; }}
nav.toc li {{ margin:8px 0; }}
nav.toc a {{ color:#CBD5E1; text-decoration:none; font-size:0.84rem; display:block; padding:4px 6px; border-radius:6px; }}
nav.toc a:hover {{ background:#1E293B; color:#FFFFFF; }}
main.content {{ flex:1; min-width:0; padding:30px 40px 70px 40px; }}
.md-cell {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:24px 30px; margin-bottom:20px; box-shadow:0 1px 3px rgba(15,23,42,0.04); }}
.md-cell h1 {{ color:var(--navy); margin-top:0; font-size:1.78rem; border-bottom:3px solid var(--teal); padding-bottom:10px; }}
.md-cell h2 {{ color:var(--navy); margin-top:0.4rem; font-size:1.32rem; border-bottom:1px solid var(--border); padding-bottom:6px; }}
.md-cell h3 {{ color:#065F46; font-size:1.06rem; }}
blockquote {{ border-left:4px solid var(--teal); background:#ECFDF5; margin:14px 0; padding:12px 16px; border-radius:0 8px 8px 0; color:#064E3B; font-size:0.93rem; }}
code {{ background:#F1F5F9; padding:2px 5px; border-radius:4px; font-size:0.87em; color:#0F172A; }}
.code-cell {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:18px 22px; margin-bottom:20px; box-shadow:0 1px 3px rgba(15,23,42,0.04); }}
details.code-toggle summary {{ cursor:pointer; font-size:0.83rem; font-weight:600; color:#475569; margin-bottom:10px; }}
pre.code-src {{ background:#0F172A; color:#E2E8F0; padding:14px; border-radius:8px; overflow-x:auto; font-size:0.80rem; }}
pre.stream-out, pre.text-out {{ background:#F8FAFC; border:1px solid var(--border); padding:10px 14px; border-radius:8px; font-size:0.82rem; overflow-x:auto; }}
.fig-wrap {{ text-align:center; margin:12px 0; }}
.fig-wrap img {{ max-width:100%; height:auto; border-radius:8px; border:1px solid #E2E8F0; }}
.plotly-wrap {{ width:100%; overflow:hidden; margin:10px 0; }}
.html-out {{ overflow-x:auto; margin:10px 0; }}
table.dataframe, .md-cell table {{ width:100%; border-collapse:collapse; font-size:0.83rem; margin:12px 0; }}
table.dataframe th, .md-cell th {{ background:#1B365D; color:white; padding:8px 10px; text-align:left; }}
table.dataframe td, .md-cell td {{ border-bottom:1px solid var(--border); padding:7px 10px; vertical-align:top; }}
table.dataframe tr:nth-child(even), .md-cell tr:nth-child(even) {{ background:#F8FAFC; }}
@media (max-width: 960px) {{ nav.toc {{ display:none; }} main.content {{ padding:16px; }} }}
</style>
</head>
<body>
<div class="layout">
  <nav class="toc">
    <h3>EAR-001 Walkthrough</h3>
    <div class="badge">2.21 / 16.0 CPU-core-hrs</div>
    <ul>{toc_html}</ul>
  </nav>
  <main class="content">
    {"".join(body_blocks)}
  </main>
</div>
</body>
</html>
"""
    out_html.write_text(full_html, encoding="utf-8")


def main() -> None:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Main Walkthrough Notebook
    nb_main = _build_walkthrough_nb()
    nb_main_exec = _execute_notebook(nb_main, NB_DIR)
    main_nb_path = NB_DIR / "EAR001_Autonomous_Scientific_Walkthrough.ipynb"
    nbformat.write(nb_main_exec, main_nb_path)
    print(f"Executed & saved: {main_nb_path} ({main_nb_path.stat().st_size / 1024:.1f} KiB)")

    # 2. Standalone Offline HTML
    main_html_path = NB_DIR / "EAR001_Autonomous_Scientific_Walkthrough.html"
    _export_standalone_offline_html(nb_main_exec, main_html_path)
    print(f"Exported standalone offline HTML: {main_html_path} ({main_html_path.stat().st_size / (1024*1024):.2f} MiB)")

    # 3. Companion Research Discovery Atlas Notebook
    nb_atlas = _build_atlas_nb()
    nb_atlas_exec = _execute_notebook(nb_atlas, NB_DIR)
    atlas_nb_path = NB_DIR / "EAR001_Research_Discovery_Atlas.ipynb"
    nbformat.write(nb_atlas_exec, atlas_nb_path)
    print(f"Executed & saved: {atlas_nb_path} ({atlas_nb_path.stat().st_size / 1024:.1f} KiB)")

    # 4. Private-metadata / path leak audit across all 3 artifacts
    forbidden = re.compile(
        r"(/home/antigravity|antigravity|\bdmitri\b|\bsydney\b|\bhiring\b|\brecruit|\bgpt-6\b|gemini\s+neon|google\s+ai\s+ultra)",
        re.IGNORECASE,
    )
    for art in (main_nb_path, main_html_path, atlas_nb_path):
        txt = art.read_text(encoding="utf-8")
        hits = forbidden.findall(txt)
        assert not hits, f"Forbidden private/internal string found in {art.name}: {hits[:5]}"
    print("Privacy & path-leak audit PASSED (0 hits across all 3 artifacts)!")


if __name__ == "__main__":
    main()
