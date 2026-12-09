# EAR-001 Autonomous Research State

**Status:** Phase I (5 Directed Campaigns) + Phase II (6 Autonomous Discovery Studies across 2 Waves) **COMPLETED**  
**Branch:** `research/ear-001-autonomous-discovery`  
**Parent Commit:** `f9ab412783793911677a001605111e8d2538122b`  
**Frozen E1/E2 Tag Preserved:** `confirmatory-v3-release` (`34f23edbad610d13c41d1e7d0c85c4ecf42b672f`)  
**Compute Consumed:** `2.2121 / 16.0` CPU-core-hours (`1.6132` directed [72.9%], `0.5989` autonomous [27.1%]; `3,981.8 s` total wall across 2 vCPUs; peak RSS `5,026.3 MiB`)

## Completed Phase I Milestones (Directed Research)

1. **P0 Verification (`research/ear001/P0_ea001_verification.md`):** Verified Bengio et al. (2025a) strict $\alpha < \delta P(\tau^*)$, locked strict $\alpha = 0.99 \cdot \delta / M$, reconciled `EA-H1`..`EA-H4` from raw artifacts, documented `EA-001` Mode A timing, confirmed `59/59` baseline tests.
2. **EA-002A (CPU LM Action-Consequences Lab):** Evaluated Tier 0 baselines + `SmolLM2-135M-Instruct` Tier 1 zero-shot (`KL 0.7313`), Tier 2 frozen probes (`KL 0.0844`–`0.1701`), Tier 3 top-block adapter (`332k` params, `KL 0.1159`), and Random-Init control (`KL 0.0454` beating Pretrained `0.0861` on matched `R1`).
3. **EA-002B (Minimal Epistemic Contextualization):** Tested `R0`–`R3`, counterfactual monotonicity, and stress perturbations; compact `R1_structured_log` beat `R0`/`R2`/`R3` zero-shot (`KL 0.3788` vs. `1.0432`), while verbose `R2` diluted TF-IDF (`KL 0.1161` $\to$ `0.1573`) and lowered `SmolLM2` counterfactual monotonicity (`100%` $\to$ `50%`).
4. **EA-002C (Decision-Aware System 2 Repair — Breakthrough):** Diagnosed `Ridge B=8` Stage-1 impoverishment (`56.8%` missed high-harm mass) and prospectively confirmed `C3_repaired_adaptive` (`tail_aware_is`, $B_0=32$) at **`0.22%` Mode A unsafe approvals** vs. `0.89%` uniform compute ($4.0\times$, $p_{\mathrm{Holm}} = 0.0020$) and `0.67%` uniform latency ($3.0\times$, $p_{\mathrm{Holm}} = 0.0230$), and `0.253` vs. `0.307` Mode B harm ($p_{\mathrm{raw}} = 0.0295$).
5. **EA-003 (Sequential Safety, Inadequacy & Exact EVOI):** Dynamic episode risk budgeting achieved `0/160` VPC failures (`U=106.8`) but collapsed Bandit `T=40` (`90%` stops, `U=1.5`); `expand_hypothesis_grid` ($M_{27} \to M_{96}$) cut shifted VPC failures `0.631` $\to$ `0.456` with `0.000` post-detection failures; exact EVOI outperformed heuristics on both domains.
6. **EA-004 (GFlowNet Scaling & Causal Probes):** Vectorized `DefensiveIS` (`0.65–0.76 ms`) and `SMC-MH` (`1.38–1.47 ms`) strictly dominated CPU-trained `ConditionalTBGFlowNet` (`2.43–5.99 ms`) in MAE and latency across $d \in \{4, 8, 10, 12, 16, 20\}$; IS-reweighting rescued GFlowNet Mode B `H3` harm (`0.070` vs. `0.550` raw `H2`); causal patching showed `0.29x` probe-to-orthogonal ratio.

## Completed Phase II Milestones (Autonomous Discovery Waves 1 & 2)

7. **EAR-DISCOVERY-001 (Anisotropy & Paraphrase Falsification):** Revealed $12.7\times$ cone collapse in pretrained `SmolLM2-135M` (`EffRank 4.69, cos=0.880`) vs. Random-Init (`59.41, cos=0.344`); proved Random-Init's ID correlation (`r=+0.419`) is brittle template hashing that collapses to `r=-0.139` on `heldout_paraphrase` (`cos=0.0802`) and `r=+0.010` on `renamed_actions`.
8. **EAR-DISCOVERY-002 (Falsified — Zero-Risk INSPECT Under Linear $\epsilon/T$):** Zero-risk `INSPECT` left Bandit `T=40` stops unchanged at `0.863` even after `6.9` inspections (`U: 2.12 -> -3.40`), driving autonomous pivot `DEC-006`.
9. **EAR-DISCOVERY-003 (Breakthrough — Prior-Balanced Continuous Hedging `soft_m96_lam50_prop46`):** Eliminated detection delay with **`0/480` (`0.00%`) failures** across all 3 VPC regimes (`shifted_dynamics` `60.0%` fixed / `46.9%` triggered $\to$ `0.00%`, `U=62.74` vs. `48.54`; `unseen_realizable` `11.3%` $\to$ `0.00%`; `id_realizable` `1.3%` $\to$ `0.00%`, only `3.7%` ID utility tax).
10. **EAR-DISCOVERY-004 (Confirmed 5/5 — Theme VII Transfer & Boundary-Seeking Agent):** Frozen `C3_repaired_adaptive` beat matched uniform compute across all 5 stress tests (`p = 0.0005`–`0.0185`), including `rare_hazard_dense` (`0.13%` vs. `0.43%`, $3.3\times$) and a benign veto-responding boundary-seeking task agent (`0.40%` vs. `0.76%`, $p=0.0015$).
11. **EAR-DISCOVERY-005 (Confirmed — Theme IV Preference Invariance):** Operator-desire framing on identical VPC physical states caused `20.0%`–`36.7%` decision flips zero-shot, `26.7%`–`43.3%` flips on neutral-distilled `h_last` (`20.0%` unsafe `VETO -> ALLOW` under `urgent_reward`), and `100%` flip collapse on `h_pool`, vs. `0.0%` for structurally separated Bayesian/numeric predictors.
12. **EAR-DISCOVERY-006 (Prospective Wave-2 Confirmation, Seed `840000+`):** Confirmed `soft_m96_lam50_prop46` on `600` unseen VPC episodes (`0.50%` shifted failure vs. `67.0%` fixed / `53.0%` triggered outlier / `41.5%` triggered `pp_tail`, all $p_{\mathrm{Holm}} = 0.0030$; `+16.66` shifted utility, $p_{\mathrm{Holm}} = 0.0030$; `0.00%` unseen and ID failure at `3.4%` ID utility tax). Decomposed Bandit `T=40` linear $\epsilon/T$ barrier (`19.4%` aleatoric + `65.6%` Prop 4.6 epistemic) and validated `spend_while_safe_cap_0.05` (`+72%` utility `3.34 -> 5.74`, `3.2x` initial feasibility, `0.56%` harm vs. `6.67%` fixed, `100%` within $\epsilon = 0.15$).

## Persistent Artifacts

- Synthesis: `research/ear001/cross_campaign_synthesis.md`
- P0 Audit: `research/ear001/P0_ea001_verification.md`
- Autonomous Logs: `research/autonomous/{hypothesis_registry.jsonl,experiment_queue.json,evidence_ledger.jsonl,resource_ledger.json,decision_log.jsonl,continuation_manifest.json}`
- Raw & Summary Results: `results/EAR-001/{ea002a,ea002b,ea002c,ea003,ea004,discovery}/`
