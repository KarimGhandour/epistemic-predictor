"""Summarize paired EA-007 traces and evaluate registered prospective contrasts."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.ea006d_utility import apply_mixture
from epistemic.ear002.ea007_decision_geometry import choose, evaluate
from epistemic.ear002.ea007_decision_learning import METHODS, PANELS, TRAIN
from experiments.ear002.analyze_ea006 import bern_kl, calibration
from experiments.ear002.analyze_ea006d import read_json, read_npz
from experiments.ear002.ea006d_shared import adjust_family, estimate_difference
from experiments.ear002.ea007_shared import ROOT, save_resources, timer
from experiments.ear002.run_ea007_transfer import CAPS, REGIMES, TRAJECTORY
from experiments.ear002.run_ea007_transfer import METHODS as TRANSFER_METHODS
from experiments.ear002.run_ea007b import MONITORS
from experiments.ear002.run_ea007c import METRICS, STRATEGIES


def mean(values):
    return float(np.mean(values))


def predictive_metrics(q,p,observed):
    rows = [calibration(observed[...,j],q[...,j],p[...,j]) for j in (1,2)]
    return {ch: {k:r[k] for k in ("oracle_kl","brier","observed_ece","forecast_minus_truth")}
            for ch,r in zip(("H","Y"),rows,strict=True)}


def a_summary(path, statistics):
    truth = read_npz(path/"evaluation.npz")
    files = sorted(path.glob("pair-*.npz"))
    data = [read_npz(p) for p in files]
    metadata = [read_json(p.with_suffix(".json")) for p in files]
    panels, forecast, effects, frontier = {}, {}, {}, {}
    raw = {}
    for name,spec in PANELS.items():
        key = "mechanism_" if name=="mechanism" else ""
        q, obs = truth[key+"truth"],truth[key+"outcome"]
        mask = truth["availability"] if name=="availability" else None
        panels[name] = {}
        forecasts = defaultdict(list)
        frontier[name] = {}
        for method in (*METHODS,"recovery","oracle"):
            tag = name+("_oracle" if method=="oracle" else f"_choice_{method}")
            rows = [evaluate(q,p[tag],spec,mask) for p in data]
            raw[name,method] = np.stack([r["regret"] for r in rows])
            summary = {k:mean([v[k].mean() for v in rows]) for k in rows[0]}
            summary["agreement_with_factual"] = mean([mean(p[tag]==p[f"{name}_choice_factual"]) for p in data])
            panels[name][method] = summary
            f = f"{name}_forecast_{method}"
            if f in data[0]:
                forecasts[method] = [predictive_metrics(q,p[f],obs) for p in data]
            f = f"{name}_frontier_{method}"
            if f in data[0]:
                caps = (.08,.14,.20,.26,.32,.42,.56)
                frontier[name][method] = [
                    {**{k:mean([mean(evaluate(q,r[f][i],type(spec)(spec.penalty,.7,cap))[k])
                                for r in data]) for k in ("H","Y","utility","fallback","regret")},
                     "cap":cap} for i,cap in enumerate(caps)]
        forecast[name] = {m:{ch:{k:mean([r[ch][k] for r in rows]) for k in rows[0][ch]}
                               for ch in ("H","Y")} for m,rows in forecasts.items()}
        effects[name] = {other:estimate_difference(raw[name,"factual"]-raw[name,other],statistics)
                         for other in ("decision","joint","direct","ridge","tail")}
    q = truth["truth"]
    audits = {}
    for key in data[0]:
        if key.startswith("audit_forecast_"):
            name = key.removeprefix("audit_forecast_")
            predictions = [d[key] for d in data]
            op = [evaluate(q,choose(p,TRAIN[3]),TRAIN[3]) for p in predictions]
            audits[name] = {"H_KL": mean([mean(bern_kl(q[...,1],p[...,1])) for p in predictions]),
                            **{k:mean([mean(x[k]) for x in op]) for k in ("regret","H","Y","utility","fallback","unsafe")}}
    recovery = []
    for row, meta in zip(data,metadata,strict=True):
        target = row["correction_label_average"]
        before,after = (row[f"correction_{key}"] for key in ("before","after"))
        recovery.append({"empirical_before_brier_decomposition":mean(np.square(before-target)),
                         "empirical_after_brier_decomposition":mean(np.square(after-target)),
                         **meta["models"]["recovery"]})
    return {"decisions":panels,"forecasts":forecast,"effects_factual_minus":effects,"frontiers":frontier,
            "audit_comparisons":audits,"recovery":recovery,"fits":len(files),"test_contexts":len(q)},raw


def crossed(left,right,stats):
    return estimate_difference(np.asarray(left,dtype=float)-right,stats)


def paired_episodes(left,right,stats,discordance=False):
    diff = np.asarray(left,dtype=float)-right
    boot = np.random.default_rng(stats["seed"]).integers(len(diff),size=(stats["draws"],len(diff)))
    result = {"effect":mean(diff),"ci95":np.quantile(diff[boot].mean(-1),[.025,.975]).tolist(),"episodes":len(diff)}
    if discordance:
        plus,minus = int((diff>0).sum()),int((diff<0).sum())
        result.update({"left_only":plus,"right_only":minus,
                       "sign_flip_p":float(binomtest(plus,plus+minus).pvalue) if plus+minus else 1.})
    return result


def investigation_summary(path,stats):
    result = read_json(path/"summary.json")
    raw = read_npz(path/"raw.npz")
    checks = {}
    for case in raw:
        data = raw[case]
        checks[case] = {}
        for left,right in (("recurrent","greedy"),("recurrent","static"),("recurrent","information"),("recurrent","law_aware")):
            chosen = [data[STRATEGIES.index(k)] for k in (left,right)]
            checks[case][f"{left}_minus_{right}"] = {
                field: paired_episodes(chosen[0][:,METRICS.index(field)],chosen[1][:,METRICS.index(field)],stats)
                for field in ("net_utility","H","cost")}
    return {**result,"numerical_paired_effects":checks}


def transfer_summary(path,stats,margin):
    files = sorted(path.glob("pair-*.npz"))
    raw = [read_npz(p) for p in files]
    records = [read_json(p.with_suffix(".json")) for p in files]
    values = ("H","Y","S","utility","cost","fallback","unsafe")
    fixed, grid, matched = {}, {}, {}
    m_idx = {key: TRAJECTORY.index(key) for key in TRAJECTORY}
    arms = {}
    for r in REGIMES:
        fixed[r],grid[r],matched[r] = {},{},{}
        for name in TRANSFER_METHODS:
            outcomes = np.stack([d[f"{r}_{name}"] for d in raw])
            arms[r,name] = outcomes
            rows = [{key:mean(outcomes[:,i,:,m_idx[key]]) for key in values} for i in range(1+len(CAPS))]
            grid[r][name] = rows
            fixed_id = CAPS.index(.23)+1
            fixed[r][name] = {**rows[fixed_id],
                              "probe_fraction":mean(outcomes[:,fixed_id,:,m_idx["probe"]]>=0),
                              "violations":int(outcomes[:,fixed_id,:,m_idx["sampled_H"]].sum()),
                              "harms":int(outcomes[:,fixed_id,:,m_idx["sampled_Y"]].sum())}
        for target in ("0.24","0.28","0.32"):
            outputs, arrays = {}, {}
            for name in TRANSFER_METHODS:
                collected = [apply_mixture(record["calibrated_points"][name][target],v)
                             for record,v in zip(records,arms[r,name],strict=True)
                             if record["calibrated_points"][name][target]["reachable"]]
                arrays[name] = np.stack(collected) if collected else None
                outputs[name] = {"supported":len(collected),
                                 **({k:mean(arrays[name][...,m_idx[k]]) for k in values} if collected else {})}
            effects = {}
            for ref in ("stop","information","interpretation","relation"):
                left,right = (arrays[k] for k in ("decision",ref))
                if left is None or right is None or min(len(left),len(right))<len(files):
                    continue
                diff = {field:crossed(left[...,m_idx[field]],right[...,m_idx[field]],stats)
                        for field in ("H","Y","utility","cost")}
                lo,hi = diff["utility"]["ci95"]
                diff["utility_equivalent"] = -margin < lo and hi < margin
                effects[ref] = diff
            matched[r][target] = {"arms":outputs,"decision_minus":effects}
    return {"fixed":fixed,"frontiers":grid,"calibrated_points":matched,"training_pairs":len(files),
            "contexts":arms["main","stop"].shape[2],"billed_per_fit":{
                k:records[0][k] for k in ("training_ordinary","training_H_Y_labels","training_sensor_readings",
                                         "independent_calibration_controlled_calls","independent_calibration_H_Y_labels",
                                         "independent_calibration_sensor_readings")}}, arms


def family(plan,stats,a,monitor,oper):
    spec = plan["specification_regret"]
    key = plan["changed_mechanism_regret"]
    timely = plan["monitor_timely"]
    tr = plan["operational_net_utility"]
    left,right = [np.mean([a[panel,spec[side]] for panel in spec["panels"]],axis=0)
                  for side in ("left","right")]
    m = monitor[timely["panel"]+"_first_tick"]
    chosen = m[:,[MONITORS.index(timely[s]) for s in ("left","right")]]<=5
    transfer_idx = CAPS.index(tr["cap"])+1
    return adjust_family({
        "specification_regret":crossed(left,right,stats),
        "changed_mechanism_regret":crossed(a[key["panel"],key["left"]],a[key["panel"],key["right"]],stats),
        "monitor_timely":paired_episodes(*chosen.T,stats,discordance=True),
        "operational_net_utility":crossed(oper[tr["panel"],tr["left"]][:,transfer_idx,:,TRAJECTORY.index("utility")],
                                        oper[tr["panel"],tr["right"]][:,transfer_idx,:,TRAJECTORY.index("utility")],stats),
    })


def run(root, stage):
    clock = timer()
    path = root/stage
    a_dir = path/"decision_geometry"
    cfg = read_json(a_dir/"protocol.json")["configuration"]
    statistics = {**cfg["statistics"],"seed":cfg["seeds"]["inference"]}
    a, raw = a_summary(a_dir,statistics)
    output = {"decision_geometry":a}
    b_dir,c_dir,t_dir = (path/k for k in ("identification","investigation","transfer"))
    if all((directory/"protocol.json").exists() for directory in (b_dir,c_dir,t_dir)):
        output["identification"] = read_json(b_dir/"summary.json")
        output["investigation"] = investigation_summary(c_dir,statistics)
        transfer,oper = transfer_summary(t_dir,statistics,cfg["statistics"]["utility_margin"])
        output["transfer"] = transfer
        if stage=="prospective":
            fits = cfg[stage]["pairs"]
            if a["fits"]!=fits or transfer["training_pairs"]!=fits:
                raise ValueError("all registered training pairs must be present")
            output["primary"] = family(cfg["freeze"],statistics,raw,read_npz(b_dir/"raw.npz"),oper)
    atomic_write_json(path/"statistics.json",output)
    save_resources(path,clock)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("development","prospective"),required=True)
    parser.add_argument("--root",type=Path,default=ROOT)
    args = parser.parse_args()
    result = run(args.root,args.stage)
    for name,row in result.get("primary",{}).items():
        print(name,f"{row['effect']:+.5f}",row["ci95"],row["holm_p"])
