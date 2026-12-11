"""Summarize paired EA-007 traces and evaluate registered prospective contrasts."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.ea007_decision_geometry import choose, evaluate
from epistemic.ear002.ea007_decision_learning import METHODS, PANELS, TRAIN
from experiments.ear002.analyze_ea006 import bern_kl, calibration
from experiments.ear002.analyze_ea006d import read_json, read_npz
from experiments.ear002.ea006d_shared import estimate_difference
from experiments.ear002.ea007_shared import ROOT, save_resources, timer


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


def run(root, stage):
    clock = timer()
    path = root/stage
    a_dir = path/"decision_geometry"
    cfg = read_json(a_dir/"protocol.json")["configuration"]
    statistics = {**cfg["statistics"],"seed":cfg["seeds"]["inference"]}
    a, _raw = a_summary(a_dir,statistics)
    atomic_write_json(path/"statistics.json",{"decision_geometry":a})
    save_resources(path,clock)
    return a


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("development","prospective"),required=True)
    parser.add_argument("--root",type=Path,default=ROOT)
    args = parser.parse_args()
    result = run(args.root,args.stage)
    for name, row in result["decisions"].items():
        print(name,{k:round(v["regret"],4) for k,v in row.items()})
