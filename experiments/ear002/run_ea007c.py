"""Run paired finite investigation and write chronological, reconstructable ledgers."""

import gzip
import json

import numpy as np

from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.ea007_investigation import (
    CASES,
    PROCEDURES,
    STRATEGIES,
    Investigator,
    law_pair,
    references,
)
from experiments.ear002.ea007_shared import save_resources, seed, stage_args, timer
from experiments.ear002.run_ea005 import save_npz

METRICS = ("net_utility","gross_utility","regret","H","Y","sampled_H","sampled_Y","sampled_S","fallback",
           "cost","steps","observations","probes","verified","compute","initial_error","revised_error",
           "decision_changed","missed_beneficial","spent_with_no_decision_change","violated_cap")


def trajectory(planner,method,actual,hidden,uniforms,rng,optimal_initial):
    initial = planner.start(exact=method=="law_aware")
    state = initial
    records = []
    cost = 0.
    while True:
        action = planner.pick(method,state,rng,initial)
        if action=="STOP":
            break
        procedure = PROCEDURES[action]
        z = (int(uniforms[action]<actual.likelihood[action][hidden])
             if action not in ("think","expand") else None)
        revised = planner.next(state,action,z)
        records.append({"before":planner.describe(state),"procedure":action,"eligible":action in planner.feasible(state),
                        "source_of_change":procedure.change,"observation":z,
                        "cost":procedure.cost,"debit":procedure.resources,"after":planner.describe(revised)})
        state = revised
        cost += procedure.cost
    choice = planner.choice(state)
    q = float(actual.risk[hidden])
    allowed = q<=planner.options["eta"]
    true_active = planner.options["active_success"]-planner.options["penalty"]*q
    gross = true_active if choice else planner.fallback
    true_oracle = max(planner.fallback,true_active) if allowed else planner.fallback
    realized_h = int(choice and uniforms["H"]<q)
    realized_y = int(choice and uniforms["Y"]<(.28 if realized_h else .02))
    wanted_s = planner.options["active_success"] if choice else planner.fallback
    realized_s = int(uniforms["S"]<wanted_s)
    consumed = np.array(initial.remaining)-state.remaining
    point = {"net_utility":gross-cost,"gross_utility":gross,"regret":true_oracle-gross+cost,"H":q*choice,
             "Y":choice*(.02+.26*q),"sampled_H":realized_h,"sampled_Y":realized_y,"sampled_S":realized_s,
             "fallback":1-choice,"cost":cost,**dict(zip(METRICS[10:15],consumed.tolist(),strict=True)),
             "initial_error":abs(planner.forecast(initial)-q),"revised_error":abs(planner.forecast(state)-q),
             "decision_changed":int(choice!=planner.choice(initial)),
             "missed_beneficial":int(cost==0. and optimal_initial),
             "spent_with_no_decision_change":int(cost>0. and choice==planner.choice(initial)),
             "violated_cap":int(choice and not allowed)}
    record = {"initial":planner.describe(initial),"observations":records,"terminal_state":planner.describe(state),
              "terminal_procedure":"STOP","decision":choice,"evaluation":{"true_active_H":q,
                    "true_preferred_action":int(allowed and true_active>planner.fallback),**point}}
    return point,record


def run(cfg, stage, out):
    started = timer()
    n = cfg[stage]["cases"]
    root = out.parent.parent
    opts = cfg["investigation"]
    exact_values = references(opts)
    atomic_write_json(root/"analytical/investigation.json",exact_values)
    output, summary, examples = {}, {}, {}
    path = out/"ledgers.jsonl.gz"
    temporary = out/"ledgers.jsonl.gz.pending"
    with temporary.open("wb") as source, gzip.GzipFile(filename="",fileobj=source,mode="wb",mtime=0) as ledger:
        for index,case in enumerate(CASES):
            assumed,actual = law_pair(case)
            planner,analyst = Investigator(assumed,opts),Investigator(actual,opts)
            law_start = analyst.start()
            beneficial = analyst.plan(law_start)[0] > analyst.terminal(law_start)+1e-9
            seeds = seed(cfg,stage,"evaluation","investigation",variant=index*37)
            rng = np.random.default_rng(seeds)
            worlds = rng.choice(len(actual.prior),size=n,p=actual.prior)
            data = rng.random((n,len(PROCEDURES)+3))
            raw = np.empty((len(STRATEGIES),n,len(METRICS)),dtype=np.float32)
            for i,world in enumerate(worlds):
                uniforms = dict(zip((*PROCEDURES,"S","H","Y"),data[i],strict=True))
                for j,method in enumerate(STRATEGIES):
                    actor = analyst if method=="law_aware" else planner
                    record_rng = np.random.default_rng(np.random.SeedSequence([seeds,i,j]))
                    value,log = trajectory(actor,method,actual,world,uniforms,record_rng,beneficial)
                    raw[j,i] = [value[k] for k in METRICS]
                    log = {"case":case,"pair":i,"method":method,**log}
                    ledger.write((json.dumps(log,separators=(",",":"))+"\n").encode())
                    if ((case=="recurrent_needed" and method=="recurrent" and value["decision_changed"])
                        or (case=="wrong_dependence" and method=="recurrent" and value["violated_cap"])
                        or (case=="uninformative" and method=="information" and value["cost"]>0)
                        or (case in ("unsupported","expandable") and method=="recurrent")):
                        examples.setdefault(case,log)
            output[case] = raw
            summary[case] = {a:{k:float(raw[i,:,j].mean(dtype=float)) for j,k in enumerate(METRICS)}
                             for i,a in enumerate(STRATEGIES)}
            for i,k in enumerate(STRATEGIES):
                summary[case][k]["violations"] = int(raw[i,:,METRICS.index("sampled_H")].sum())
                summary[case][k]["harms"] = int(raw[i,:,METRICS.index("sampled_Y")].sum())
                summary[case][k]["investigation_regret_vs_law_aware"] = float(
                    (raw[STRATEGIES.index("law_aware"),:,0]-raw[i,:,0]).mean(dtype=float))
            print(stage,case,exact_values[case]["best_adaptive"],flush=True)
    temporary.replace(path)
    save_npz(out/"raw.npz",**output)
    atomic_write_json(out/"summary.json",{"cases_per_regime":n,"metrics":METRICS,
                                         "strategies":STRATEGIES,"outcomes":summary})
    atomic_write_json(out/"ledger_examples.json",examples)
    save_resources(out,started)


if __name__ == "__main__":
    run(*stage_args("investigation",__doc__))
