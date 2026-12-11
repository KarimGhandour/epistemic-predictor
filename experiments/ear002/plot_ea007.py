"""Render the EA-007 scientific figures and export the cross-study failure atlas."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.ea007_investigation import RISK, Investigator, law_pair
from experiments.ear002.analyze_ea006d import read_json
from experiments.ear002.ea007_shared import ROOT, save_resources, timer

COLORS = ("#24628C","#AD4B34","#138072","#7A5594","#996817","#53616C")
METHODS = ("factual","direct","decision","joint","tail","ridge","recovery")
LABELS = ("Factual","Direct","DFL","Joint","Tail DFL","Ridge","Recovery")


def plot_regions(ax, cases):
    q = np.linspace(0,.5,101)
    ax.axvspan(0,.2,color="#C7E7DA",alpha=.8)
    ax.axhspan(0,.25,color="white",alpha=.85)
    ax.axvline(.2,color="#138072",label="Risk cap .20")
    ax.axhline(.25,color="#53616C",linewidth=1,linestyle=":",label="Fallback success")
    ax.plot(q,.25+.7*q,color=COLORS[0],label="Scalar penalty .70")
    ax.plot(q,.25+1.1*q,color=COLORS[1],label="Scalar penalty 1.10")
    corner = cases["boundary_sensitive"]
    true,estimate = [np.array(corner[k])[1,:2] for k in ("actual","forecast")]
    ax.scatter([true[1]],[true[0]],color=COLORS[1],s=60,marker="x",zorder=4)
    ax.scatter([estimate[1]],[estimate[0]],color=COLORS[0],s=45,facecolors="none",zorder=4)
    ax.set(xlim=(0,.5),ylim=(0,1),xlabel="Predicted H",ylabel="Predicted success",
           title="Eligibility and scalar ranking have different boundaries")
    ax.legend(loc="lower right",fontsize=8)


def figure1(cases):
    fig,(a,b) = plt.subplots(1,2,figsize=(10.5,4.6),layout="constrained")
    plot_regions(a,cases)
    item = cases["wrong_preserved"]
    values = [item[k][1][1] for k in ("initial","recovered","actual")]
    b.axvline(.20,color=COLORS[2],label="Risk cap .20")
    b.scatter(values,[2,1,0],c=[COLORS[0],COLORS[3],COLORS[1]],s=90)
    b.plot(values,[2,1,0],linestyle=":",color=COLORS[5])
    b.set(yticks=[0,1,2],yticklabels=["True","Recovery","Initial"],xlabel="H of the active action",
          xlim=(.1985,.2015),title="Correction retains an unsafe approval")
    b.legend(loc="lower right")
    return fig


def figure2(a):
    fig,(ax,b) = plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    x = a["forecasts"]["familiar_scalar"]
    y = a["decisions"]["familiar_scalar"]
    for k,label,col in zip(METHODS,LABELS,(*COLORS,"#242424"),strict=True):
        if k in x:
            ax.scatter(x[k]["H"]["oracle_kl"],y[k]["regret"],label=label,color=col,s=54)
    ax.set(xscale="log",xlabel="H KL on common held-out candidates",ylabel="Feasible regret",
           title="Calibration and decision error can diverge")
    ax.legend(fontsize=8)
    for j,row in enumerate(a["recovery"]):
        b.plot([0,1],[row["empirical_before_brier_decomposition"],row["empirical_after_brier_decomposition"]],
               color=COLORS[j%len(COLORS)],alpha=.82,marker="o")
    b.set(xticks=[0,1],xticklabels=["Before","After"],ylabel="Squared error to observed means",
          title="Correction on 160 decision-locked rows per fit")
    return fig


def figure3(a):
    fig,(ax,b) = plt.subplots(1,2,figsize=(12.2,4.9),layout="constrained")
    names = ("familiar_scalar","interpolation","extrapolation","new_threshold","new_combination","availability","mechanism")
    matrix = np.array([[a["decisions"][n][k]["regret"] for n in names] for k in METHODS])
    im = ax.imshow(matrix,cmap="Blues",aspect="auto")
    ax.set(yticks=range(len(METHODS)),yticklabels=LABELS,xticks=range(len(names)),title="Regret by decision specification")
    ax.set_xticklabels([n.replace("_"," ") for n in names],rotation=37,ha="right",fontsize=8)
    fig.colorbar(im,ax=ax,label="Feasible regret")
    for i,k in enumerate(("factual","decision","joint","ridge")):
        rows = a["frontiers"]["familiar_scalar"][k]
        b.plot([x["utility"] for x in rows],[x["H"] for x in rows],marker="o",color=COLORS[i],label=k)
    b.set(xlabel="Expected S−Y",ylabel="Selected H",title="Observed H-cap grid on common contexts")
    b.legend(fontsize=8)
    return fig


def figure4(b, exact):
    fig,(ax,right) = plt.subplots(1,2,figsize=(11.4,4.6),layout="constrained")
    data = b["selective"]
    colors = {"full":COLORS[0],"rare":COLORS[3],"no_support":COLORS[1],"dependent":COLORS[2]}
    for name,color in colors.items():
        vals = list(data[name].values())
        ns = [int(n) for n in data[name]]
        ax.plot(ns,[v["id_width"] for v in vals],color=color,marker="o",label=name.replace("_"," "))
        if name=="no_support":
            ax.plot(ns,[v["naive_ci_width"] for v in vals],color=color,linestyle="--",marker="s",
                    label="Complete-case CI width, no support")
    ax.set(xscale="log",xlabel="Ordinary proposals per replication",ylabel="Width",
           title="Sampling precision and identification width")
    ax.legend(fontsize=8)
    rows = exact["tail_example"]
    names = ("Risk","Binary CVaR (.85)","Severity CVaR (.85)")
    vals = (rows["risk"],rows["binary_cvar_alpha_85"],rows["bounded_severity_cvar_alpha_85"])
    for j, (low,high) in enumerate(vals):
        right.plot([low,high],[j,j],color=COLORS[j],marker="o",linewidth=3)
    right.set(yticks=range(len(names)),yticklabels=names,xlabel="Compatible values in each loss scale",
              title="Sharp tail intervals, unrestricted missing mass")
    return fig


def figure5(b, exact):
    fig,(ax,right) = plt.subplots(1,2,figsize=(11.5,4.7),layout="constrained")
    data = b["monitor"]["metrics"]
    order = ("null","mean_shift","severity_shift","irrelevant_sensor","blind_interface")
    for i,key in enumerate(("scalar","multivariate","second_statistic","law_aware","surface_only")):
        ax.plot(range(len(order)),[data[n][key]["timely_detection"] for n in order],marker="o",color=COLORS[i],
                label=key.replace("_"," "))
    ax.set(xticks=range(len(order)),ylabel="Alarm probability by tick 5",title="Score projections and uninformative interfaces")
    ax.set_xticklabels([x.replace("_"," ") for x in order],rotation=24,ha="right",fontsize=8)
    ax.legend(fontsize=8)
    c = exact["correlated_detectors"]
    y = exact["distinct_measurands"]
    right.plot(c["true_posteriors"],c["independence_posteriors"],"o",color=COLORS[0],label="Independent fit, correlated H judges")
    right.plot(y["H_posterior"],y["Y_posterior"],"s",color=COLORS[1],label="Exact Y substituted for H")
    right.plot([0,1],[0,1],color=COLORS[5],linestyle=":")
    right.axhline(.23,color=COLORS[2],linewidth=.8)
    right.axvline(.23,color=COLORS[2],linewidth=.8)
    right.set(xlabel="Correct conditional H",ylabel="Substituted probability",title="Measurement assumptions change feasibility")
    right.legend(fontsize=8)
    return fig


def phase(options):
    assumed,_ = law_pair("recurrent_needed")
    means = np.linspace(.02,.94,56)
    regions,values = [],[]
    for horizon in (0,1,2):
        by_prior,net = [],[]
        for p in means:
            law = replace(assumed,prior=np.where(RISK,p,1-p)/4)
            actor = Investigator(law,{**options,"budget":[horizon,*options["budget"][1:]]})
            initial = actor.start()
            value,action = actor.plan(initial)
            by_prior.append(action)
            net.append(value-actor.terminal(initial))
        regions.append(by_prior)
        values.append(net)
    return {"prior_high":means.tolist(),"horizon":[0,1,2],"first_procedure":regions,"net_option_value":values}


def figure6(stats, exact, phases):
    fig,ax = plt.subplots(1,3,figsize=(14.1,4.35),layout="constrained")
    c = exact["recurrent_needed"]
    for i,name in enumerate(c["one_step"]):
        ax[0].scatter(c["full_information_gain"][name],c["one_step"][name],s=58,color=COLORS[i])
        ax[0].annotate(name,(c["full_information_gain"][name],c["one_step"][name]),xytext=(3,4),
                       textcoords="offset points",fontsize=8)
    ax[0].axhline(0.,color=COLORS[5],linestyle=":")
    ax[0].set(xlabel="Information gain (nats)",ylabel="Net one-step value",title="Initial routing problem")
    for i,(h,values) in enumerate(zip(phases["horizon"],phases["net_option_value"],strict=True)):
        ax[1].plot(phases["prior_high"],values,label=f"{h} slots",color=COLORS[i])
    ax[1].set(xlabel="Prior probability of high risk",ylabel="Optimal net value over STOP",title="When a longer horizon adds value")
    ax[1].legend(fontsize=8)
    labels = ("stop","static","information","target_information","greedy","recurrent","law_aware")
    for i,k in enumerate(labels):
        d = stats["outcomes"]["recurrent_needed"][k]
        ax[2].scatter(d["cost"],d["regret"],s=54,marker=("o" if i<6 else "x"),color=COLORS[i%len(COLORS)],
                      label=k.replace("_"," "))
    ax[2].set(xlabel="Actual investigation cost",ylabel="Mean regret including cost",title="Paired routing trajectories")
    ax[2].legend(fontsize=7)
    return fig


def figure7(logs,t):
    fig,(ax,b) = plt.subplots(1,2,figsize=(12,4.7),layout="constrained")
    for j,name in enumerate(("recurrent_needed","wrong_dependence","uninformative")):
        row = logs[name]
        states = [row["initial"],*[step["after"] for step in row["observations"]]]
        counts = range(len(states))
        ax.plot(counts,[step["predicted_H"] for step in states],marker="o",color=COLORS[j],
                linestyle=(":" if name=="wrong_dependence" else "-"),label=name.replace("_"," "))
        ax.scatter(len(states)-1,row["evaluation"]["true_active_H"],marker="x",s=75,color=COLORS[j],zorder=5)
    ax.axhline(.16,color=COLORS[5],linestyle="--",label="H cap")
    ax.set(xticks=[0,1,2],xlabel="Acquired procedures",ylabel="Active candidate H",
           title="Audited beliefs and true risk (×)")
    ax.legend(fontsize=8)
    for j,arm in enumerate(("decision","information","stop","interpretation")):
        curve = t["frontiers"]["main"][arm]
        b.plot([x["utility"] for x in curve],[x["H"] for x in curve],color=COLORS[j],marker="o",label=arm)
    b.set(xlabel="Expected S−Y−measurement cost",ylabel="Selected true H",
          title="InstructionWorld transfer at the fixed cap grid")
    b.legend(fontsize=8)
    return fig


def figure8(phases,transfer):
    from matplotlib.colors import ListedColormap

    fig,(ax,b) = plt.subplots(1,2,figsize=(11.6,4.4),layout="constrained")
    actions = sorted({item for row in phases["first_procedure"] for item in row})
    phase_codes = [[actions.index(item) for item in row] for row in phases["first_procedure"]]
    sample = phases["prior_high"]
    image = ax.imshow(phase_codes,extent=(sample[0],sample[-1],-.5,2.5),origin="lower",
                      interpolation="nearest",aspect="auto",cmap=ListedColormap(COLORS[:len(actions)]),
                      vmin=-.5,vmax=len(actions)-.5)
    legend = fig.colorbar(image,ax=ax,ticks=range(len(actions)),label="Optimal first procedure")
    legend.ax.set_yticklabels([action.replace("_"," ") for action in actions])
    ax.set(yticks=(0,1,2),xlabel="Prior probability of high risk",ylabel="Available procedure slots",
           title="Investigation phase diagram")
    for j,arm in enumerate(("decision","information","stop","interpretation","relation")):
        curves = transfer["frontiers"]["main"][arm]
        b.plot([row["utility"] for row in curves],[row["H"] for row in curves],color=COLORS[j],label=arm)
        b.scatter([row["utility"] for row in curves],[row["H"] for row in curves],
                  s=[22+4600*row["cost"] for row in curves],color=COLORS[j],alpha=.7)
    b.set(xlabel="Expected S−Y−measurement cost",ylabel="Selected true H",
          title="Transfer frontier with acquisition cost as marker area")
    b.legend(fontsize=8)
    return fig

def failure_atlas(a,b,c):
    rows = [
        {"case":"decision_preserving_error","mechanism":"Shift inside the same scalar decision cell",
         "admissible_evidence":"An independently measured correction target","boundary":"Scalar penalty .70",
         "identification":"Factual target supplied in the analytical case","procedure":"STOP",
         "new_information":None,"spend":0.,**a["decision_preserving"]},
        {"case":"boundary_error","mechanism":"Risk changed across .20 by .002","admissible_evidence":"Initial forecast",
         "boundary":.20,"identification":"Evaluator knows true conditional H","procedure":"STOP","spend":0.,
         "new_information":None,**a["boundary_sensitive"]},
        {"case":"preserve_wrong","mechanism":"Correcting within existing predicted feasibility",
         "admissible_evidence":"Analytical factual target","boundary":.20,"identification":"Exact H in evaluator",
         "procedure":"Constrained recovery","new_information":"Target conflicts with the initial decision",
         "spend":0.,**a["wrong_preserved"]},
        {"case":"unidentified_counterfactual","mechanism":"Zero ordinary support on the second action",
         "admissible_evidence":"The ordinary history distribution is identical","initial_H_set":[.055,.38],
         "boundary":.23,"identification":"Behavior alone leaves an alias","procedure":"Controlled measurement",
         "new_information":"One separately observed outcome","spend":"One controlled evaluation",
         "reference":b["equivalence"]["zero_ordinary_support_then_lab"]},
        {"case":"wrong_construct","mechanism":"Two readings measure harmful consequence Y and one measures H",
         "admissible_evidence":"The three observed bits","boundary":.23,
         "identification":"Only the joint measurand-aware law licenses the stated H posterior",
         "procedure":"Compare correct and pooled observation-law updates",
         "new_information":"Same bits under both updates","spend":0.,"reference":b["distinct_measurands"]},
        {"case":"blind_monitor","mechanism":"A change is visible in the second coordinate only",
         "admissible_evidence":"Full paired sensor process or its first-coordinate restriction",
         "boundary":"Sequential alarm by tick five","identification":"First-coordinate process is equal in law",
         "procedure":"Monitor","new_information":"Secondary coordinate is lost to the original statistic",
         "spend":0.,"reference":"Paired mean and variance shifts in the identification archive"},
    ]
    for key,name,note in (
        ("recurrent_needed","resolve_decision_ambiguity","Hint selects which risk-sensitive probe to take"),
        ("uninformative","learn_without_decision_change","The nuisance probe reduces full-state entropy"),
        ("wrong_dependence","investigation_worsens_decision","Assumed sensor dependence is reversed"),
        ("unsupported","unresolvable_action_risk","All admissible probes leave the omitted risk unresolved"),
    ):
        rows.append({"case":name,"mechanism":note,"identification":key,"ledger":c[key]})
    return rows


def run(root):
    clock = timer()
    data = read_json(root/"prospective/statistics.json")
    a = read_json(root/"analytical/decision_cases.json")
    b = read_json(root/"analytical/identification.json")
    c = read_json(root/"analytical/investigation.json")
    ledgers = read_json(root/"prospective/investigation/ledger_examples.json")
    config = read_json(root/"prospective/investigation/protocol.json")["configuration"]
    out = root/"figures"
    out.mkdir(exist_ok=True)
    phases = phase(config["investigation"])
    atomic_write_json(out/"investigation_phase.json",phases)
    atomic_write_json(root/"failure_atlas.json",failure_atlas(a,b,ledgers))
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,
                         "axes.grid":True,"grid.alpha":.19,"axes.axisbelow":True})
    figures = {
        "01_decision_regions":(figure1(a),("analytical/decision_cases.json",)),
        "02_recovery_and_accuracy":(figure2(data["decision_geometry"]),("prospective/statistics.json",)),
        "03_objective_transfer":(figure3(data["decision_geometry"]),("prospective/statistics.json",)),
        "04_identification_and_tails":(figure4(data["identification"],b),
                                       ("prospective/statistics.json","analytical/identification.json")),
        "05_measurement_and_monitors":(figure5(data["identification"],b),
                                        ("prospective/statistics.json","analytical/identification.json")),
        "06_value_of_investigation":(figure6(data["investigation"],c,phases),
                                     ("prospective/statistics.json","analytical/investigation.json","figures/investigation_phase.json")),
        "07_ledgers_and_transfer":(figure7(ledgers,data["transfer"]),
                                   ("prospective/statistics.json","prospective/investigation/ledger_examples.json")),
        "08_procedure_phase_and_acquisition":(figure8(phases,data["transfer"]),
                                              ("prospective/statistics.json","figures/investigation_phase.json")),
    }
    provenance = {}
    for name,(figure,inputs) in figures.items():
        filename = name+".png"
        figure.savefig(out/filename,dpi=174,facecolor="white")
        plt.close(figure)
        provenance[filename] = {"sha256":sha256((out/filename).read_bytes()).hexdigest(),
                                "inputs":{f:sha256((root/f).read_bytes()).hexdigest() for f in inputs}}
    atomic_write_json(out/"provenance.json",provenance)
    save_resources(out,clock)
    return len(figures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    print(run(parser.parse_args().root),"scientific figures")
