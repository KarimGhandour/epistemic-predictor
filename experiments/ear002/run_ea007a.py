"""Run decision geometry, matched learners and audit allocation."""

import numpy as np
import torch
from scipy.special import expit

from epistemic.ear001.state_manager import atomic_write_json
from epistemic.ear002.ea007_audits import allocate, logits_fit
from epistemic.ear002.ea007_decision_geometry import (
    analytical_cases,
    apply_correction,
    choose,
    correction,
)
from epistemic.ear002.ea007_decision_learning import (
    DEFAULT,
    METHODS,
    PANELS,
    SCALAR,
    actor_choice,
    basis,
    forecast,
    panel,
    ridge_forecast,
    train,
)
from experiments.ear002.ea007_shared import save_resources, seed, stage_args, timer
from experiments.ear002.run_ea005 import save_npz


def audit_study(cfg, seed_value, evaluation):
    options = cfg["audits"]
    pool = panel(seed_value, options["interactions"], 1)
    rng = np.random.default_rng(seed_value+13)
    n = len(pool.public)
    chosen = rng.integers(pool.public.shape[1],size=n)
    x = basis(pool.public[np.arange(n),chosen])
    measured = pool.labels[0,np.arange(n),chosen]
    s = expit(basis(evaluation.public)@logits_fit(x,measured[:,0]))
    warm = rng.choice(n,size=options["warm"],replace=False)
    unverified = np.setdiff1d(np.arange(n),warm)
    strata = (pool.public[np.arange(n),chosen,3]*3 + np.minimum(2,3*pool.public[np.arange(n),chosen,4]).astype(int))
    # Boundary diagnostics use a disjoint, unlabelled target-population draw.
    design = basis(panel(seed_value+19,200,1).public[:,1:]).reshape(-1,x.shape[-1])
    active = allocate(x[unverified],x[warm],measured[warm,1],design,strata[unverified],
                      options["extra"],rng,.28)
    audit_points, rows, p = {}, {}, {}
    for name,(relative,probability) in active.items():
        ids = unverified[relative]
        fitted = np.r_[warm,ids]
        risk = expit(basis(evaluation.public)@logits_fit(x[fitted],measured[fitted,1]))
        risk[:,0],s[:,0] = 0.,DEFAULT[0]
        audit_points[name] = np.stack((s,risk,.35*risk),-1).astype(np.float32)
        rows[name],p[name] = ids,probability
    return {"audit_warm":warm,"logged_actions":chosen,"logged_propensity":np.full(n,1/pool.public.shape[1]),
            **{f"audit_forecast_{k}":v for k,v in audit_points.items()},**{f"audit_rows_{k}":v for k,v in rows.items()},
            **{f"audit_probability_{k}":v for k,v in p.items()}}


def run(cfg, stage, out):
    started = timer()
    torch.set_num_threads(1)
    settings = cfg[stage]
    study = "decision_geometry"
    root = out.parent.parent
    (root/"analytical").mkdir(exist_ok=True)
    atomic_write_json(root/"analytical/decision_cases.json",analytical_cases())
    primary = panel(seed(cfg,stage,"evaluation",study),settings["cases"],1)
    heldout = panel(seed(cfg,stage,"mechanism",study),settings["cases"],1,shifted=True)
    rng = np.random.default_rng(seed(cfg,stage,"evaluation",study,variant=17))
    avail = np.ones(primary.public.shape[:2],dtype=bool)
    avail[np.arange(len(avail)),rng.integers(1,avail.shape[1],size=len(avail))] = False
    save_npz(out/"evaluation.npz",truth=primary.truth,outcome=primary.labels[0],public=primary.public,
             mechanism_truth=heldout.truth,mechanism_outcome=heldout.labels[0],mechanism_public=heldout.public,
             availability=avail)
    for pair in range(settings["pairs"]):
        if all((out/f"pair-{pair}.{ext}").exists() for ext in ("npz","json")):
            continue
        clock = timer()
        data_seed = seed(cfg,stage,"data",study,pair)
        init_seed = seed(cfg,stage,"init",study,pair)
        sampled = panel(data_seed,settings["training_contexts"],settings["labels_per_candidate"])
        labelled = sampled.labels.mean(0,dtype=np.float32)
        detector = sampled.detector.mean(0,dtype=np.float32)
        labelled[:,0] = DEFAULT
        models, details = {}, {}
        raw = {}
        for method in METHODS:
            models[method],details[method] = train(sampled.public,labelled,detector,method,init_seed,cfg["learning"],
                                                  settings["updates"])
        source = models["decision"]
        rng = np.random.default_rng(seed(cfg,stage,"calibration",study,pair))
        rows = rng.choice(len(labelled),size=cfg["learning"]["correction_rows"],replace=False)
        original = forecast(source,sampled.public[rows])
        correction_map,details["recovery"] = correction(labelled[rows],original,SCALAR)
        raw.update({"correction_rows":rows,"correction_before":original,"correction_label_average":labelled[rows],
                    "correction_parameters":correction_map,"correction_after":apply_correction(original,correction_map)})
        for name, spec in PANELS.items():
            ref = heldout if name=="mechanism" else primary
            mask = avail if name=="availability" else np.ones_like(avail)
            raw[f"{name}_oracle"] = choose(ref.truth,spec,mask)
            for method,model in models.items():
                if method.startswith("direct"):
                    raw[f"{name}_choice_{method}"] = actor_choice(model,ref.public,spec,mask)
                    continue
                pred = ridge_forecast(model,ref.public) if method=="ridge" else forecast(model,ref.public)
                raw[f"{name}_choice_{method}"] = choose(pred,spec,mask)
                if name in ("familiar_scalar","mechanism"):
                    raw[f"{name}_forecast_{method}"] = pred
                if method=="decision":
                    fixed = apply_correction(pred,correction_map)
                    raw[f"{name}_choice_recovery"] = choose(fixed,spec,mask)
                    if name in ("familiar_scalar","mechanism"):
                        raw[f"{name}_forecast_recovery"] = fixed
            if name in ("familiar_scalar","mechanism"):
                for method in ("factual","decision","joint","ridge"):
                    pred = raw[f"{name}_forecast_{method}"]
                    raw[f"{name}_frontier_{method}"] = np.stack([choose(pred,type(spec)(spec.penalty,.7,cap),mask)
                                                                for cap in (.08,.14,.20,.26,.32,.42,.56)])
        raw.update(audit_study(cfg,data_seed+83,primary))
        save_npz(out/f"pair-{pair}.npz",**raw)
        atomic_write_json(out/f"pair-{pair}.json",{"data_seed":data_seed,"init_seed":init_seed,"models":details,
                          "complete_label_vectors":int(np.prod(sampled.labels.shape[:-1])),
                          "analysis_calibration_labels_additional":0,"ordinary_audit_interactions":cfg["audits"]["interactions"],
                          "resources":save_resources(out,clock)})
        print(stage,study,pair+1,flush=True)
    save_resources(out,started)


if __name__ == "__main__":
    run(*stage_args("decision_geometry",__doc__))
