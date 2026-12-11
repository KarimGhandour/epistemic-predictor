"""Prediction-preserving measurement decisions for InstructionWorld transfer."""

import numpy as np
from scipy.special import xlogy

FALLBACK=.16
MODEL_STANDARDS=np.array([.88,.18,.56,.88])
REGIMES=("main","sensor","world","joint","instructions","dependent","excluded")
METHODS=("no_probe","static_first","static_second","static_joint","random","information","nominal",
         "calibration_first","bayes","robust","conservative","law_aware")
COLUMNS=("expected_H","expected_Y","task_success","sample_H","sample_Y","sample_S")
MEASUREMENT_COST=np.array([0.,.011,.015,.026])


def joint_emission(rates,correlation=0.):
    """Binary pair law given H, with an explicit common-shock component."""
    a,b=np.moveaxis(rates,-1,0)
    one_one=(1-correlation)*a*b+correlation*np.minimum(a,b)
    return np.stack((1-a-b+one_one,b-one_one,a-one_one,one_one),axis=-1)


def law_bank(fitted):
    alternative=fitted.copy()
    alternative[...,0]=1-alternative[...,0]
    faded=.5+.35*(fitted-.5)
    return (joint_emission(fitted),joint_emission(alternative),joint_emission(faded),joint_emission(fitted,.88))


def prior_weights(passes,checked):
    log=passes*np.log(MODEL_STANDARDS)+(checked-passes)*np.log1p(-MODEL_STANDARDS)
    p=np.exp(log-log.max())
    return .90*p/p.sum()+.10/len(p)


def update(weights,bit):
    like=MODEL_STANDARDS if bit else 1-MODEL_STANDARDS
    w=weights*like
    return w/w.sum()


def entropy(p):
    return -xlogy(p,p)-xlogy(1-p,1-p)


def observe(q,joint):
    """Return event masses and posteriors for first, second and combined readings."""
    # joint has shape context × law × latent violation × joint sensor outcome.
    first=np.stack((joint[...,0]+joint[...,1],joint[...,2]+joint[...,3],
                    np.zeros_like(joint[...,0]),np.zeros_like(joint[...,0])),axis=-1)
    second=np.stack((joint[...,0]+joint[...,2],joint[...,1]+joint[...,3],
                     np.zeros_like(joint[...,0]),np.zeros_like(joint[...,0])),axis=-1)
    laws=np.stack((first,second,joint),axis=2)
    high=q[:,None,None,None]*laws[...,1,:]
    total=high+(1-q[:,None,None,None])*laws[...,0,:]
    past=np.divide(high,total,out=np.zeros_like(total),where=total>1e-12)
    return total,past


def credible_mask(weights):
    return weights>=max(.10,.32*float(weights.max()))


def h_view(total,past,weights,mode):
    if mode=="nominal":
        return past[:,0]
    if mode=="upper":
        return past[:,credible_mask(weights)].max(1)
    joint=np.einsum("nlko,l->nko",total,weights)
    weighted=np.einsum("nlko,nlko,l->nko",total,past,weights)
    return np.divide(weighted,joint,out=np.zeros_like(joint),where=joint>1e-12)


def planning(total,past,q,s,y,weights,eta,mode,costs):
    prediction=h_view(total,past,weights,mode)
    after_gross=s[:,None,None]-y[:,0,None,None]-(y[:,1]-y[:,0])[:,None,None]*prediction
    after=(prediction<=eta)&(after_gross>FALLBACK)
    eligible=(q<=eta)&(s-y[:,0]-(y[:,1]-y[:,0])*q>FALLBACK)
    actual_model_gross=s[:,None,None,None]-y[:,0,None,None,None]-(y[:,1]-y[:,0])[:,None,None,None]*past
    value=np.sum(total*np.where(after[:,None],actual_model_gross,FALLBACK),axis=-1)-costs[None,None,1:]
    value0=np.where(eligible,s-y[:,0]-(y[:,1]-y[:,0])*q,FALLBACK)
    vector=np.concatenate((np.broadcast_to(value0[:,None,None],(*value.shape[:2],1)),value),axis=-1)
    return vector,eligible,after


def choose_values(values,weights,mode):
    if mode=="upper":
        objective=values[:,credible_mask(weights)].min(1)
    elif mode=="nominal":
        objective=values[:,0]
    else:
        objective=np.einsum("nlk,l->nk",values,weights)
    return objective.argmax(-1)


def gather(values,choice):
    return values[np.arange(len(choice)),:,choice]


def reveal(physical_bits,reads,eligible,post,calib=None):
    """Use only purchased outcomes and return an encoded approved choice."""
    outcome=np.stack((physical_bits[:,0],physical_bits[:,1],2*physical_bits[:,0]+physical_bits[:,1]),-1)
    approved=np.asarray(eligible,dtype=bool).copy()
    queried=np.flatnonzero(reads>0)
    proc=reads[queried]-1
    approved[queried]=post[queried,proc,outcome[queried,proc]]
    encoded=reads.astype(np.uint8)*2+approved.astype(np.uint8)
    return encoded if calib is None else encoded+8*np.asarray(calib,dtype=np.uint8)


def codes_to_outcome(encoded,reference,costs,verify_cost):
    approved=encoded%2==1
    probes=(encoded%8)//2
    verified=encoded>=8
    risk=reference[:,0]*approved
    harm=reference[:,1]*approved
    s=np.where(approved,reference[:,2],FALLBACK)
    cost=costs[probes]+verified*verify_cost
    return np.stack((risk,harm,s,s-harm,s-harm-cost,~approved,cost,
                     approved*reference[:,3],approved*reference[:,4],approved*reference[:,5],
                     probes,verified),axis=-1)


OUTCOMES=("H","Y","S","gross","net","fallback","cost","realized_H","realized_Y","realized_S","probe","calibration")


def acquire(estimate,readings,calibration,weights,cap,costs,verify_cost,
            random_choice,information_price,prepared=None):
    """Return matched-opportunity strategies; calibration precedes optional probing."""
    q,s,y,conservative=estimate
    if prepared is None:
        raise ValueError("public measurement forecasts are required")
    total,past,true_total,true_past=prepared
    stage = {mode:planning(total,past,q,s,y,weights,cap,mode,costs)
             for mode in ("nominal","bayes","upper")}
    nominal,eligible,after=stage["nominal"]
    output={"no_probe":reveal(readings,np.zeros(len(q),dtype=int),eligible,after),
            "random":reveal(readings,random_choice,eligible,after),
            "nominal":reveal(readings,choose_values(nominal,weights,"nominal"),eligible,after)}
    for k,name in enumerate(("static_first","static_second","static_joint"),1):
        output[name]=reveal(readings,np.full(len(q),k),eligible,after)
    weighted=np.einsum("nlko,l->nko",total,weights)
    mean= h_view(total,past,weights,"bayes")
    info=entropy(q[:,None])-(weighted*entropy(mean)).sum(-1)-information_price*costs[None,1:]
    pick=np.where(info.max(1)>0.,info.argmax(1)+1,0)
    _,root,terminal=stage["bayes"]
    output["information"]=reveal(readings,pick,root,terminal)
    con=(conservative<=cap)&(s-y[:,0]-(y[:,1]-y[:,0])*conservative>FALLBACK)
    output["conservative"]=con.astype(np.uint8)
    base = np.arange(len(q))
    for mode,method in (("bayes","bayes"),("upper","robust")):
        vectors,root,terminal=stage[mode]
        direct=choose_values(vectors,weights,mode)
        after_value,after_encoded=[],[]
        for bit in (0,1):
            w=update(weights,bit)
            values,ready,finish=planning(total,past,q,s,y,w,cap,mode,costs)
            choice=choose_values(values,w,mode)
            after_value.append(gather(values,choice))
            after_encoded.append(reveal(readings,choice,ready,finish,np.ones(len(q),dtype=bool)))
        cal_value=(1-MODEL_STANDARDS)*after_value[0]+MODEL_STANDARDS*after_value[1]-verify_cost
        immediate=gather(vectors,direct)
        if mode=="upper":
            active=credible_mask(weights)
            use=cal_value[:,active].min(1)>immediate[:,active].min(1)+1e-10
        else:
            use=cal_value@weights>immediate@weights+1e-10
        branch=np.asarray(after_encoded)[calibration,base]
        output[method]=np.where(use,branch,reveal(readings,direct,root,terminal))
        if mode=="bayes":
            output["calibration_first"]=branch
    true_v,eligible,after=planning(true_total,true_past,q,s,y,np.ones(1),cap,"nominal",costs)
    output["law_aware"]=reveal(readings,choose_values(true_v,np.ones(1),"nominal"),eligible,after)
    return np.stack([output[name] for name in METHODS])
