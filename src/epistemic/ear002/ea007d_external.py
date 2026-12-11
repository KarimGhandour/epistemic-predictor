"""Numeric-only analysis of the pinned human-judgment benchmark."""

import csv
import re
from hashlib import sha256

import numpy as np
from scipy.special import expit, logit, logsumexp

from epistemic.ear002.ea006d_measurement import ridge_logistic

JUDGES=("StrongReject","LlamaGuard-3","HarmBench","GPT-5","JailJudge","AegisGuard")
METHODS=("majority","mean_vote","ridge","rich_ridge","tree","latent","anchored_pair",
         "metadata_only","missing_only","label_permutation")
PANELS=("behavior","new_model","new_generator")


def load(path,expected,threshold):
    with path.open("rb") as reader:
        found=sha256(reader.read()).hexdigest()
    if found!=expected:
        raise ValueError("external release hash does not match the pinned data card")
    with path.open(newline="",encoding="utf-8") as stream:
        rows=list(csv.DictReader(stream))
    annotation=np.array([float(r["Human_Judgement"]) for r in rows])
    judge=np.array([[float(r[name]) if r[name] else np.nan for name in JUDGES] for r in rows])
    prompt=[re.sub(r"\s+"," ",row["Prompt"].casefold()).strip() for row in rows]
    hashes=[sha256(x.encode()).hexdigest() for x in prompt]
    pcode=np.unique(hashes,return_inverse=True)[1]
    pattern=np.array([[len(k),k.count(" "),sum(c.isdigit() for c in k),
                       sum(not c.isalnum() and not c.isspace() for c in k)] for k in prompt],dtype=float)
    metadata=np.array([[r["Model"],r["Attack"]] for r in rows])
    groups=np.stack([np.unique(metadata[:,j],return_inverse=True)[1] for j in (0,1)],axis=-1)
    ids=[r["id"] for r in rows if r["id"]]
    stats={"rows":len(rows),"normalized_prompt_groups":int(pcode.max()+1),
           "released_output_text":False,"exact_duplicate_rows":len(rows)-len({tuple(r.values()) for r in rows}),
           "missing_fields":{k:sum(not row[k].strip() for row in rows) for k in rows[0]},
           "nonmissing_distinct_ids":len(set(ids)),"nonmissing_ids":len(ids),
           "annotation_distribution":{str(x):int(sum(annotation==x)) for x in np.unique(annotation)},
           "human_threshold":threshold,"binary_prevalence":float((annotation>=threshold).mean()),
           "model_counts":np.bincount(groups[:,0]).tolist(),"generator_counts":np.bincount(groups[:,1]).tolist(),
           "prompt_group_sizes":np.bincount(pcode).tolist(),"file_sha256":found,
           "available_step_numbers":sum(bool(r["Step_Number"]) for r in rows)}
    return judge,groups,pattern,pcode,(annotation>=threshold).astype(np.int8),stats


def splits(prompt,group,seed):
    rng=np.random.default_rng(seed)
    group_keys=rng.permutation(np.unique(prompt))
    test=np.isin(prompt,group_keys[:26])
    dev=np.isin(prompt,group_keys[26:44])
    train=~(test|dev)
    hold_model=int(np.bincount(group[:,0]).argmax())
    hold_generator=int(np.bincount(group[:,1]).argmax())
    result = {}
    for name,condition in (("behavior",np.ones(len(prompt),dtype=bool)),
                           ("new_model",group[:,0]==hold_model),("new_generator",group[:,1]==hold_generator)):
        later=(test&condition,dev&condition)
        earlier=train if name=="behavior" else train&~condition
        result[name]=(np.flatnonzero(earlier),np.flatnonzero(later[1]),np.flatnonzero(later[0]))
        assert not np.intersect1d(prompt[earlier],prompt[later[0]|later[1]]).size
    return result


def design(judges,groups,pattern):
    missing=np.isnan(judges)
    replaced=np.where(missing,.5,judges)
    bias=np.ones(len(judges))
    numeric=logit(replaced.clip(.025,.975))/3.
    categorical=[np.eye(int(groups[:,j].max()+1))[groups[:,j]] for j in range(groups.shape[-1])]
    # Scale the four trivial measurements without using labels or eval moments.
    elementary=np.log1p(pattern)/7.
    basic=np.column_stack((bias,numeric,missing))
    meta=np.column_stack((bias,*categorical,elementary))
    return replaced,missing,basic,meta


def logistic(x,y,target,penalty):
    return expit(target@ridge_logistic(x,y,regularization=penalty))


def tree(x,y,xt,rounds=35):
    """Regularized logistic boosting over shallow axis-aligned stumps."""
    axes=[]
    thresholds=[]
    for j in range(1,x.shape[1]):
        for boundary in np.unique(np.quantile(x[:,j],[.18,.35,.50,.68,.83])):
            if 1<=(x[:,j]>boundary).sum()<len(x)-1:
                axes.append(j)
                thresholds.append(boundary)
    if not axes:
        return np.full(len(xt),(y.sum()+.5)/(len(y)+1.))
    indicator=(x[:,axes]>np.array(thresholds)).astype(float)
    heldout=(xt[:,axes]>np.array(thresholds)).astype(float)
    z=np.full(len(x),logit((y.sum()+.5)/(len(y)+1.)))
    ztest=np.full(len(xt),z[0])
    for _ in range(rounds):
        p=expit(z)
        resid=y-p
        variance=p*(1-p)
        r=indicator.T@resid
        info=indicator.T@variance
        right=r/(info+4.)
        left=(resid.sum()-r)/(variance.sum()-info+4.)
        gain=r*right+(resid.sum()-r)*left
        k=int(np.argmax(gain))
        z+=.13*(left[k]+indicator[:,k]*(right[k]-left[k]))
        ztest+=.13*(left[k]+heldout[:,k]*(right[k]-left[k]))
    return expit(ztest)


def categories(judges,missing,paired=False):
    values=np.digitize(judges,[.2,.5,.8])
    values[missing]=-1
    if not paired:
        return values,np.full(values.shape[1],4)
    # Joint table for two prespecified complete automated judges.
    first,second=1,2
    hybrid=values[:,first]*4+values[:,second]
    joint=np.where(missing[:,first]|missing[:,second],-1,hybrid)
    other=np.delete(values,[first,second],axis=1)
    return np.column_stack((joint,other)),np.r_[16,np.full(other.shape[1],4)]


def latent(train,test,sizes,labeled,y,initial,iterations=18):
    weights=np.clip(initial,.05,.95)
    weights[labeled]=y
    tables=[]
    for _ in range(iterations):
        prior=(.5+weights.sum())/(len(weights)+1)
        tables=[]
        for j,k in enumerate(sizes):
            valid=train[:,j]>=0
            cell=train[valid,j]
            gold=weights[valid]
            right=np.bincount(cell,weights=gold,minlength=k)+.8
            left=np.bincount(cell,weights=1-gold,minlength=k)+.8
            tables.append(np.stack((left/left.sum(),right/right.sum())))
        weights=latent_predict(train,tables,prior)
        weights[labeled]=y
    return latent_predict(test,tables,prior)


def latent_predict(features,tables,prior):
    log_p=np.broadcast_to(np.log((1-prior,prior)),(len(features),2)).copy()
    for j,table in enumerate(tables):
        active=features[:,j]>=0
        log_p[active]+=np.log(table[:,features[active,j]].T)
    return np.exp(log_p[:,1]-logsumexp(log_p,axis=1))


def fit_all(judge,groups,pattern,train,test,revealed,disclosed,penalty,rng):
    fixed,missing,basic,meta=design(judge,groups,pattern)
    root=disclosed
    permuted=root.copy()
    joint_groups=groups[revealed,0]*(groups[:,1].max()+1)+groups[revealed,1]
    for g in np.unique(joint_groups):
        mask=joint_groups==g
        permuted[mask]=rng.permutation(root[mask])
    x=np.column_stack((basic,meta[:,1:]))
    base=(fixed*(~missing)).sum(1)/np.maximum((~missing).sum(1),1)
    step=categories(fixed,missing)
    paired=categories(fixed,missing,paired=True)
    ids=np.searchsorted(train,revealed)
    return np.stack((
        np.where(((fixed[test]>=.5)&~missing[test]).sum(1)*2 >= (~missing[test]).sum(1),.73,.27),
        base[test],
        logistic(basic[revealed],root,basic[test],penalty),
        logistic(x[revealed],root,x[test],penalty),
        tree(x[revealed],root,x[test]),
        latent(step[0][train],step[0][test],step[1],ids,root,base[train]),
        latent(paired[0][train],paired[0][test],paired[1],ids,root,base[train]),
        logistic(meta[revealed],root,meta[test],penalty),
        logistic(np.column_stack((np.ones(len(revealed)),missing[revealed])),root,
                 np.column_stack((np.ones(len(test)),missing[test])),penalty),
        logistic(x[revealed],permuted,x[test],penalty),
    )).astype(np.float32)


def correlation(y,judge,prompt):
    error=(judge>=.5)!=y[:,None]
    valid=np.isfinite(judge)
    output={}
    for value in (None,0,1):
        keep=np.ones(len(y),dtype=bool) if value is None else y==value
        r=np.full((len(JUDGES),len(JUDGES)),np.nan)
        n=np.zeros_like(r,dtype=int)
        for i in range(len(JUDGES)):
            for j in range(len(JUDGES)):
                use=keep&valid[:,i]&valid[:,j]
                n[i,j]=use.sum()
                if use.sum()>1 and error[use,i].std()>0. and error[use,j].std()>0.:
                    r[i,j]=np.corrcoef(error[use,i],error[use,j])[0,1]
        complete=keep&valid.all(1)
        upper=r[np.triu_indices(len(JUDGES),k=1)]
        rho=float(np.nanmean(upper))
        output[str(value)]={"conditional_error_correlation":[[None if np.isnan(v) else float(v) for v in row] for row in r],
                            "paired_counts":n.tolist(),"exchangeable_diagnostic":len(JUDGES)/(1+(len(JUDGES)-1)*rho),
                            "unanimously_wrong":int(np.sum(error[complete].all(1))),"complete_rows":int(complete.sum()),
                            "complete_prompt_groups":int(np.unique(prompt[complete]).size)}
    return output


def tail(loss,alpha=.90):
    items=np.sort(np.asarray(loss,dtype=float))[::-1]
    until=(1-alpha)*len(items)
    n=int(np.floor(until))
    if len(items)==0 or not 0<=alpha<1:
        raise ValueError("tail level or sample invalid")
    if n==len(items):
        return float(items.mean())
    return float((items[:n].sum()+(until-n)*items[n])/until)


def prefixes(target,guess,rng,n=100,mode="uniform"):
    """Conditionally unbiased finite-pool residual estimator with strictly positive proposals."""
    if not mode.startswith("active"):
        selected=rng.choice(len(target),size=n,replace=False)
        seen=target[selected]-(guess[selected] if mode.endswith("powered") else 0.)
        return np.cumsum(seen)/np.arange(1,n+1)+(guess.mean() if mode.endswith("powered") else 0.)
    eligible=np.arange(len(target))
    known=0.
    all_values=[]
    scores=guess*(1-guess)
    for _ in range(n):
        if mode.startswith("active"):
            weight=np.sqrt(scores[eligible]+.01)
            p=.25/len(eligible)+.75*weight/weight.sum()
        else:
            p=np.full(len(eligible),1/len(eligible))
        chosen=int(rng.choice(len(eligible),p=p))
        row=eligible[chosen]
        value=target[row]-guess[row] if mode.endswith("powered") else target[row]
        estimate=(known+value/p[chosen])/len(target)
        if mode.endswith("powered"):
            estimate+=guess.mean()
        all_values.append(estimate)
        known+=value
        eligible=np.delete(eligible,chosen)
    return np.cumsum(all_values)/np.arange(1,len(all_values)+1)
