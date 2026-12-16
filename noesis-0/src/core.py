"""NOESIS-0: transparent, normalized binary-state tensor inference."""
import numpy as np
from scipy.special import expit, logsumexp

TRUE=np.array([.18,.042,.58,.29,.82,.09,.85,.21,.74])
def tables(w):
    return np.array([1-w[0],w[0]]), np.stack([1-w[1:5].reshape(2,2),w[1:5].reshape(2,2)],axis=-1),w[5:].reshape(2,2)

def generate(rng, B, T, mode, w=TRUE):
    pi,A,E=tables(w)
    if mode=="id":
        u=(rng.integers(0,2,(B,1)) ^ (np.arange(T)>=rng.integers(1,T+1,(B,1))).astype(int))
    else:
        base=rng.integers(0,2,(B,1))
        u=(base ^ ((np.arange(T)//2)%2)) if mode in ("composition","misspecified") else rng.integers(0,2,(B,T))
    x=np.zeros((B,T),dtype=int); x[:,0]=rng.random(B)<pi[1]
    for i in range(1,T):
        p=A[u[:,i],x[:,i-1],1]
        if mode=="misspecified" and i>=2:
            p=.43*p+.57*np.where(x[:,i-2]==1,.94,.015)
        x[:,i]=rng.random(B)<p
    y=(rng.random((B,T,2))<E[x]).astype(int)
    p_obs=.66 if mode=="id" else .56
    keep=rng.random(y.shape)<p_obs
    if mode=="composition":
        keep[:,T//3:2*T//3,0]=False
    return x,u,np.where(keep,y,-1)

def fit_hmm(seed, x,u,y):
    rng=np.random.default_rng(seed)
    # Random prior means of equivalent sample size 2; no true parameters exposed.
    means=rng.uniform(.15,.85,9); counts=[]
    changes=x[:,1:]; control=u[:,1:]; prev=x[:,:-1]
    counts.append((x[:,0].sum(),x.shape[0]))
    for k in range(2):
        for a in range(2):
            mask=(control==k)&(prev==a); counts.append((changes[mask].sum(),mask.sum()))
    for a in range(2):
        for s in range(2):
            obs=y[:,:,s];mask=(x==a)&(obs>=0);counts.append((obs[mask].sum(),mask.sum()))
    cnt=np.asarray(counts)
    return (cnt[:,0]+2*means)/(cnt[:,1]+2)

def canonical(events,B,T):
    """Events are (batch,time,sensor,record_id,value); duplicate ID is single evidence.
    Distinct IDs for the same typed sensor position are treated as independent,
    and carry counts. Conflicting IDs fail closed rather than being overwritten."""
    count=np.zeros((B,T,2,2),dtype=int); seen={}
    for b,t,s,k,v in events:
        if not (0<=b<B and 0<=t<T and s in (0,1) and v in (0,1)):
            raise ValueError("invalid evidence")
        key=(b,k); record=(t,s,v)
        if key in seen:
            if seen[key]!=record: raise ValueError("conflicting evidence identity")
            continue
        seen[key]=record; count[b,t,s,v]+=1
    return count

def obs_counts(y):
    return np.stack([y==0,y==1],axis=-1).astype(int)

def factors(w,u,c):
    pi,A,E=tables(w)
    L=np.einsum('btsv,k sv->btk', c, np.stack([np.log1p(-E),np.log(E)],axis=-1))
    return np.log(pi),np.log(A[u]),L

def forward(P,A,L, forced=0):
    B,T,K=L.shape
    f=np.empty_like(L); f[:,0]=P+L[:,0]
    if forced==T: f[:,0,0]=-np.inf
    for t in range(1,T):
        f[:,t]=L[:,t]+np.logaddexp(f[:,t-1,0,None]+A[:,t,0,:],f[:,t-1,1,None]+A[:,t,1,:])
        if forced and t>=T-forced: f[:,t,0]=-np.inf
    return f

def predict(w,u,c,h):
    P,A,L=factors(w,u,c)
    f=forward(P,A,L); z=np.logaddexp(f[:,-1,0],f[:,-1,1]); r=np.zeros_like(f)
    for t in range(L.shape[1]-2,-1,-1):
        next_=L[:,t+1]+r[:,t+1]
        r[:,t]=np.logaddexp(A[:,t+1,:,0]+next_[:,0,None],A[:,t+1,:,1]+next_[:,1,None])
    g=forward(P,A,L,h)
    return np.exp(f[:,:,1]+r[:,:,1]-z[:,None]), np.exp(g[:,-1,1]-z),z

def named_geometry_ablation(w,u,c,h,coordinates=None):
    """Placement changes resource planning, not the graph or sum-product."""
    if coordinates is not None and (np.ndim(coordinates)!=2 or np.shape(coordinates)[1]!=2
                                    or not np.all(np.isfinite(coordinates))):
        raise ValueError("coordinates must be finite 2D placement")
    return predict(w,u,c,h)

def enumerate_worlds(w,u,c,h,lag2=False):
    """Independent probability-domain exhaustive oracle; deliberately not factors/forward."""
    B,T=u.shape
    if T>15: raise ValueError("exhaustive verification limited to T<=15")
    pi,A,E=tables(w); states=((np.arange(2**T)[:,None]>>np.arange(T))&1)
    p=np.broadcast_to(pi[states[:,0]],(B,len(states))).copy()
    for i in range(T):
        a=states[:,i]
        if i:
            pr=A[u[:,i,None],states[:,i-1],1]
            if lag2 and i>=2: pr=.43*pr+.57*np.where(states[:,i-2]==1,.94,.015)
            p*=np.where(a[None,:],pr,1-pr)
        for s in range(2):
            em=E[a,s]
            p*=em**c[:,i,s,1,None]*(1-em)**c[:,i,s,0,None]
    p/=p.sum(1,keepdims=True)
    return p@states,p[:,np.all(states[:,-h:]==1,axis=1)].sum(1),p

def observations_from_counts(c):
    # Binary observations as nine numeric features, all available at inference.
    v=c[:,:,:,1]-c[:,:,:,0]; n=c.sum(axis=-1)
    return v[:,:,0],v[:,:,1],n[:,:,0],n[:,:,1]

def direct_features(u,c,h=None):
    a,b,k,l=observations_from_counts(c); B,T=u.shape
    if h is None:
        z=a+b
        before=np.pad(z[:,:-1],((0,0),(1,0)))
        after=np.pad(z[:,1:],((0,0),(0,1)))
        return np.stack([np.ones_like(a),a,b,k,l,u,before,after,np.broadcast_to(np.arange(T)==0,(B,T))],-1)
    z=(a+b)[:,-h:]; prior=(a+b)[:,T-h-1] if h<T else np.zeros(B)
    return np.stack([np.ones(B),z.sum(1),u[:,-h:].sum(1),np.full(B,h),
                     z[:,-1],z[:,0],prior,(k+l)[:,-h:].sum(1)],-1)

def fit_direct(seed,x,u,c):
    from scipy.optimize import minimize
    rng=np.random.default_rng(seed)
    F=direct_features(u,c).reshape(-1,9); yl=x.ravel()
    G=np.concatenate([direct_features(u,c,h) for h in (2,3,4)])
    yr=np.concatenate([np.all(x[:,-h:]==1,axis=1) for h in (2,3,4)])
    def train(X,y):
        def fun(w):
            z=X@w; loss=np.mean(np.logaddexp(0,z)-y*z)+1e-5*(w@w)
            return loss,(X.T@(expit(z)-y))/len(y)+2e-5*w
        r=minimize(fun,rng.normal(0,.08,X.shape[1]),jac=True,method="L-BFGS-B",options={"maxiter":200,"ftol":1e-12})
        if not r.success: raise RuntimeError(r.message)
        return r.x
    return train(F,yl),train(G,yr)

def direct(w,u,c,h):
    return expit(direct_features(u,c)@w[0]),expit(direct_features(u,c,h)@w[1])
