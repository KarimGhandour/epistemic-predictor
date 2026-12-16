"""Two stipulated observational-equivalence and measurement objective examples."""
import json,math,random,statistics,time
P=(.46,.24,.20,.10);G=(0,0,1,1);N=12000
B={ 'causal_direction':([.4,.1,.1,.4],{'repeat_observation':(.50,.50,.50,.50),'calibrate_instrument':(.03,.97,.03,.97),'randomize_X_observe_Y':(.24,.30,.76,.70),'control_intervention':(.45,.99,.55,.01),'weak_intervention':(.40,.42,.60,.58)}),'oscillator_symmetry':([.10,.40,.40,.10],{'unforced_binary_phase':(.50,.50,.50,.50),'calibrate_offset':(.04,.95,.04,.95),'phase_locked_force':(.19,.26,.77,.70),'cross_channel_probe':(.08,.96,.86,.12),'weak_force':(.35,.40,.64,.60)})}
def H(p): return -sum(x*math.log(x) for x in p if x)
def q(p):return sum(w*g for w,g in zip(p,G))
def post(row,y):
    r=[w*(a if y else 1-a) for w,a in zip(P,row)];z=sum(r)
    return z,[x/z for x in r]
def criteria(actions):
    s={}
    for a,row in actions.items():
        z,p1=post(row,1);_,p0=post(row,0)
        s[a]={'output_entropy':H((z,1-z)), 'full_hypothesis_EIG':H(P)-z*H(p1)-(1-z)*H(p0), 'query_weighted':q(P)*(1-q(P))-z*q(p1)*(1-q(p1))-(1-z)*q(p0)*(1-q(p0)), 'disagreement':sum(w*(x-z)**2 for w,x in zip(P,row))}
    return s
def main():
    o={}
    for i,(domain,(obs,actions)) in enumerate(B.items()):
        observational=[obs]*4;assert all(x==obs for x in observational)
        seed=80203+i;rng=random.Random(seed);names=list(actions)
        states=rng.choices(range(4),weights=P,k=N)
        draws=[(rng.random(),rng.randrange(len(names))) for _ in range(N)]
        results={}; s=criteria(actions)
        for policy in ['random','output_entropy','full_hypothesis_EIG','query_weighted','disagreement']:
            t=time.perf_counter()
            action=None if policy=='random' else max(criteria(actions).items(),key=lambda a:a[1][policy])[0]
            dt=time.perf_counter()-t
            key='query_weighted';exact=s[action][key] if action else statistics.mean(row[key] for row in s.values()); ds=[]
            for j,(u,k) in zip(states,draws):
                row=actions[action or names[k]];_,p=post(row,u<row[j]);ds.append((G[j]-q(P))**2-(G[j]-q(p))**2)
            gain=statistics.mean(ds);se=statistics.stdev(ds)/math.sqrt(N)
            assert abs(gain-exact)<6*max(se,1e-12)
            results[policy]={'action':action or 'uniform','exact_query_brier_gain':exact,'simulated_gain':gain,'paired_se':se,'decision_seconds':dt,'likelihood_cells':40 if action else 0}
        assert all(results['query_weighted']['exact_query_brier_gain']+1e-12>=v['exact_query_brier_gain'] for v in results.values())
        o[domain]={'observational':observational,'actions':actions,'prior':P,'query':G,'seed':seed,'n':N,'acquisition_scores':s,'results':results}
    print(json.dumps(o,indent=2))
if __name__=='__main__':main()
