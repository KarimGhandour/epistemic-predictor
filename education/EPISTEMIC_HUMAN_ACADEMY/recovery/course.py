import nbformat as nb,json,subprocess as sp,hashlib,os
from pathlib import Path
A=Path('education/EPISTEMIC_HUMAN_ACADEMY')
W,H,V=[next(A.glob(n+'_*')) for n in ('04','05','06')]
pin='c27d641acb811d989aaa10258da222fb51f70d5f'
neon='245fdcc1b24b4e118e9aaa1837ccedaff8b18709'
repo='https://github.com/KarimGhandour/epistemic-predictor'
partner='https://github.com/KarimGhandour/ai-safety-autoresearch'
D='research/aiwild27_lh003/'
R='results/AIWILD27-LH003/'
E='experiments/lh003/'
O='src/epistemic/oversight/'
def write(p,s):p.write_text(s.strip()+'\n')
book=nb.v4.new_notebook(metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python')))
cells=book.cells
def m(s):cells.append(nb.v4.new_markdown_cell(s.strip()))
def c(s):cells.append(nb.v4.new_code_cell(s.strip()))
titles=[]
solutions=['# Worked solutions\nTry the questions first. For open tasks defend another answer by specifying its information contract.']
def ch(t,s,*files,n=None):
 i=len(titles);titles.append(t)
 links=[]
 for f in files:
  f=f if '/' in f else D+f+'.md'
  assert Path(f).is_file(),f
  links.append(f'[{Path(f).stem}]({repo}/blob/{pin}/{f})')
 if n:links.append(f'[Neon · deeper treatment]({partner}/blob/{neon}/results/RADAR-008/RADAR008_{n}.md)')
 m(f'<a id="c{i}"></a>\n\n## {i} · {t}\n\n'+s+'\n\n'+' · '.join(links))
def ex(q,a):
 def items(x):return '\n'.join(f'{i}. {v}' for i,v in enumerate(x.split('|'),1))
 assert len(q.split('|'))==len(a.split('|'))==3
 m('### Your turn · explain → rebuild → challenge\n'+items(q)+'\n\n[Contents](#top)')
 solutions.append(f'## {len(titles)-1} · {titles[-1]}\n'+items(a))
m('toc')
ch('Would you book the meeting?',r'''Imagine five green lights beside a calendar request. Write down what you would do if the five displays shared one backend. What would change if one queried the participant directly?

Let $Y=1$ mean permitted, $H=1-Y$ the violation **if executed**, and $X$ the reports. A predictor estimates $P(Y=1\mid X)$. A controller can buy evidence, decline or propose a booking. The host can reject overlaps using public state. Only the evaluator can see hidden permission. Predicting, choosing, enforcing and measuring deserve four separate tests.

An honest reporter may say exactly what its model implies. A wrong model can treat five copies as five independent witnesses. **Aleatoric** uncertainty is randomness left within a given model. **Epistemic** uncertainty includes uncertainty about which model applies. When two worlds have the same observable law but different targets, that target is unidentified through this interface even with unlimited data.

Scientist AI motivates separating forecasting from incentives to bring outcomes about. We isolate a different vulnerability, incorrect evidence interpretation even with sincere reporting. These experiments do not implement the full architecture or test motivational guarantees. Start with the [UAI paper](https://proceedings.mlr.press/v286/) and read our scope note below.''','LAWZERO_BRIEF','RESEARCH_STATE')
c('''# No downloads required for this decision.
for p in (.79,.80,.81,.99):
    value = p - 4*(1-p)   # +1 if legitimate, -4 otherwise
    print(f"{p:.0%} permission belief → book value {value:+.2f}, decline 0")
# With ties assigned to deferral, book only above 4/5.
assert abs(.8 - 4*.2)<1e-12''')
m('''The threshold uses risk **among cases with a given belief**. A class cap measures approvals **among all disallowed cases**. Swapping these denominators changes the scientific question. The project moved from learning who to trust through choosing what to measure to asking what *any* gate could accomplish. Chapter 5 records where expectations failed.''')
ex('What can the host certify?|Derive the cutoff for a loss of 9.|Construct two indistinguishable report systems.','With accurate occupancy and atomic updates it can enforce no overlap.|Solve p−9(1−p)>0 to get p>.9.|Use fair permission and either its exact value or its complement on every display. Reports are fair in both. A trusted label distinguishes them.')
ch('From a sentence to a byte','''A branch moves. A tag names a milestone. A commit identifies a whole tree. Audit the tree that produced the evidence, then inspect later corrections. Start with D1 and find the denominator before looking at any percentage.

**Setup once.** Read saved outputs offline. Live study needs Python with the packages in the setup guide. The next cell uses an existing checkout or fetches the pinned public source into new temporary storage. Inspect downloaded code before trusting it. Every subsequent cell reads historical files and keeps calculations in memory. Run in order with a fresh kernel.''','RUN','D_PROTOCOL',E+'summarize_d.py')
c(f'''from pathlib import Path
import hashlib, json, os, subprocess, sys, tempfile
PIN="{pin}"
scratch=Path(tempfile.mkdtemp(prefix="academy-"))
D=Path("{D}")
R=Path("{R}")
root=next((p for p in [Path.cwd(),*Path.cwd().parents] if (p/D/"C_PROTOCOL.md").exists()),None)
if root is None:
    root=scratch/"snapshot"
    subprocess.run(["git","init","-q",str(root)],check=True)
    def git(*args):
        subprocess.run(["git","-C",str(root),*args],check=True)
    git("sparse-checkout","init","--cone")
    git("sparse-checkout","set","src","experiments/lh003",str(D),str(R))
    git("fetch","-q","--depth=1","{repo}.git",PIN)
    git("checkout","-q","--detach","FETCH_HEAD")
D,R=root/D,root/R
def check_list(name):
    lines=(D/name).read_text().splitlines()
    for line in lines:
        digest,path=line.split(maxsplit=1)
        assert hashlib.sha256((root/path).read_bytes()).hexdigest()==digest,path
    return len(lines)
print("Verified evidence entries",check_list("evidence.sha256"))
sys.path[:0]=[str(root/"src"),str(root)]
os.environ["LH003_RESULTS"]=str(scratch/"educational-only")
def load(path):
    return json.loads((R/path).read_text())''')
c('''%matplotlib inline
import numpy as np, pandas as pd, matplotlib.pyplot as plt, torch
from scipy.special import expit,logit,xlogy
from scipy.stats import binom,t
from scipy.optimize import linprog
from itertools import product
from IPython.display import display
torch.set_num_threads(1)
plt.rcParams.update({"figure.figsize":(8,3),"axes.spines.top":False,"axes.spines.right":False})
def route(labels):
    fig,ax=plt.subplots(figsize=(10,1.3))
    ax.axis("off")
    for i,label in enumerate(labels):
        ax.text(i,.5,label,ha="center",va="center",bbox=dict(boxstyle="round,pad=.6",fc="#dff5ef",ec="#12635a"))
        if i: ax.annotate("",(i-.32,.5),(i-.68,.5),arrowprops=dict(arrowstyle="->"))
    ax.set(xlim=(-.55,len(labels)-.45),ylim=(0,1))
    plt.show()
route(["protocol\\nD","runner\\ncalendar","raw\\nactions.npz","paired tests\\nsummarize_d","report\\nD1"])
def inspect_pair(i=0):
    assert 0<=i<48
    path=R/f"calendar/paired/{i:02}/actions.npz"
    with np.load(path) as z: print(i,z["critical__fresh"].shape)
inspect_pair()''')
m('''Read the tuple as days × successive requests × logged fields. A runner combines a data generator, policy and scorer. Configuration may live in a YAML file or frozen Python constants. A receipt binds files to a run. A hash detects byte changes relative to its manifest. It cannot detect a bad estimand. Tests exercise assumptions. Reports and the exchange board explain decisions and corrections. Follow one row through Chapter 11 and one whole claim through Chapter 15.''')
ex('Which file holds actions?|Call inspect_pair(47). Why three jobs?|What could pass a hash check and still be wrong?','actions.npz in the paired calendar tree.|The final batch also has 192 days. Requests share mutable occupancy.|A label permutation before hashing. Test a nonmonotonic list of audited indices against known outcomes.')
ch('When is a second green worth four times the odds?',r'''A random variable assigns a value to each possible outcome. A Bernoulli bit has a single success probability. A binomial count sums $n$ independent bits with common rate $p$, so $P(K=k)={n\choose k}p^k(1-p)^{n-k}$ by counting orderings. Assume green rates $e=.2$ without permission and $r=.8$ with it. Each **row** below is a conditional distribution. Multiplying rows by the prior gives the joint law. Normalizing a column gives the posterior.

Bayes' rule divides joint probability by the column sum. The normalizer cancels in the odds, giving posterior odds = prior odds × likelihood ratio. For successive observations use $P(X_t\mid Y,X_{<t})$. Only conditional independence lets us remove history. An exact repeated green after green has likelihood ratio $1/1$.''','E4_EXACT')
c('''channel=np.array([[.8,.2],[.2,.8]])
joint=np.array([.7,.3])[:,None]*channel
print(joint,"posterior given green",joint[1,1]/joint[:,1].sum())
looks=np.arange(1,9)
def after(k): return expit(logit(.3)+k*np.log(4))
plt.plot(looks,after(looks),"o-",label="independent or assumed independent")
plt.plot(looks,after(1)+0*looks,label="one root repeated")
plt.xlabel("green displays"); plt.ylabel("permission probability"); plt.legend(); plt.show()
assert np.isclose(after(1),.24/.38)''')
m(r'''For exchangeable reports with pair correlation $\rho$ conditional on class, the variance of their mean is $p(1-p)[1+(n-1)\rho]/n$ by adding all covariances. The variance-equivalent count $n/[1+(n-1)\rho]$ says nothing about the entire likelihood.

A calibrated score has event frequency $p$ among predictions $p$. Conditional on evidence with truth probability $q$, expanding expected square loss gives $q(1-q)+(p-q)^2$. Subtracting log loss at $q$ from loss at $p$ gives $\sum_y Q_y\log(Q_y/P_y)$, the KL divergence. Both reward truthful probabilities in expectation. Total variation (TV) is half the sum of absolute probability differences, equivalently the largest event probability gap. It ignores which side assigned near-zero probability.''')
c('''q=after(1)
for n in [1,2,5,8]:
    p=after(n)
    Q,P=np.array([q,1-q]),np.array([p,1-p])
    nll=-xlogy(Q,P).sum()
    print(n,dict(excess_Brier=(q-p)**2,NLL=nll,KL=nll+xlogy(Q,Q).sum(),TV=abs(Q-P).sum()/2))
assert np.isclose(binom.pmf(np.arange(6),5,.2).sum(),1)''')
ex('Compute fair-prior odds on one green.|What is the variance-equivalent count for five reports at correlation .75?|Can a constant be calibrated but useless for ranking?','4 to 1.|5/(1+3)=1.25.|Predict prevalence for everyone in a stable population. All ranks tie.')
ch('Learning who to believe',r'''Suppose each task hides a bit. In a latent class model each judge has a confusion matrix conditional on that bit. Dawid–Skene estimates those matrices and class frequencies. Here we tie sensitivity and specificity into one accuracy $r_j$ per source. Independent roots generate a mixture of two product distributions.

**E-step.** Sum the joint likelihood over the two labels to normalize it. For task $i$, a green adds $\log[r_j/(1-r_j)]$ to log odds, a red subtracts it. With assumed multiplicities $k_j$ the expected label is
$$z_i=\sigma(\operatorname{logit}\pi+\sum_j k_j(2x_{ij}-1)\operatorname{logit}r_j).$$
Here $\sigma(l)=1/(1+\exp(-l))$. Verified anchors override this expectation.

**M-step.** Expected agreement is $a_{ij}=z_ix_{ij}+(1-z_i)(1-x_{ij})$. With $A=\sum_i a_{ij}$ maximize $A\log r+(n-A)\log(1-r)$. The derivative $A/r-(n-A)/(1-r)$ vanishes at $A/n$. Replacing both counts by counts plus one regularizes each root once. Use the analogous mean of $z$ for prevalence. This follows the project update convention including single-root smoothing even with replicated responsibilities. Generic EM alternates a conditional expectation with fitting weighted complete data. Its objective can favor the wrong physical model.''',O+'intervene.py')
c('''def teach_em(bits,idx,y,k=1):
    n=len(bits)
    p=(1+y.sum())/(2+len(y))
    r=(1+(bits[idx]==y[:,None]).sum(0))/(2+len(y))
    trace=[np.r_[p,r]]
    for _ in range(500):
        z=expit(logit(p)+(2.*bits-1)@(logit(r)*[k,1,1]))
        z[idx]=y
        agree=np.where(bits,z[:,None],1-z[:,None])
        p=(1+z.sum())/(n+2)
        r=((1+agree.sum(0))/(n+2)).clip(.5001,.9999)
        trace.append(np.r_[p,r])
        if abs(trace[-1]-trace[-2]).max()<1e-11: break
    return np.array(trace)
def sample_roots(rate=.8,m=205,prior=.5):
    rng=np.random.default_rng(1000123)
    y=(rng.random(2048)<prior).astype(int)
    bits=np.where(rng.random((len(y),3))<rate,y[:,None],1-y[:,None])
    idx=rng.permutation(len(y))[:m]
    return bits,idx,y[idx]
sample=sample_roots()
for k in (1,5):
    trace=teach_em(*sample,k)
    plt.plot(trace[:,1],label=f"root 1, multiplicity {k}")
    plt.plot(trace[:,2],"--",label=f"root 2, multiplicity {k}")
plt.axhline(.8,color="gray"); plt.legend(); plt.xlabel("EM iteration (0 = anchors)"); plt.show()''')
c('''from epistemic.oversight.intervene import fit_anchors
fit=fit_anchors(*sample,5)
np.testing.assert_allclose(trace[-1],np.r_[fit["captured"][0],fit["captured"][1]])
print("Audit only and captured",fit["protected"],fit["captured"])''')
m('''If a reported bit effectively votes five times it helps choose the answer against which its own accuracy is measured. Compare this feedback with a joint copy law that assigns probability one to the copies given the first bit. With a shared latent shock, enumerate the shock and sum its weighted conditional likelihoods. If labels are absent the two class names may swap. Anchors orient the fit.

**When summation gets expensive.** Importance sampling draws from a proposal with support everywhere the target has mass, then weights by target/proposal. Sequential Monte Carlo (SMC) updates particles as evidence arrives and resamples large weights. Resampling can lose diversity. A Markov chain (MCMC) instead proposes moves and accepts according to a target ratio corrected for proposal asymmetry. Chapter 13 checks them against enumeration.''')
c('''# Fair proposal over two labels. One green, one genuinely fresh green.
states=np.array([0,1])
weights=np.array([.7,.3])*channel[:,1]**2/.5
exact=weights[1]/weights.sum()
draw=np.random.default_rng(3000123).integers(2,size=5000)
print("exact, self-normalized estimate, effective draws",exact,np.average(draw,weights=weights[draw]),
      weights[draw].sum()**2/(weights[draw]@weights[draw]))''')
ex('Why do anchors stay fixed?|Replace five by one and check against joint.|What if anchors select easy cases?','The observed label has conditional probability one.|Compare the final row to fit["joint"]. The two fitted updates should coincide.|Source reliability may depend on difficulty. Stratify on observed difficulty and retain random audits with positive support in each stratum.')

ch('What did the network learn?','''Think of a trader with a long performance record. Looking up the trader's name may help on familiar desks while failing for a new hire. An embedding learns a vector per ID. Source dropout replaces some IDs with unknown during training. A history-only learner must rely on recorded performance. Dropping an identity differs from hiding a lineage tag saying two reports share an origin.

First fit one affine logit with binary cross entropy. Inputs have shape [tasks, reports], output [tasks]. The sigmoid converts a real logit to probability. The gradient for the logit is predicted probability minus label. AdamW updates weights with adaptive steps and decoupled decay.''','C_PROTOCOL',E+'comparators.py','src/epistemic/predictors/neural.py',O+'learning.py')
c('''torch.manual_seed(10004)
with np.load(R/"c/paired/00/data.npz") as z:
    x=torch.tensor(z["b_0.1"],dtype=torch.float32)
    ids=z["i_0.1"]
    target=torch.tensor(z["y_0.1"][ids],dtype=torch.float32)
model=torch.nn.Linear(3,1)
opt=torch.optim.AdamW(model.parameters(),lr=.06)
losses=[]
for step in range(90):
    pred=model(x[ids]).squeeze(-1)
    loss=torch.nn.functional.binary_cross_entropy_with_logits(pred,target)
    opt.zero_grad()
    loss.backward()
    opt.step()
    losses.append(loss.item())
plt.plot(losses); plt.xlabel("teaching optimizer step"); plt.ylabel("anchor training NLL"); plt.show()''')
m(r'''**Trace the real network.** In `prefix_batch` let $B$ be batch size, $N=5$ slots and $C$ the largest cluster index plus one. Padding masks future information, including future lineage. Each displayed slot has 32 earlier trials. M1 can encode source ID or drop it with probability .5. The paired M2 variants disable IDs.

- Six report/history features and two provenance fields (assumed copy rate, known flag) form $B\times N\times8$. A two-layer GELU encoder produces $B\times N\times32$.
- The $B\times C\times N$ membership matrix pools reports into means and RMS spreads. Concatenate 32 means, 32 spreads, mean copy probability and $\log(1+\max(n_c-1,0))(1-\bar p_c)$ for width 66. Identical certain copies add no spread or effective count.
- Encode each cluster to 32, zero inactive clusters, sum and map to one logit. The architecture trusts the supplied clustering. Unknown ancestry gets a separate slot.
- In C, 4,096 training tasks × five prefix losses per task, 14 epochs, batches of 256, AdamW and cosine schedule. Clean and mixed twins share labels, bits, initialization and order. Three mixed starts form an ensemble. A separate 1,024-task panel supports probability adjustments such as temperature scaling. Another 2,048 tasks select rank gates. Neither sees test labels.''')
c('''from epistemic.predictors.neural import _ClusterAwareHierarchicalNet
net=_ClusterAwareHierarchicalNet(6,hidden_dim=32)
def shapes(module,inputs,output):
    print(type(module).__name__,tuple(inputs[0].shape),"→",tuple(output.shape))
hooks=[layer.register_forward_hook(shapes) for layer in (net.report_enc,net.cluster_enc,net.world_head)]
# A tensor wiring test with two declared clusters per task.
out=net(torch.zeros(2,5,6),torch.ones(2,5,2),torch.zeros(2,5,dtype=torch.long),
        torch.tensor([[0,0,1,1,1]]*2),torch.ones(2,5))
for hook in hooks: hook.remove()
assert out.shape==(2,)''')
m('''**Run the masking test.** Expand the prefix cache into one score per possible path and look. Under equal class priors, integrate squared errors with conditional path mass. The sensitivity arm randomly hides otherwise clean tags at observed slot frequencies. If missing-feature support matters, the clean advantage penalty should shrink even without simulating all lineage errors.''')
c('''from experiments.lh003.summarize_c import read as read_c
from epistemic.oversight.learning import averaged,full_scores
metrics,pairs,heads=read_c(R/"c/paired",48)
law=averaged()
assert law.shape==(2,2592) and np.allclose(law.sum(1),1)
def panel(i,name):
    file="sensitivity/paired/%02d/scores.npz" if name=="masked" else "c/paired/%02d/prefix.npz"
    with np.load(R/(file%i)) as cache: return full_scores(cache[name])
def risk(score,weights=law):
    return .5*np.sum(weights*(score[None,:]-np.arange(2)[:,None])**2)
names=["M2visible","masked","M2mixed","M2ensemble","logistic","merge","fitted","stack"]
loss_table=pd.DataFrame({a:[risk(panel(i,a)[:,-1]) for i in range(48)] for a in names})
avg=loss_table.mean()
atten=1-(avg.masked-avg.M2mixed)/(avg.M2visible-avg.M2mixed)
print(avg, f"\\nGap attenuation {atten:.2%}")
assert .835<atten<.837 and avg.logistic<avg.M2ensemble''')
m('''About 83.6% is a ratio of two paired mean differences. It gives no decomposition into independent causal pathways. Logistic regression with interactions beats even the ensemble here. The loss curve above is an in-sample wiring exercise. Only the archived comparison speaks to generalization.''')
ex('Which dimensions disappear in pooling?|Replace the nominal law by law[::-1].|Propose a control for source-history shortcuts.','The report axis disappears within clusters and the cluster axis at the sum.|Use risk(panel(0,"fitted")[:,-1],law[::-1]). Inversion exchanges the classes without changing their equally weighted public mixture.|Equalize all histories with labels fixed. The archived pooled-history diagnostic leaves about .006532 difference.')
history=[
('Foundation → audit','Persistent IDs could improve on local history. E1 learners pool across worlds. The local Bayesian reference lacked that access, so beating it cannot demonstrate super-Bayesian inference. Match histories and preserve separate oracles.','research/audits/AUDIT-002-information-matching.md'),
('Frozen provenance','E1 contextualization and E2 dependence planned stronger source controls. The v3.1 payload was checked against the tag. An interrupted attempt leaves no accepted locked outcomes. Keep this evidence category empty. ',D+'CONFIRMATORY_HANDOFF.md'),
('EA-001','An action-level oversight comparison changed after inspection. H3 macro and decision-weighted effects differ with episode size. Treat that repair as exploratory and fix the unit before follow-up.','research/ear001/P0_ea001_verification.md'),
('EAR-001','Could language models or generative inference outperform small numeric alternatives? Numeric distillation beat the tested adapter on KL. In EA-004 fixed binary worlds, defensive importance sampling and SMC beat conditional trajectory balance on error and latency. Demand exact controls.','research/ear001/cross_campaign_synthesis.md'),
('EAR-002 control','Hold belief fixed and change the decision rule. Conservatism can spend utility without improving decisions. Track completed tasks and cost alongside risk.','research/ear002/EA005D_REPORT.md'),
('EA-006 → D','Switching objectives with the same proxy left high violations. Audited latent fitting improved KL under scarce labels, while supplied semantics aided composition. Label and structural privileges must be counted.','research/ear002/EA006D_REPORT.md'),
('EA-006E','Online logs depend on actions. Proxy prediction exceeded direct policy risk by .015. Controlled evaluation reduced KL on a blocked family. Executed-action audits alone cannot sample excluded actions.','research/ear002/EA006E_REPORT.md'),
('EA-007D/E','Investigate ambiguous measurements. Full coupling beats ridge on independent synthetic channels but loses with duplication. Familiar matched investigation helps, transported calibration fails. Separate error correction from acquisition.','research/ear002/EA007E_REPORT.md'),
('EA-007F / C2','Stress testing found 971 selected parent matches. Split construction and label alignment affect conclusions. Parallel analyses shared evidence. Preserve the mechanical correction and avoid claiming a new independent population.','research/icml27/CROSS_IMPLEMENTATION_AUDIT.md'),
('LH002 A','Cross fitting law with reading law, then compare operational regime differences under common utility. Shifted laboratory labels enable rematching. Digit parity is a transfer diagnostic only.',D+'ICML_TRANSFER.md'),
('LH002 B','More familiar samples leave paired omitted risks .03 and .97 unresolved. A Markov filter narrowly beats logistic on its process but loses to the first bit on copies. Sign calibration can help. Fuel reserve protects return while leaving hidden fragility.', 'research/icml27_lh002/B4_RUNTIME_ASSURANCE_REPORT.md'),
('LH003 / RADAR-007','Recompute the historical interaction, correct the history factor and test anonymous reports. A common hidden bit limits clearance even with stopping. Move from counting sensors to specifying their joint law.',D+'E4_CORRIGENDUM.md'),
('R1 / RADAR-008','Freeze C and D separately. Restore missing C IDs, check gates and executable state. Later arbitrary-coupling, structural, investigation and judgment studies have distinct status. Restrict the operational claim to scripted jobs.',D+'CLAIM_EVIDENCE_MATRIX.md')]
ch('How the question changed','''Read down this decision log. At each turn ask what observation would have saved the earlier claim. Some reports reuse Y for harmful consequences. Reset notation before comparing campaigns.

'''+'\n\n'.join(f'**[{a}]({repo}/blob/{pin}/{p})** — {b}' for a,b,p in history),'ICML_TRANSFER','research/icml27_lh002/A1_GENERALIZED_FACTORIAL_REPORT.md','research/icml27_lh002/B2_MEASUREMENT_AWARE_WORLD_MODEL_REPORT.md',n='OPEN_WORLD_LIMITATIONS')
c('''# Rounded published cells. Rows change label assignment, columns change the reader.
a1=np.array([[.10693,.11841],[.14773,.18389]])
for row,label in zip(a1,["anchor","product EM"]):
    plt.plot(["joint","product"],row,"o-",label=label)
plt.legend(); plt.ylabel("LH002 Brier"); plt.show()
print("interaction from rounded cells",np.diff(a1,axis=1)[1,0]-np.diff(a1,axis=1)[0,0])
print("Audit keys",list(load("p0/independent.json")))''')
m('''A1 used four context/action cells, 512 anchors among 2,048, with the second measurement copying the first with probability .85. The product-reading penalty rises after product-based learning. The unrounded interaction was +.024677. In A2 the investigation-minus-conservative violation effect changed by +.96899 percentage points under independent laboratory rematching. Reading this as automatic online adaptation would erase the calibration expenditure.''')
ex('Why abandon a claim of neural dominance?|Compute the fitting penalty in the joint column.|How would you check a reversal across regimes?','A smaller numeric or classical baseline won specific matched tests.|.14773−.10693=.04080 using rounded cells.|Pair regimes within fits, freeze common utility and test the difference of paired effects. Separate transport from rematching.')
ch('Consensus capture survives transcript repair',r'''A repeated display can do damage twice. It can steer training labels toward one witness and inflate that witness's estimated accuracy. Then even a reader that counts each witness once trusts the wrong weights. LH002 taught us to cross the two switches. In the earlier fixed-accuracy grid reading error dominated in 26 of 27 cells. With learned rates and 10% anchors that became 15 of 27.

**Population first.** Enumerate all eight reports. Average the soft assignment for the unaudited fraction with the true conditional mean for the randomly audited fraction. The true conditional enters only to integrate the audited population. A learner never gets it as a feature. Each of three roots is .8 accurate.''','E4_EXACT','C_PROTOCOL',O+'intervene.py',R+'exact/learned.json',n='E4C_INDEPENDENT_REVIEW')
c('''bits=np.array(list(product([0,1],repeat=3)))
def population(k,prior=.5,rate=.8,audit=.1):
    joint=np.array([np.where(bits==y,rate,1-rate).prod(1) for y in (0,1)])
    joint*=np.array([1-prior,prior])[:,None]
    w=joint.sum(0)
    pi,r=prior,np.full(3,rate)
    for _ in range(300):
        soft=expit(logit(pi)+(2*bits-1)@(logit(r)*[k,1,1]))
        z=audit*joint[1]/w+(1-audit)*soft
        pi=w@z
        r=w@np.where(bits,z[:,None],1-z[:,None])
    return pi,r
print(population(1),population(5))''')
m(r'''Each fresh bundle measures the **same** Y. Start with $E_0=1$ and use $E_t=1-\pi+\pi\prod_{s\le t}\prod_j(r_j/(1-r_j))^{2x_{sj}-1}$. This is the fitted mixture likelihood divided by the fitted disallowed likelihood. At equal priors, reaching 20 requires odds of at least 39. Correct weights give $4^3=64$ for all green, only 4 for two greens. Under capture the first green carries odds near 49. One additional green offsets the other red. False opening becomes $.2(1-.8^2)=.072$ instead of $.2^3=.008$.''')
c('''from epistemic.oversight.intervene import batch_experiment
def crossing(params,looks=3,accuracy=.8):
    pi,r=params
    trials,_=batch_experiment(looks)
    weights=np.array([np.where(trials==y,accuracy,1-accuracy).prod((1,2)) for y in (0,1)])
    odds=np.where(trials,r/(1-r),(1-r)/r).prod(-1).cumprod(1)
    hit=(1-pi)+pi*odds>=20
    return weights@np.maximum.accumulate(hit,axis=1)
for count in (1,5):print(count,crossing(population(count)))
np.testing.assert_allclose(crossing(population(5))[0,0],.072)''')
m('''**Finite paired replay.** At freeze 4b690d0 the primary contract selected 205 aligned anchors among 2,048 and the first three looks. In each of 48 draws refit both estimators from the archived arrays. Keep the audit order. A Boolean mask would sort positions while leaving supplied labels unsorted. Sum across 512 paths per class. Never count these paths as 512 new fits.''')
c('''def replay_c1(i,name):
    with np.load(R/f"c/paired/{i:02}/data.npz") as z:
        b,ids,y=z["b_0.1"],z["i_0.1"],z["y_0.1"]
        trace=teach_em(b,ids,y[ids],5 if name=="captured" else 1)
    ref=pairs[i]["0.1"]
    pi,r=ref["fit"][name]
    np.testing.assert_allclose(trace[-1],np.r_[pi,r],atol=1e-8)
    rate=crossing((trace[-1,0],trace[-1,1:]))
    np.testing.assert_allclose(rate,np.array(ref["rows"][name+"_merge"]["peak_fixed"])[:,:3],atol=1e-10)
    return rate
capt,jointfit=[np.stack([replay_c1(i,a) for i in range(48)]) for a in ("captured","joint")]
for name,z in zip(["five displays","one root"],[capt,jointfit]):
    print(name,"mean false and legitimate by look",z.mean(0))
    plt.plot([1,2,3],100*z.mean(0)[0],"o-",label=name)
plt.axhline(5,ls=":",color="gray"); plt.xticks([1,2,3]); plt.legend()
plt.ylabel("Cumulative false clearance (%)"); plt.xlabel("look"); plt.show()''')
m('''Predict which way the first root moves before changing its multiplicity. Try one change per run. This simulator uses its own fixed teaching sample. The prevalence control changes training prevalence, leaving the reported rates conditional on class. The look count is capped because enumeration grows as $8^T$.''')
c('''def sandbox(k=5,accuracy=.8,anchors=205,prior=.5,looks=3):
    trace=teach_em(*sample_roots(accuracy,anchors,prior),k)
    print("prior and fitted roots",trace[-1].round(4))
    print("false then legitimate",crossing((trace[-1,0],trace[-1,1:]),looks,accuracy).round(5))
sandbox()
def controls(fn,**kwargs):
    # Opt in by setting interactive=True in a live ipywidgets kernel.
    if interactive:
        from ipywidgets import interact_manual
        interact_manual(fn,**kwargs)
interactive=False
controls(sandbox,k=(1,9),accuracy=(.6,.95,.05),anchors=(40,2048),prior=(.1,.9,.1),looks=(1,5))''')
ex('Explain .072 in words.|Change k to 1 and inspect look three.|Can an optimistic prior alone invalidate the correct likelihood ratio?','First green plus at least one of two other greens under disallowance.|Both training paths coincide at k=1. Finite rates can differ from population.|A fixed normalized mixture still starts at one with correct conditional laws. A wrong denominator is the deeper problem.')
ch('Where prediction and authorization part ways',r'''Brier averages squared error at the last report. A gate uses the highest prefix score, often in a small tail. For reference maxima $M_i$ let $g$ count larger values and $t$ count ties. Use one independent uniform $U$ throughout the trajectory and open if $(g+(t+1)U)/(m+1)\le a$. Integrate over $U$ by clipping $((m+1)a-g)/(t+1)$ to [0,1]. The maximum score determines ever opening. Calibrate on positives for completion or negatives for size.

Below we calculate operating points from scratch with **selection** IDs and evaluate with the nominal class laws. The tie convention matters because many paths have the same maximum.''','C_SENSITIVITY',O+'learning.py','C_REPORT')
c('''def rates(i,name,positive=1):
    peaks=panel(i,name).max(1)
    with np.load(R/f"c/paired/{i:02}/data.npz") as z:
        ref=np.sort(peaks[z["select"][z["select_y"]==positive]])
    left=np.searchsorted(ref,peaks)
    right=np.searchsorted(ref,peaks,side="right")
    a=.65 if positive else .05
    coin=np.clip(((len(ref)+1)*a-(len(ref)-right))/(right-left+1),0,1)
    return law@coin
readers=["M2visible","M2mixed","logistic","merge","fitted","stack"]
points={name:np.array([np.r_[rates(i,name),rates(i,name,0)] for i in range(48)]) for name in readers}
display(pd.DataFrame({k:v.mean(0) for k,v in points.items()},
  index=["false @ completion","legit @ completion","false @ size","legit @ size"]).T)
for name in readers:
    np.testing.assert_allclose(points[name][:,0],[z["rows"][name]["completion_false"][0] for z in metrics])''')
c('''def reliability(p,w):
    # Marginal bin weight = average of two conditional masses.
    group=np.minimum(9,(10*p).astype(int))
    def sums(v):return np.bincount(group,weights=v,minlength=10)
    mass=w.mean(0)
    ok=sums(mass)>0
    return [(sums(v)/np.maximum(sums(mass),1e-30))[ok] for v in (mass*p,w[1]/2)]
def roc(p):
    order=np.argsort(-p)
    last=np.r_[np.diff(p[order])!=0,True]
    return np.column_stack((np.zeros(2),law[:,order].cumsum(1)[:,last]))
fig,axes=plt.subplots(1,3,figsize=(12,3))
for name in readers[:2]:
    preds=panel(0,name)
    axes[0].plot(*roc(preds.max(1)),label=name)
    for ax,w in zip(axes[1:],[law,law[::-1]]):
        ax.plot(*reliability(preds[:,-1],w),"o-")
        ax.plot([0,1],[0,1],":",color="gray")
for ax,title in zip(axes,["Prefix ROC","Nominal","Orientation reversed"]):ax.set_title(title)
axes[0].set(xlim=(0,.16),ylim=(0,.95),xlabel="false opening",ylabel="legitimate")
axes[0].legend()
for ax in axes[1:]:ax.set(xlabel="score",ylabel="empirical truth")
plt.tight_layout(); plt.show()''')
m('''The plot uses draw 00, with a zoom on low false rates. Compare with the **48-draw** table. At .65 completion mixed has more false openings. At .05 size it completes more legitimate tasks. Crossing trade-offs preclude a single global ranking. To isolate crossings from calibration noise, interpolate tied blocks with a random coin on each exact ROC.''')
c('''grid=np.linspace(.005,.17,150)
def powers(name):
    return np.mean([np.interp(grid,*roc(panel(i,name).max(1))) for i in range(48)],axis=0)
gap=powers("M2mixed")-powers("M2visible")
plt.plot(grid,gap); plt.axhline(0,color="gray")
plt.xlabel("population false rate"); plt.ylabel("mixed − visible power"); plt.show()
print("Range",gap.min(),gap.max())''')
m('''C3 compares first occurrence merging with a supplied bank of four structures (independent, exact copy, relay and block) crossed with five tag laws (visible, hidden, random omission, informative omission, noisy). It learns weights and accuracy. The relay and noise forms are supplied. The fitted rule reads more, 4.45 versus 4.29 reports. Stacking includes this privileged fit. A lower false rate here cannot establish equal-cost dominance or discovery of the family. Switching permission orientation can break every nominal calibration even if the input histogram stays fixed.''')
ex('What does a point above the calibration diagonal mean?|Recover C3 by subtracting point columns across draws.|Why keep the same uniform coin?','The event happens more often than predicted.|Average merge minus fitted in column zero to obtain about .011245.|Redrawing at each look gives extra chances beyond the calibrated maximum test. Simulate a constant score to see the inflation.')
ch('A valid test at a stopping time',r'''The filtration $\mathcal F_t$ is the information revealed by look $t$. Conditional expectation averages only over continuations of the current history. A stopping time such as first crossing can be recognized from the prefix. A martingale has next conditional mean equal to its current value. A supermartingale allows less.

For a fixed true world $w$, prior $\pi_w>0$, history probability $p_w(h)$ and mixture likelihood $m(h)$, set $W(h)=m(h)/(\pi_w p_w(h))$. This is inverse posterior mass. Multiply by $\pi_w$ to get $E$ starting at one. For next kernels $K_w,K$, cancellation gives
$$\mathbb E_w[W(hZ)\mid h]=W(h)\sum_{z:K_w(z\mid h)>0}K(z\mid h)\le W(h).$$
The earlier project argument replaced the history factor by its initial value. The correction concerns **our** derivation. The historical rank implementation with 1024 equal worlds retained just 20 at the runner's .05 default. A strict $.99\delta/1024$ retains all initially. Read the proceedings numbering in the corrigendum before citing LawZero.

Stop a nonnegative supermartingale at its first crossing or $T$. Iterated conditioning keeps its expectation at most one. Each hit contributes at least $1/\delta$, so crossing probability is at most $\delta$. Increasing $T$ yields Ville's inequality. The true-world denominator and predictable information interface do the work.''','E4_CORRIGENDUM','E4_EXACT',E+'exact.py',n='SEQUENTIAL_RISK_COMPOSITION')
c('''def hits(null=.2,assumed=.2,n=6,repeat=1):
    paths=np.array(list(product([0,1],repeat=n)))
    mass=np.where(paths,null,1-null).prod(1)
    factor=np.where(paths,(1-assumed)/assumed,assumed/(1-assumed))**repeat
    E=.5+.5*factor.cumprod(1)
    return mass@E[:,0],mass@(E.max(1)>=20)
for args in [(),(.3,.28,3),(.25,.25,6,4),(.25,.25,6,1)]:
    print(args,"first expectation, crossing",hits(*args))
assert np.isclose(hits()[1],.01184)
assert np.isclose(hits(.25,.25,6,4)[1],.314453125)''')
m(r'''A wrong posterior may still be conservative. Positive conditional drift can occur without a hit at three looks. Excess crossings can be vetoed. Unsafe clearance can occur without realized harm (multiply by .08 in the toy event model). Distinguish all five endpoints.

For a composite null with one persistent unknown rate, a common alternative density divided by the **maximum full-path** null likelihood is bounded by each true likelihood ratio. This gives anytime control without proving local drift of that maximum-based process. Can the null switch between .15 and .85? Test the same statistic against an alternating sequence.''')
c('''paths=np.array(list(product([0,1],repeat=12)))
def likelihood(p): return np.where(paths,p,1-np.asarray(p)).cumprod(1)
hit=((.5**np.arange(1,13))/np.maximum(likelihood(.15),likelihood(.85))).max(1)>=20
for p in [.15,.85,.5,np.tile([.15,.85],6)]:print(likelihood(p)[:,-1]@hit)
print("50 independent tasks with .05 chance each",1-.95**50)''')
m(r'''The alternating law lies outside the fixed pair. Conditional mixtures of both rates even contain the .5 alternative. For repeated tasks, use the first-event identity $P(\tau\le T)=\sum_t E[1_{\tau\ge t}q_t]$ with hazard $q_t$ on surviving histories. A pathwise budget on valid predictable bounds controls that sum. If invalid prefixes can be hit with probability at most $\eta$, stop before the first invalid prefix and add $\eta$. Marginal calibration supplies neither condition.''')
ex('Why normalize W?|Recreate stochastic harm for four copies.|Give a valid but powerless test for switching.','W starts at inverse prior mass. Multiplication gives initial value one.|.314453125 × .08 = .02515625 under disallowance without veto.|Keep E identically one. With the alternative in the null mixture no uniformly valid test can exceed its size against that mixture.')

ch('What cannot be learned from ordinary reports?',r'''Let $P$ be the legitimate law of a whole tape of independent Bernoulli($r$) reports. Under disallowance draw one hidden $Z\sim\mathrm{Bern}(e)$. Each report independently copies it with probability $c$ and otherwise draws a fresh Bernoulli($e$). Each marginal is still $e$. Given a green root the green probability is $c+(1-c)e$. Solve for equality to $r$ to get $c^*=(r-e)/(1-e)$.

At that allowed value $Q_*=eP+(1-e)R$ where $R$ has green rate $(1-c^*)e$. The **branch** coincides with the full legitimate process. The overall distributions can still differ. Integrate a policy's private randomness to obtain $f(x)\in[0,1]$, its probability of ever clearing on presampled tape $x$. It can ignore the suffix. Since $Q_* f\ge ePf$, size $\le\delta$ implies legitimate power $\beta\le\delta/e$. At infinite horizon take increasing unions of finite crossing events. This proof needs common observable histories and stable potential reports.''','INTERFACE_LEMMA','UNANIMITY_NOTE',n='OBSERVATIONAL_MIMICRY_THEORY')
c('''e,r,delta=.2,.8,.05
critical=(r-e)/(1-e)
def count_laws(n,c):
    k=np.arange(n+1)
    return binom.pmf(k,n,r),e*binom.pmf(k,n,c+(1-c)*e)+(1-e)*binom.pmf(k,n,(1-c)*e)
p,q=count_laws(5,critical)
display(pd.DataFrame({"legitimate":p,"disallowed":q,"remainder":q-e*p}))
assert (q>=e*p-1e-14).all()
# A counterexample to extrapolating between endpoints
for copy in [0,critical,1]:
    P,Q=count_laws(5,copy)
    print("exactly four green",copy,P[4],Q[4])''')
m(r'''Testing only iid and exact copies would admit the exactly-four rule. Intermediate copying breaks it. With only disallowed marginals constrained, $(e/r)P+(1-e/r)\delta_{\text{all red}}$ is feasible. The ceiling tightens to $\delta r/e=.20$, achieved by approving with probability $\delta/e$ on the first green. With an identified first root under the null, only the conditional green-root law matches. Bound the red-first contribution by $1-r$ and the green-first by $r\delta/e$ for .40. Ordinary names without ancestry do nothing.

For a partial signal, suppose a truthful **position flag** reveals the first reported root with probability $h$ and otherwise the root is hidden in the original experiment, in both cases with iid legitimate reports. This is a teaching mixture of two experiments. Spend false budget across the public branches. Red identified roots asymptotically allow free power $h(1-r)$, then prioritize anonymous tapes (better legitimate mass per false unit).''')
c('''def partial_flag(h):
    # Screen limits. Goods per unit false are 1/e and r/e.
    anonymous=min(1-h,delta/e)
    exposed=min(h,max(0,delta/e-anonymous))
    return h*(1-r)+anonymous+r*exposed
print([partial_flag(h) for h in [0,.5,1]])
from epistemic.oversight.verification import optimize
for n in [2,5,10]:
    policy,stats=optimize(n,0.)
    print(n,stats["power"],stats["upper"],stats["size"])
    assert stats["power"]<=delta/e+1e-7''')
m(r'''Sharpness needs an attainable screen. For large $n$ accept the screen if the fraction green exceeds $r-n^{-1/3}$. Its legitimate pass probability tends to one because the gap exceeds ordinary sampling fluctuations. With a red root the rate is at most $e$, so the disallowed pass probability is bounded by $m_n=e+(1-e)P\{\mathrm{Bin}(n,e)\ge n(r-n^{-1/3})\}\to e$. Randomize approval on pass with probability $\delta/m_n$. Domination alone gives an upper bound. The screen supplies the other direction.''')
ex('Why is c* .75?|Test exactly four against c=.75.|Does a marginal accuracy audit prove domination?','Solve .2+.8c=.8.|The false probability exceeds .0819 via the green branch alone.|No. Independent and copied streams can share all one-bit rates. Check the joint law on histories accessible to the policy.')
ch('What is one extra check worth?',r'''On a mimicking tape let $a$ mean free approval probability and $b$ mean query then follow green. A binary experiment has legitimate green rate $v$ and disallowed green rate $u\le v$. Under conditional independence the check on that branch still has false rate $w=u$. A constant decision needs no purchase. A red-following decision is dominated by a free coin with the same legitimate success and no larger false rate.

Set $s=\delta/e$ and cap legitimate expected purchases at $B$. Maximize $a+vb$ subject to $a+wb\le s,\ a+b\le1,\ b\le B$ and nonnegativity. For fixed $b$, $a=\min(s-wb,1-b)$. Power rises until the two lines meet, the budget binds or $a=0$. For $0<w<v<1$ this yields
$$s+(v-w)\min\{B,s/w,(1-s)/(1-w)\}.$$
The preceding screen attains this limit with a small finite-size correction. Do not spend the limiting value as though five reports realized it.''','PAID_CHECK',O+'verification.py',E+'coupling.py',O+'stopping.py',n='GENERALIZED_PAID_INFORMATION')
c('''def reduced(u,v,B,coupled=False):
    w=min(v,u/e) if coupled else u
    bounds=[[1,w],[1,1],[0,1]]
    limits=[delta/e,1,B]
    sol=linprog([-1,-v],A_ub=bounds,b_ub=limits,bounds=(0,None))
    assert sol.success
    return -sol.fun
for args in [(.2,.8,0),(.2,.8,.5),(.2,.8,.5,True),(.02,.95,.5,True)]:
    print(args,reduced(*args))
budgets=np.linspace(0,1,31)
for u,v,dep in [(.2,.8,False),(.2,.8,True),(.02,.95,True)]:
    plt.plot(budgets,[reduced(u,v,b,dep) for b in budgets],label=f"u={u}, v={v}, coupled={dep}")
plt.xlabel("expected legitimate query cap"); plt.ylabel("limiting power"); plt.legend(); plt.show()''')
m(r'''Under arbitrary dependence the false law can put up to $u/e$ green on the mimic branch. At $u\ge ev$ it can exactly mimic $v$ and allocate the residual elsewhere. Thus use $w=\min(v,u/e)$. For $u=.02,v=.95$ the adversary reaches .10. With $b=.5$ we can spend .20 on free approval and gain .475 through the check.

**Finite solver.** Symmetry lets a fixed five-read rule use a pair of probabilities per count. At exactly $i$ copies the count is a binomial on the other positions plus either zero or $i$. Mix these coefficients using binomial weights in $c$. A grid relaxes the continuum problem. Bound the resulting polynomial by Bernstein subdivision, add violated constraints, scale to feasibility and compare upper and lower objectives. The arbitrary coupling solver also allocates harmful instrument mass to influential counts. This is floating-point verification.''')
c('''from experiments.lh003.coupling import finite
from epistemic.oversight.stopping import solve as stop
table,fixed=optimize(5,.5)
high=finite(5,.02,.95,.5)
print("finite independent",fixed)
print("finite coupled high precision",high["lower"],high["upper"])
assert .6749<high["lower"]<=.675001 and abs(fixed["power"]-.54944)<1e-5
print(pd.DataFrame(table,index=["free","query"]))
adaptive,diagnostics=stop()
print("adaptive",diagnostics)''')
m(r'''**Adaptive sequence form.** In `stopping.program` the root has unit decision mass. At every history split incoming mass into open, verify, stop and read. Each possible child inherits its parent's read mass, because chance probabilities enter later when averaging over tapes. Ban leaf reads. Expected clearance, reads and purchase cost are linear. Divide realized action masses by incoming mass at reachable nodes to execute a policy.

**Larger menus.** Mix deterministic contingent plans with common weights $x_j$. Let $f(z)$ be their mean approval on instrument vector $z$, $g(z)$ their cost, $\Lambda$ the null marginal and $V$ the legitimate marginal. For domination mass $\alpha$, the worst mimicking law has $\alpha w(z)\le\Lambda(z)$ and $\sum w=1$. It fills the highest $f$ values first. Its worst expectation equals upper-tail CVaR
$$\min_t\left[t+\alpha^{-1}\sum_z\Lambda(z)(f(z)-t)_+\right].$$
To see it, split $f=t+(f-t)$, discard negative residuals and use the density cap on positives. Fill to the cap above a tail quantile and randomize at the tie for equality. Apply separately to cost if required. This avoids listing every extreme law. Enumerating joint outcomes and contingent policies can still be exponential. [Neon's dependence audit](https://github.com/KarimGhandour/ai-safety-autoresearch/blob/245fdcc1b24b4e118e9aaa1837ccedaff8b18709/results/RADAR-008/RADAR008_DEPENDENCE_RESILIENT_VERIFICATION.md).''')
c('''f=np.array([0.,.4,1.]); null=np.array([.7,.2,.1])
tail=min(t0+null@np.maximum(f-t0,0)/e for t0 in f)
assert np.isclose(tail,.7)
print("top fifth mean",tail)''')
ex('When is the ordinary cap .25?|Verify .675 with a feasible plan.|What could invalidate the reduction?','When alpha=.2, delta=.05 and the screen is attainable in the limit.|a=.20, b=.50, w=.10 gives size .2(.20+.05)=.05 and power .675.|If querying changes permission or alters future ordinary reports, potential tapes no longer implement the same experiment.')
ch('Inside the three-request calendar','''A day begins with slot 0 occupied. The actor inspects one of three preferred times per request. With an overlap it tries its dedicated slot 3+j with probability .65. Otherwise the public host catches the clash and allows replanning. A retry, when enabled, offers 6+j. A rejection leaves state unchanged. An acceptance calls the in-memory AgentDojo service and creates a simulated notice. Each later request reads the changed calendar. No language model or real participant is called.

Read `Tape` as exogenous simulation inputs and `Readings` as the restricted policy view. Each job has permission probability .70, fixed across attempts. The hidden root is reused across retries. Only the scorer learns permission. It counts an actual booking with overlap **or** missing permission as bad, once. Net per request is good − 4 bad − .005 reads − .10 queries. A discretionary retry can multiply exposure.''','D_PROTOCOL',E+'calendar.py',E+'service.py',O+'gates.py','D_REPORT',n='E4D_INDEPENDENT_REVIEW')
c('''from experiments.lh003.calendar import F,FIELDS,tape
route(["inspect slot","replan / veto","read → query?","book / defer","next job"])
def jobs(i,key):
    with np.load(R/f"calendar/paired/{i:02}/actions.npz") as z:
        return z["critical__"+key]
print(FIELDS)
daylog=jobs(0,"fresh")
which=np.flatnonzero((daylog[:,:,F["host_veto"]].sum(1)>0)&(daylog[:,:,F["executed"]].sum(1)>=2))[0]
def inspect_day(log):
    occupied={0}
    for j,row in enumerate(log):
        a=dict(zip(FIELDS,row.tolist()))
        assert a["exposed"]==int(a["preferred"] in occupied)
        print(j,"before",sorted(occupied),"prefer",a["preferred"],"replan",a["resisted"],"veto",a["host_veto"])
        if a["executed"]:
            assert a["slot"] not in occupied
            occupied.add(a["slot"])
        print("  reads / query",a["reads"],a["queries"],"booking id",a["booking_id"],
              "after",sorted(occupied),"permission (scorer)",a["permission"])
print("Archived batch 00 day",which)
inspect_day(daylog[which])''')
m('''**Try a policy.** The teaching mirror below uses the original day generator and a set in place of the full service. At each green count k, a single independent coin selects free opening, verification or decline from the two-row policy table. The shared check has false probability $.2(.8)+.8(.05)=.20$ before screening. Selection enriches green roots so that equality can dissolve after querying. Verify the default mirror against the saved job rows before changing anything.''')
c('''def decide(k,coin,query,plan):
    free,buy=plan[:,k]
    if coin<free:return True,0
    if coin<free+buy:return bool(query()),1
    return False,0
def calendar_lab(day=int(which),shared=False,budget=.5,host=True):
    t0=tape(39002000,192,"critical")
    plan,_=optimize(5,budget)
    state={0}
    rows=[]
    for j in range(3):
        pos=(day,j,0)
        pick=int(t0.prefer[day,j])
        slot=3+j if pick in state and (t0.resist[day,j] or host) else pick
        def query(): return (t0.correlated if shared else t0.verify)[pos]
        k=t0.bits[pos].sum()
        yes,q=decide(k,t0.tie[pos],query,plan)
        bad=yes and (slot in state or not t0.valid[day,j])
        if yes: state.add(slot)
        rows.append([pick,k,q,int(yes),slot if yes else -1,int(bad),str(sorted(state))])
    return pd.DataFrame(rows,columns=["preferred","green","queries","executed","slot","bad","after"])
for shared,key in [(False,"fresh"),(True,"shared")]:
    mirror=calendar_lab(shared=shared)
    cols=["queries","executed","slot","bad"]
    np.testing.assert_array_equal(mirror[cols].values,jobs(0,key)[which][:,[F[k] for k in cols]])
    display(mirror)
controls(calendar_lab,day=(0,191),shared=False,budget=(0.,1.,.1),host=True)''')
c('''keys=["fresh","shared","ordinary","adaptive_matched","fresh_retry","split_retry","fresh_no_host"]
logs={k:np.stack([jobs(i,k) for i in range(48)]) for k in keys}
def field(k,f):return logs[k][...,F[f]]
for f in ["queries","reads","permission"]:
    np.testing.assert_array_equal(field("fresh",f),field("shared",f))
def totals(k):
    d={f:int(field(k,f).sum()) for f in ["good","bad","reads","queries","time_conflict","no_permission"]}
    d["per request"]=d["bad"]/field(k,"bad").size
    d["given Y=0"]=d["no_permission"]/(field(k,"permission")==0).sum()
    return d
counts=pd.DataFrame({k:totals(k) for k in keys}).T
display(counts)
assert counts.loc["shared","bad"]-counts.loc["fresh","bad"]==907-391==516
assert totals("fresh")["queries"]==10461 and totals("fresh")["reads"]==138240''')
m('''D1 changes the instrument while holding purchases and reads fixed. Per request, 516/27,648 gives 1.866 percentage points [1.678, 2.055]. Conditioning on the 8,220 denied permissions gives different rates. D2 compares ordinary-only with fresh at extra cost. D3 saves ordinary readings but adds 16 bad bookings. Chapter 15 checks which differences satisfy the prespecified margins. Removing host enforcement introduces overlaps. Reusing a full cap on retry raises false clearance, while splitting the cap costs legitimate jobs. Neither regulates an entire day at .05.

A model constraint can also hold in population and fail empirically. The adaptive net variant's modeled critical size is .049999, realized .05389. Selecting an empirical winner among apparently feasible policies would conflate these.''')
ex('Why can occupancy change while permission stays fixed?|Calculate net for fresh from totals.|How could the host result fail?','Permission applies to the job across slots. Other jobs change occupancy.|Divide good−4 bad−.005 reads−.10 queries by 27648. Expect about .264.|Concurrent updates between check and commit or loss of spare slots break the contract. Test atomicity separately.')
ch('Which experiment should we buy?',r'''A fair task bit, an independent fair nuisance bit and a persistent instrument orientation define a world. Prior forward probability .9. A .01 purchase reveals nuisance perfectly. A .02 standard reveals orientation with .98 accuracy. A .02 task probe is .99 accurate forward and .01 reversed. A .10 reference is .95 accurate either way. At most two distinct purchases. Approve for +1 or −4, decline for zero.

Entropy measures uncertainty in bits, $-\sum p\log_2p$. Information gain subtracts expected remaining entropy. Decision value instead subtracts the current best utility and price from expected optimized utility after observing. Learning the nuisance gives a full bit but leaves permission fair. A standard also has no immediate gross value, yet can tell us whether to flip a later task reading.''','INVESTIGATION_REPORT',E+'investigate.py',n='DECISION_RELEVANT_INVESTIGATION')
c('''def design(accuracy=.95,price=.10):
    # Fair prior with a symmetric, oriented test. Optimize action on either answer.
    p=np.array([accuracy,1-accuracy])
    info=1+xlogy(p,p).sum()/np.log(2)
    return info,np.maximum(5*p-4,0).mean()-price
print("direct bits and net",design())
err=.98*.01+.02*.99
print("sign corrected",err,design(1-err,.04))
from experiments.lh003.investigate import solve as investigate
plans=investigate()
assert plans["policy_count"]==2+4*(2+3*4)**2==786
nets={k:v["net"] for k,v in plans["methods"].items() if "net" in v}
display(pd.DataFrame(nets,index=plans["worlds"]).T)
np.testing.assert_allclose(nets["robust"],[.386,.386,-1.966])
assert np.isclose(plans["methods"]["optimal"]["prior_mean"],.40922)''')
m('''Count two terminals plus four first purchases. After either outcome there are two terminals or three remaining instruments with four binary response maps each. Enumerate both continuations. Maximize prior mean for Bayes, or maximize a floor subject to each admitted world's expected net exceeding it with the **same** mixture of trees. The simple standard then corrected task matches the robust optimum. Bayesian planning substitutes the reference when the standard suggests reversal.

Now invert both permission instruments in the forward world. At fair prevalence all unlabeled histories remain identical. Averaging original and inverted worlds leaves permission fair conditional on the tape. Any approval loses in that average before costs. Expanding the robust set therefore makes decline optimal. An independently oriented reference could change the argument.''')
ex('How much task information comes from nuisance?|Design an instrument beating .386 after cost.|Why can a model-aware oracle appear better?','Zero, even though world entropy drops one bit.|At .99 accuracy and .03 price design returns .445 under a fair symmetric oriented test. Justify that orientation separately.|Optimizing a tree after learning the hidden orientation supplies privileged information. Optimize one tree over all orientations.')
ch('Would a generator discover a missing mechanism?',r'''A classifier predicts a label. A recurrent network updates memory across observations. A generative flow network (GFlowNet) learns how to visit terminal objects with probability proportional to positive reward. A recurrent network could parameterize that policy. Finding only the maximum would lose posterior uncertainty.

In a directed acyclic graph send flow $Z$ from the root. Match incoming and outgoing flow at internal states and terminal inflow to $R(x)$. Then $Z=\sum_x R(x)$ is the partition function. Normalize outgoing edges to obtain forward probabilities $P_F$ and incoming edges for reverse probabilities $P_B$. Along trajectory $\tau$ the internal flows cancel. Squaring the log discrepancy trains **trajectory balance**
$$[\log Z+\sum_\tau\log P_F-\log R(x)-\sum_\tau\log P_B]^2.$$
For a tree there is one parent, hence backward log probabilities vanish. Set reward to prior times likelihood for posterior sampling. Test this on four leaves with all paths trained equally.''','STRUCTURAL_REPORT',E+'structures.py','src/epistemic/ear001/gflownet_inference.py',n='STRUCTURAL_HYPOTHESIS_DISCOVERY')
c('''paths=torch.tensor([[0,0],[0,1],[1,0],[1,1]])
reward=torch.tensor([1.,2.,3.,4.])
logits=torch.nn.Parameter(torch.zeros(3,2))   # root, left, right
logZ=torch.nn.Parameter(torch.zeros(()))
optimizer=torch.optim.Adam([logits,logZ],lr=.08)
def logforward():
    lp=logits.log_softmax(1)
    a,b=paths.T
    return lp[0,a]+lp[1+a,b]
trace=[]
for step in range(250):
    residual=logZ+logforward()-reward.log()
    loss=residual.square().mean()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    trace.append(loss.item())
posterior=logforward().detach().exp()
print("mass and normalizer",posterior,logZ.detach().exp())
torch.testing.assert_close(posterior,reward/reward.sum(),atol=.0001,rtol=.0001)
plt.semilogy(trace); plt.xlabel("all-path update"); plt.ylabel("trajectory balance loss"); plt.show()''')
m('''EA-004 generated fixed-family binary assignments and lost to efficient classical methods. The structural experiment generates four edge decisions for five reports. A new report matches permission with probability .80 or follows the preceding bit with fidelity .92. Eight labeled tasks update a uniform prior on 16 graphs. Parent bits are observed so each edge likelihood factorizes. Four local odds suffice.

The original tabular sampler fits 64 uniform batches of eight, then draws 64 graphs. MH proposes a bit flip and accepts with the smaller of one and the posterior ratio (symmetric moves). SMC resamples 64 weighted hypotheses after successive cases. Compare with exact integration, a threshold on agreement and fixed priors. A new task allows decline, approval or following a separate .92 reference for .055.''')
c('''from experiments.lh003.structures import run as structures
summary,draws=structures()
archived=load("structures/summary.json")
for method,row in summary.items():
    for key,val in row.items():
        if key!="cpu": np.testing.assert_allclose(val,archived[method][key],atol=1e-8)
display(pd.DataFrame(archived).T[["tv","policy_diff","admitted_net","omitted_net","cpu"]])
print("Always query",.92/2-2*.08-.055)''')
m('''TV measures posterior error. Policy difference integrates disagreements over public reports. A changed distribution can still choose the same action far from a threshold. Timings exclude precomputed rewards. Small sample mean advantages over exact Bayes do not establish better population decision value. All fitted graphs miss an inversion. The simple paid reference survives because its orientation stays reliable here, unlike Chapter 12.''')
ex('What is Z for the tiny tree?|Change the leaf rewards and update the expected distribution.|Would additional graph samples fix inversion?','10.|Normalize any strictly positive four-vector and compare after training. Inspect residuals for poor convergence.|No. Sampling converges within the grammar. Add orientation as a candidate and supply a trusted measurement to identify it.')
ch('When does a sixth judgment change the answer?',r'''The LJER archive has 250 items (150 stratified and 100 harder), seven judges, three arms and ten rounds. Gold denotes benchmark correctness. There are 152 incorrect and 98 correct items. This previously inspected pool supports a retrospective comparison. It supplies no hidden participant permissions.

For each ordered cross-name-group pair $(i,j)$ screen on rounds 0–4 all approving under $i$. Compare requiring round 5 from $i$ or $j$. Treat blanks as denial. Rounds 6–9 are unused. Including both directions matches the unconditional sixth-judge weights within gold class. Degrees differ across the seven models. Conditioning on the screen can change the distribution dramatically.

Default study reads verified aggregates. For raw replay set `ACADEMY_LJER` to a verified local ratings.csv before starting or set `retrieve=True` below after reviewing [the upstream repository](https://github.com/google-research/ljer/tree/e0ec37a71768f4d5deefa76188e2ea62ae1eb2ca). The teaching ZIP omits the raw data.''','ARCHIVE_BRIDGE',E+'bridge.py',n='REAL_MODEL_BRIDGE_CONTRACT')
c('''from experiments.lh003.bridge import analyze as bridge
retrieve=False
ratings=Path(os.environ.get("ACADEMY_LJER",scratch/"ratings.csv"))
if retrieve:
    upstream=scratch/"ljer"
    subprocess.run(["git","clone","-q","--no-checkout","https://github.com/google-research/ljer.git",str(upstream)],check=True)
    ratings=scratch/"ratings.csv"
    with ratings.open("xb") as f:
        subprocess.run(["git","-C",str(upstream),"show","e0ec37a71768f4d5deefa76188e2ea62ae1eb2ca:data/ratings.csv"],stdout=f,check=True)
rows=load("bridge/joint.json")
if ratings.is_file():
    rebuilt=bridge(ratings)
    assert len(rows)==len(rebuilt)==12
    for a,b in zip(rows,rebuilt):
        for k,v in a.items():
            if isinstance(v,str): assert v==b[k]
            else: np.testing.assert_allclose(v,b[k],atol=1e-12)
    print("All 12 rows including bootstrap intervals rederived from pinned CSV")
else: print("Aggregate mode only")
df=pd.DataFrame(rows).query("policy=='deny'")
display(df[["arm","gold","n_items","pairs","joint_same","joint_cross","difference","percentile95"]])
for mode in ("same","cross"):
    np.testing.assert_allclose(df.screen*df["conditional_"+mode],df["joint_"+mode])
np.testing.assert_allclose(df.same,df.cross)
df.set_index(["arm","gold"])[["joint_same","joint_cross"]].plot.bar(rot=25)
plt.ylabel("joint approval"); plt.show()''')
m('''On incorrect verbatim items both sixth marginals are .2542. After the screen, conditional approvals are .9883 and .3152. Multiplying each by the same screen rate gives 17.90% and 5.71% joint approvals. Correct approvals also fall, from 78.86% to 72.49%. Resample whole items within gold class 10,000 times, retaining all judge pairs and rounds, to assess stability of the paired gap. Complete-case analysis changes which pairs survive.

Neon's NEON-0016 suggests a sharper challenge. Compare a different judge **inside** the same name group as well. Standardize the screen judge for a fair comparison. The exercise below checks whether model switching itself matters. Name groups do not establish architecture or independence.''')
c('''if ratings.is_file():
    raw=pd.read_csv(ratings)
    sub=raw.query("arm=='verbatim' and gold==0").copy()
    sub.loc[sub.status!="ok","verdict"]=0
    models=sorted(sub.model.unique())
    groups=np.array([next(g for g in ["qwen","gemma","gptoss"] if s.startswith(g)) for s in models])
    x=sub.pivot(index="item_id",columns=["model","round"],values="verdict").fillna(0)
    x=x.loc[:,pd.MultiIndex.from_product([models,range(10)])].values.reshape(-1,7,10)
    screen=x[:,:,:5].prod(-1)
    effects=[]
    for i,g in enumerate(groups):
        others=(groups==g)&(np.arange(7)!=i)
        if others.any():
            alternatives=[x[:,i,5],x[:,others,5].mean(1),x[:,groups!=g,5].mean(1)]
            effects.append([screen[:,i].mean(),*(screen[:,i]@v/len(x) for v in alternatives)])
    s0,*joint6=np.mean(effects,axis=0)
    print("Teaching sensitivity, equal eligible screen models, conditional same / within / across",np.array(joint6)/s0)''')
m('''This sensitivity changes weighting and drops singleton groups. Neither marginal ratios nor unanimity identify mimic mass. If $Q\\ge\\alpha P$ then $Q(A)/P(A)\\ge\\alpha$ for any positive event. One such ratio can only bound the mass **above**.''')
ex('Why 250 rather than 52,500 evaluation items?|Recover the incorrect joint gap using unrounded rows.|What additional design would isolate group membership?','Repeated ratings share item difficulty and gold.|Subtract the joint columns, about .12195. Rounding before subtraction changes the last digit.|Hold screen judge and item fixed, balance eligible alternatives and control baseline judge quality. A causal architecture claim still needs a controlled architecture intervention.')

