"""Executable counterexamples to unqualified arithmetic-to-belief transfer."""
import json
from pathlib import Path
import numpy as np
def direct_sum_all(A,B):
    C=np.zeros(tuple(a+b for a,b in zip(A.shape,B.shape)),dtype=int)
    C[tuple(slice(0,a) for a in A.shape)]=A
    C[tuple(slice(a,a+b) for a,b in zip(A.shape,B.shape))]=B
    return C
def logcut(A):
    return sum(np.log2(np.linalg.matrix_rank(A.reshape(np.prod(A.shape[:k]),-1))) for k in (1,2))
def main():
    q=4
    A=np.eye(q,dtype=int)[:,:,None];B=np.eye(q,dtype=int)[None,:,:]
    sa,sb,ss=logcut(A),logcut(B),logcut(direct_sum_all(A,B))
    assert sa==sb==2 and ss==2*np.log2(q+1)
    assert ss>max(sa,sb)+2
    exact=(2**53+1)-2**53;rounded=float(2**53+1)-float(2**53)
    assert exact==1 and rounded==0
    primes=(3,5);modular=[exact%p for p in primes]; alias=[15%p for p in primes]
    assert modular==[1,1] and alias==[0,0]
    # The same copy support has different mutual information if its state
    # frequencies are biased. This information is not the structural q=2 price.
    p=.01;biased=-(p*np.log2(p)+(1-p)*np.log2(1-p))
    out=dict(shared_label_q=q,integrated_cut_log_ranks=[sa,sb,ss],geometry_width_full_site_set=2,
             exact_residual=exact,binary64_residual=rounded,residues_3_5=modular,
             residual_15_residues_3_5=alias,binary_support_price_one_unit=1,biased_bit_mutual_information=biased)
    Path("results/arithmetic-audit.json").write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
