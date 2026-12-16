import csv,time,tracemalloc
import numpy as np
from core import Design,query
from run import genmodel,sample
rows=[]
for K in (2,3,5):
 for T in (8,32,128,256):
  for S in (2,4,6):
   D=Design(S);m=genmodel(D,K,'correlated')
   _,u,y=sample(np.random.default_rng(3100+K*300+T+S),D,m,48,T,.35)
   ts=[]
   for _ in range(3):
    t=time.perf_counter(); query(m,D,u,y,K-1,min(T,8));ts.append(time.perf_counter()-t)
   tracemalloc.start();query(m,D,u,y,K-1,min(T,8));_,pk=tracemalloc.get_traced_memory();tracemalloc.stop()
   rows.append(dict(K=K,T=T,channels=S,trajectories=len(u),full_sensor_symbols=2**S,partial_patterns=3**S,
                    latent_treewidth=1,conceptual_message_bytes=8*K,emission_parameters=K*(2**S-1),
                    peak_traced_query_bytes=pk,compat_table_bytes=D.compat.nbytes,median_seconds=np.median(ts)))
with open('results/scaling.csv','w') as f:
 w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
