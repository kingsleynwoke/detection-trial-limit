"""The limit on a second experiment (Rummel et al. 1974, NASA CR-2369) and on a later inspection by another laboratory
(Anderson et al. 1973, NASA CR-128946). Data: data/cracks_1974.csv (hits of three operators, three sequences) and
data/second_laboratory.csv (one later inspection of 266 of the cracks). Both are typed from the scans; see data/README.md."""
import json,pathlib,numpy as np,pandas as pd
from scipy.stats import beta
H=pathlib.Path(__file__).resolve().parent; A=pd.read_csv(H/'data/cracks_1974.csv'); L=pd.read_csv(H/'data/second_laboratory.csv')
qU=lambda x,n:1. if x>=n else float(beta.ppf(.95,x+1,n-x)); R={'sequences':[],'fourth':[],'split':{}}
for s in (1,2,3):
    d=A[A.sequence==s]
    for m in 'PUEX':
        k=d[[m+'1',m+'2',m+'3']].to_numpy(); n=len(k); q=1-k.mean(); x=int((k.sum(1)==0).sum())
        R['sequences'].append(dict(sequence=s,method=m,n=n,once=q,expected=n*q**3,all3=x,independent=q**-3,justified=1/qU(x,n)))
d=A[A.sequence==2].merge(L,on='crack',validate='1:1'); assert len(d)==266
pan=np.unique(d.panel,return_inverse=True)[1]; rng=np.random.default_rng(2026); N=4000
for m in 'PUE':
    k=d[[m+'1',m+'2',m+'3']].to_numpy(); q=1-k.mean(); a=k.sum(1)==0; b=d[m].to_numpy()==0; n=len(d); y=int((a&b).sum())
    R['fourth'].append(dict(method=m,n=n,once=q,second_lab_missed=int(b.sum()),all3=int(a.sum()),all4=y,realised=n/y,independent=1/(q**3*b.mean()),justified=1/qU(int(a.sum()),n)))
    # trial on a random half of the panels, later inspection on the other half
    c=np.zeros((N,4))
    for i in range(N):
        t=(rng.permutation(pan.max()+1)<(pan.max()+1)//2)[pan]; nt=t.sum(); z=(a&b)[~t].mean()
        c[i]=(z,qU(int(a[t].sum()),nt),(1-k[t].mean())**3,(1-k[t].mean())**3*b[t].mean())
    R['split'][m]=dict(above_trial_limit=float((c[:,0]>c[:,1]).mean()),above_independent_three=float((c[:,0]>c[:,2]).mean()),above_independent_four=float((c[:,0]>c[:,3]).mean()),median_share_other_half=float(np.median(c[:,0])),median_limit=float(np.median(c[:,1])))
json.dump(R,open(H/'second_experiment.json','w'),indent=1)
for g in ('sequences','fourth'):
    for r in R[g]: print({k:round(v,4) if isinstance(v,float) else v for k,v in r.items()})
print(R['split'])
