"""Null behaviour of candidate statistics (T=8 readout samples, 20k draws): progress rho, isotonic residual r,
range stasis S_tau (tau=.05), trend-detection stasis S_t (|t|<t_.975,T-2), per-clip normalized violation V."""
import numpy as np
from scipy import stats
rng=np.random.default_rng(0); T=8; N=20000; t=np.arange(T); tc=stats.t.ppf(0.975,T-2)
def pava(y):
    b=[[v,1.0] for v in y]; k=0
    while k<len(b)-1:
        if b[k][0]<=b[k+1][0]+1e-12: k+=1
        else:
            v=(b[k][0]*b[k][1]+b[k+1][0]*b[k+1][1])/(b[k][1]+b[k+1][1]); b[k]=[v,b[k][1]+b[k+1][1]]; del b[k+1]; k=max(0,k-1)
    return np.concatenate([[v]*int(w) for v,w in b])
def stat(A):
    rho=np.array([np.corrcoef(t,a)[0,1] for a in A])
    r=np.array([np.linalg.norm(a-pava(a))/np.linalg.norm(a-a.mean()) for a in A])
    R=A.max(1)-A.min(1)
    res=[stats.linregress(t,a) for a in A]; tt=np.array([x.slope/x.stderr for x in res])
    An=(A-A.min(1,keepdims=True))/(R[:,None]+1e-12); V=(np.diff(An,axis=1)<-0.01).mean(1)
    return rho,r,R,tt,V
cases={"pure noise (s.d. 1)":rng.normal(0,1,(N,T)),
       "static + noise (s.d. 0.02)":rng.normal(0,0.02,(N,T)),
       "static + noise (s.d. 0.01)":rng.normal(0,0.01,(N,T)),
       "drift 0.10 + noise (s.d. 0.02)":np.linspace(0,0.10,T)+rng.normal(0,0.02,(N,T)),
       "drift 0.10 + noise (s.d. 0.01)":np.linspace(0,0.10,T)+rng.normal(0,0.01,(N,T)),
       "drift 0.03 + noise (s.d. 0.01)":np.linspace(0,0.03,T)+rng.normal(0,0.01,(N,T))}
for k,A in cases.items():
    rho,r,R,tt,V=stat(A)
    print(f"{k:<32} rho={rho.mean():+.2f}+-{rho.std():.2f}  r={r.mean():.2f}+-{r.std():.2f}  S_tau={100*(R<.05).mean():.0f}%  S_t={100*(np.abs(tt)<tc).mean():.0f}%  V={V.mean():.2f}")
print("t_crit",round(tc,3))
