"""Power of progress, the isotonic residual and the violation rate at 5% false positives for drifts of several sizes."""
import numpy as np
from sklearn.isotonic import IsotonicRegression
rng=np.random.default_rng(1); T=8; N=20000; t=np.arange(T)
def stats_(x):
    rho=np.array([np.corrcoef(t,a)[0,1] for a in x])
    ir=IsotonicRegression(); iso=np.array([ir.fit_transform(t,a) for a in x])
    r=np.linalg.norm(x-iso,axis=1)/np.linalg.norm(x-x.mean(1,keepdims=True),axis=1)
    span=np.ptp(x,1); vb=(np.diff(x,axis=1)< -0.01*span[:,None]).mean(1)
    return rho,r,vb
def ar(phi,N):
    e=rng.normal(size=(N,T)); x=e.copy()
    for i in range(1,T): x[:,i]=phi*x[:,i-1]+np.sqrt(1-phi**2)*e[:,i]
    return x
n_rho,n_r,n_v=stats_(rng.normal(size=(N,T)))
q=dict(rho=np.quantile(n_rho,.95),r=np.quantile(n_r,.05),v=np.quantile(n_v,.05))
print("null mean+-sd: r %.3f+-%.3f  Vbar %.3f+-%.3f ; thresholds"%(n_r.mean(),n_r.std(),n_v.mean(),n_v.std()),q)
print("FPR check Vbar <= q (discrete):",(n_v<=q["v"]).mean(),(n_v<q["v"]).mean())
for drift,s in [(0.10,0.02),(0.10,0.01),(0.03,0.01)]:
    x=s*rng.normal(size=(N,T))+np.linspace(0,drift,T)
    rho,r,v=stats_(x)
    print(f"drift {drift} sd {s}: power at 5% FPR  rho {(rho>q['rho']).mean():.2f}  r {(r<q['r']).mean():.2f}  Vbar {(v<q['v']).mean():.2f}; r z={(n_r.mean()-r.mean())/n_r.std():.1f} Vbar z={(n_v.mean()-v.mean())/n_v.std():.1f}")
