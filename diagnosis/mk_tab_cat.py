"""Online Resource: per-category progress and S* (seed 1, B/32, T=8): real, mean of 2023-24 models, Wan2.2."""
import glob, os, numpy as np
from scipy import stats
CATS=["rusting","ice_melting","melting","fruit_rotting","plant_dying","candle_burning","ripening","water_freezing","building_construction"]
def cs(A):
    T=A.shape[1]; t=np.arange(T); tm=t-t.mean(); tc=stats.t.ppf(.975,T-2)
    b=(A-A.mean(1,keepdims=True))@tm/(tm@tm); r=A-A.mean(1,keepdims=True)-b[:,None]*tm
    se=np.sqrt((r**2).sum(1)/(T-2))/np.sqrt(tm@tm)
    rho=np.array([np.corrcoef(t,a)[0,1] if a.std()>0 else 0. for a in A]); return rho,(np.abs(b)<tc*se)
G={}
fs=[f for f in sorted(glob.glob("feats/*.npz")) if not os.path.basename(f).startswith(("Wan22_","Hunyuan"))]; assert len(fs)==18, len(fs)
for f in fs:
    g=os.path.basename(f)[:-4]; z=np.load(f); m=z["seed"]==1
    rho,st=cs(z["a_b32"][m][:,::2].astype(float)); G[g]=(z["cat"][m],rho,st)
old=[g for g in G if g not in("REAL","Wan22") and g!="OpenSoraPlan-V12"]
for c in CATS:
    def v(g):
        cat,rho,st=G[g]; k=cat==c; return rho[k].mean(), 100*st[k].mean(), k.sum()
    r=v("REAL"); w=v("Wan22"); o=np.array([v(g)[:2] for g in old]).mean(0)
    print(f"{c.replace('_',' ')} & {r[2]} & ${r[0]:+.2f}$ & ${r[1]:.0f}$ & ${o[0]:+.2f}$ & ${o[1]:.0f}$ & ${w[0]:+.2f}$ & ${w[1]:.0f}$\\\\")
