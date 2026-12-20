"""Temporal dependence of the readouts: lag-1 autocorrelation of the detrended trajectories at T = 8 and T = 16, with the
values expected under AR(1) noise."""
import numpy as np, glob, os
rng=np.random.default_rng(0)
def lag1(A):
    T=A.shape[1]; t=np.arange(T)-(A.shape[1]-1)/2
    b=(A-A.mean(1,keepdims=True))@t/(t@t); r=A-A.mean(1,keepdims=True)-b[:,None]*t
    return (r[:,1:]*r[:,:-1]).sum(1)/np.maximum((r*r).sum(1),1e-12)
def sim(phi,T,N=40000):
    e=rng.normal(size=(N,T)); x=e.copy()
    for i in range(1,T): x[:,i]=phi*x[:,i-1]+np.sqrt(1-phi**2)*e[:,i]
    return lag1(x).mean()
for T in (8,16):
    print("T",T,"sim mean lag1 of residuals:",{p:round(sim(p,T),3) for p in (0,.2,.4,.6,.8)})
for f in sorted(glob.glob("feats/*.npz")):
    z=np.load(f,allow_pickle=True); A=z["a_b32"]
    print("%-28s T8 %+.3f  T16 %+.3f"%(os.path.basename(f)[:-4],lag1(A[:,::2]).mean(),lag1(A).mean()))
