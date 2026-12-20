"""Seeds 0-6 of the monotone dynamics and the progress floor -> results/ms_dyn.json (the figure uses results/ms_dyn_merged.json)."""
import json, numpy as np, torch, importlib.util, sys
def load(p,name):
    s=importlib.util.spec_from_file_location(name,p); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
md=load("monotone_dynamics.py","md"); pf=load("progress_floor.py","pf")
SEEDS=[0,1,2,3,4,5,6]; NOISE=[0.0,0.5,1.0]; res={"dyn":{},"floor":{}}
for sd in SEEDS:
    torch.manual_seed(100*sd); ae=md.AE().to(md.DEV)
    with torch.enable_grad(): md.train_ae(ae)
    ae.eval()
    # kappa proxy: probe spread under z_c resampling at fixed z_a, per component; margin m: probe response z_a 0->1
    with torch.no_grad():
        x,a,pos,bg,w0=md.sample_static(256,12345+sd); za,zc=ae.encode(x)
        P=md.probes(ae.decode(za,zc[torch.randperm(256,device=md.DEV)]))-md.probes(ae.decode(za,zc))
        kappa=P.abs().mean(0).cpu().numpy().tolist()
    for mono in [False,True]:
        tag="mono" if mono else "free"
        torch.manual_seed(100*sd+1); dyn=md.Dyn(monotone=mono).to(md.DEV)
        with torch.enable_grad(): md.train_dyn(dyn,ae)
        dyn.eval()
        for nz in NOISE:
            Z,fr,P=md.rollout(dyn,ae,64,16,777+sd,nz)
            d=P[:,1:]-P[:,:-1]; scale=(P.amax((0,1))-P.amin((0,1))).clamp(min=1e-6)
            vp=(d<-0.002).float().mean((0,1)).cpu().numpy().tolist()
            mag=((-d).clamp(min=0)/scale).mean((0,1)).cpu().numpy().tolist()   # mean normalized backward step
            vz=((Z[:,1:]-Z[:,:-1])<-1e-4).float().mean((0,1)).cpu().numpy().tolist()
            res["dyn"].setdefault(tag,{}).setdefault(str(nz),[]).append({"seed":sd,"probeV":vp,"backmag":mag,"latentV":vz,"kappa":kappa})
            print(sd,tag,nz,"probeV",np.round(vp,3),"backmag",np.round(mag,4),"latentV",np.round(vz,3),flush=True)
    # floor
    torch.manual_seed(100*sd); ae2=pf.AE().to(pf.DEV)
    with torch.enable_grad(): pf.train_ae(ae2)
    ae2.eval()
    for mode in ["free","mono","floor"]:
        torch.manual_seed(100*sd+1); dyn=pf.Dyn(mode=mode).to(pf.DEV)
        with torch.enable_grad(): pf.train_dyn(dyn,ae2)
        dyn.eval()
        for s in [1.0,0.1]:
            Z,P=pf.rollout(dyn,ae2,64,16,777+sd,0.3,s)
            V=((Z[:,1:]-Z[:,:-1])<-1e-4).float().mean().item(); prog=(Z[:,-1]-Z[:,0]).mean().item()
            static=((Z[:,-1]-Z[:,0]).abs().max(1).values<0.1).float().mean().item()
            res["floor"].setdefault(mode,{}).setdefault(str(s),[]).append({"seed":sd,"V":V,"prog":prog,"static":static})
            print(sd,"floor",mode,s,round(V,3),round(prog,3),round(static,3),flush=True)
    json.dump(res,open("results/ms_dyn.json","w"))
print("ALLDONE")
