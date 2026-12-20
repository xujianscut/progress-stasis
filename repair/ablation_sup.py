"""Supervision versus swap (Online Resource 1): four objectives, five seeds. Scale- and sign-free metrics: |corr|, margin between
the q05 and q95 quantiles of z_a, leakage under z_c resampling, and probe recovery."""
import json, numpy as np, torch, importlib.util
s=importlib.util.spec_from_file_location("ab","ablation_sweep.py"); ab=importlib.util.module_from_spec(s); s.loader.exec_module(ab)
DEV=ab.DEV
@torch.no_grad()
def ev(m):
    x,a,_,_,_=ab.sample_batch(512,55555); za,zc=m.encode(x); z=za.squeeze(1)
    c=float(np.corrcoef(z.cpu().numpy(),a.cpu().numpy())[0,1]); sg=1.0 if c>=0 else -1.0
    lo,hi=torch.quantile(z,0.05),torch.quantile(z,0.95)
    if sg<0: lo,hi=hi,lo
    gap=(ab.color_proxy(m.decode(torch.full_like(za,float(hi)),zc)).mean()-ab.color_proxy(m.decode(torch.full_like(za,float(lo)),zc)).mean()).item()
    leak=ab.color_proxy(m.decode(za,zc[torch.randperm(512,device=DEV)])).sub(ab.color_proxy(m.decode(za,zc))).abs().mean().item()
    recs=[]
    for sd in range(8):
        T=10; pos=torch.full((T,),32.,device=DEV); bg=torch.full((T,),0.4,device=DEV); w=torch.full((T,),14.,device=DEV)
        at=torch.linspace(0.05,0.95,T,device=DEV).clone(); dip=3+(sd%4); at[dip]=0.15
        seq=ab.render(at,pos,bg,w,seed=700+sd); zz,zc2=m.encode(seq); zz=zz.squeeze(1).cpu().numpy()
        zm=sg*ab.pava(sg*zz)
        cr=ab.color_proxy(m.decode(torch.tensor(zz,device=DEV).unsqueeze(1).float(),zc2)).cpu().numpy()
        cm=ab.color_proxy(m.decode(torch.tensor(zm,device=DEV).unsqueeze(1).float(),zc2)).cpu().numpy()
        env=(cm[dip-1]+cm[dip+1])/2; recs.append(float(np.clip((cm[dip]-cr[dip])/(env-cr[dip]+1e-9),0,1.5)))
    return {"abs_corr":abs(c),"gap":gap,"leak":leak,"recovery":float(np.mean(recs))}
res={}
for name,(lw,ls) in {"swap+sup (full)":(1.0,0.5),"sup only (no swap)":(0.0,0.5),"swap only (no sup)":(1.0,0.0),"neither":(0.0,0.0)}.items():
    res[name]=[]
    for sd in range(5):
        torch.manual_seed(100*sd+7); m=ab.train(lam_swap=lw,lam_sup=ls,iters=6000); r=ev(m); r["seed"]=sd; res[name].append(r)
        print(name,sd,{k:round(v,3) for k,v in r.items()},flush=True)
        json.dump(res,open("results/ablation_sup.json","w"),indent=1)
print("ALLDONE")
