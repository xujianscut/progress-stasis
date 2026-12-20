"""Baselines and the no-swap ablation in the controlled renderer (Sect. 7.2): unconstrained decoding, temporal smoothing,
cumulative clamp and isotonic projection through the same autoencoder, and isotonic projection without the swap term, over several
autoencoder seeds. Usage: python baselines_ablation.py [--seeds 0,1,...] [--out results/baselines_ablation.json]
"""
import json, argparse, numpy as np, torch
from ablation_sweep import DEV, color_proxy as probe, pava, render, sample_batch, train

def clamp(y): return np.maximum.accumulate(y)
def smooth(y,w=3): return np.convolve(np.pad(y,w//2,mode="edge"),np.ones(w)/w,mode="valid")

@torch.no_grad()
def margin(m):
    """Probe range when z_a goes from its q05 to its q95 (z_c fixed), and the probe change when z_c is resampled."""
    x=sample_batch(512,55555)[0]; za,zc=m.encode(x); lo,hi=torch.quantile(za,0.05),torch.quantile(za,0.95); o=torch.ones_like(za)
    rng=(probe(m.decode(hi*o,zc))-probe(m.decode(lo*o,zc))).mean().item()
    leak=(probe(m.decode(za,zc))-probe(m.decode(za,zc[torch.randperm(512,device=DEV)]))).abs().mean().item()
    return rng,leak

@torch.no_grad()
def run(m,seeds=range(8)):
    T=10; res={k:[] for k in ["unconstrained","smoothing","clamp","isotonic"]}
    for sd in seeds:
        pos=torch.full((T,),32.,device=DEV); bg=torch.full((T,),0.4,device=DEV); wd=torch.full((T,),14.,device=DEV)
        a=torch.linspace(0.05,0.95,T,device=DEV).clone(); dip=3+(sd%4); clean=float(a[dip]); a[dip]=0.15
        seq=render(a,pos,bg,wd,seed=700+sd); za,zc=m.encode(seq); zan=za.squeeze(1).cpu().numpy()
        b=a.clone(); b[dip]=clean; true=probe(m.decode(*m.encode(render(b,pos,bg,wd,seed=700+sd)))).cpu().numpy()
        cr=probe(m.decode(za,zc)).cpu().numpy()
        for name,zz in [("unconstrained",zan),("smoothing",smooth(zan)),("clamp",clamp(zan)),("isotonic",pava(zan))]:
            cm=probe(m.decode(torch.tensor(np.array(zz),device=DEV).unsqueeze(1).float(),zc)).cpu().numpy()
            env=(cm[dip-1]+cm[dip+1])/2; other=[t for t in range(T) if t!=dip]
            res[name].append((float(np.mean(np.diff(cm)<-0.005)),                         # violation rate of the probe
                float(np.clip((cm[dip]-cr[dip])/(env-cr[dip]+1e-9),0,1.5)),              # recovery toward the repaired neighbors
                float((cm[dip]-cr[dip])/(true[dip]-cr[dip]+1e-9)),                       # recovery toward the true frame
                float(np.mean(np.abs(cm[other]-cr[other])))))                            # probe change of the other frames
    return {k:np.mean(np.array(v),0).tolist() for k,v in res.items()}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--seeds",default="0,1,2,3,4,5,6,7"); ap.add_argument("--out",default="results/baselines_ablation.json"); A=ap.parse_args(); out={}
    for s in map(int,A.seeds.split(",")):
        for tag,lam in [("swap",1.0),("no_swap",0.0)]:
            torch.manual_seed(s); m=train(lam_swap=lam,iters=6000).eval(); r,l=margin(m)
            R=run(m); out[f"{tag}_{s}"]=dict(margin=r,defect=l,methods=R); print(f"AE seed {s} {tag:<7} margin {r:.3f} defect {l:.3f}",flush=True)
            for k,(V,e,t,o) in R.items(): print(f"    {k:<13} V {V:.3f}  recovery {e:.2f} (neighbors) {t:+.2f} (true frame)  other frames {o:.4f}",flush=True)
            json.dump(out,open(A.out,"w"),indent=1)
if __name__=="__main__": main()
