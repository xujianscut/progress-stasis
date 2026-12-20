"""Clamp against isotonic projection with 1, 2 and 4 injected reversals (Sect. 7.2 and Online Resource 1): violation rate, total
latent modification and change of the frames that were not violated, over several autoencoder seeds.
Usage: python multiviol.py [--seeds 0,1,...] [--out results/multiviol.json]
"""
import json, argparse, numpy as np, torch, lpips
from ablation_sweep import DEV, color_proxy as probe, pava, render, sample_batch, train

def clamp(y): return np.maximum.accumulate(y)

@torch.no_grad()
def margin(m):
    """Probe range when z_a goes from its q05 to its q95 (z_c fixed), and the probe change when z_c is resampled."""
    x=sample_batch(512,55555)[0]; za,zc=m.encode(x); lo,hi=torch.quantile(za,0.05),torch.quantile(za,0.95); o=torch.ones_like(za)
    rng=(probe(m.decode(hi*o,zc))-probe(m.decode(lo*o,zc))).mean().item()
    leak=(probe(m.decode(za,zc))-probe(m.decode(za,zc[torch.randperm(512,device=DEV)]))).abs().mean().item()
    return rng,leak

@torch.no_grad()
def run(m,lpf,nviol,seeds=range(8)):
    T=10; agg={"unconstrained":[],"clamp":[],"isotonic":[]}
    for sd in seeds:
        pos=torch.full((T,),32.,device=DEV); bg=torch.full((T,),0.4,device=DEV); wd=torch.full((T,),14.,device=DEV)
        clean=torch.linspace(0.05,0.95,T,device=DEV); a=clean.clone()
        rng=np.random.default_rng(sd); dips=rng.choice(range(1,T-1),size=nviol,replace=False)
        for d in dips: a[d]=max(0.05,float(a[d])-0.4)              # inject reversals
        seq=render(a,pos,bg,wd,seed=700+sd); za,zc=m.encode(seq); zan=za.squeeze(1).cpu().numpy()
        true=probe(m.decode(*m.encode(render(clean,pos,bg,wd,seed=700+sd)))).cpu().numpy()
        base=probe(m.decode(za,zc)).cpu().numpy()
        down=np.where(np.diff(zan)<-1e-3)[0]; viol_idx=set(down.tolist())|set((down+1).tolist())
        nonv=[t for t in range(T) if t not in viol_idx]
        for name,zz in [("unconstrained",zan),("clamp",clamp(zan)),("isotonic",pava(zan))]:
            img=m.decode(torch.tensor(np.array(zz),device=DEV).unsqueeze(1).float(),zc); cm=probe(img).cpu().numpy()
            agg[name].append((float(np.mean(np.diff(cm)<-0.005)),                                    # violation rate of the probe
                float((cm[dips]-base[dips]).sum()/((true[dips]-base[dips]).sum()+1e-9)),            # probe recovery
                float(np.linalg.norm(np.array(zz)-zan)),                                            # total latent modification
                float(np.mean(np.abs(np.array(zz)[nonv]-zan[nonv]))) if nonv else 0.0,              # latent change, non-violated frames
                float(np.mean(np.abs(cm[nonv]-base[nonv]))) if nonv else 0.0,                       # probe change, non-violated frames
                float(lpf(img*2-1,seq*2-1).mean())))
    return {k:np.mean(np.array(v),0).tolist() for k,v in agg.items()}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--seeds",default="0,1,2,3,4,5,6,7"); ap.add_argument("--out",default="results/multiviol.json"); A=ap.parse_args()
    lpf=lpips.LPIPS(net="alex").to(DEV); out={}
    for s in map(int,A.seeds.split(",")):
        torch.manual_seed(s); m=train(iters=6000).eval(); r,l=margin(m); out[s]=dict(margin=r,defect=l); print(f"AE seed {s}: margin {r:.3f} defect {l:.3f}",flush=True)
        for nv in [1,2,4]:
            out[s][nv]=run(m,lpf,nv)
            for k,(V,rec,tm,nvc,nvp,dp) in out[s][nv].items():
                print(f"  {nv} reversals {k:>13}  V {V:.3f}  recovery {rec:+.2f}  latent mod {tm:.3f}  non-violated: latent {nvc:.4f} probe {nvp:.4f}  LPIPS {dp:.3f}",flush=True)
        json.dump(out,open(A.out,"w"),indent=1)
if __name__=="__main__": main()
