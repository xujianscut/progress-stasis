"""Summarize the vision-language readout per group from vlm/*.json: state progress and first-vs-last scores in forward,
reversed and identical order."""
import json,glob,os,numpy as np,sys
fs=sorted(glob.glob('vlm/*.json')); assert fs
rng=np.random.default_rng(0); out={}
for f in fs:
    g=os.path.basename(f)[:-5]; d=json.load(open(f))
    r=[];pf=[];pr=[];ps=[]
    for k,v in d.items():
        s=np.array(v['state'],float)
        if s.std()<1e-9: r.append(0.0)
        else: r.append(np.corrcoef(np.arange(len(s)),s)[0,1])
        pf.append(v['prog']); pr.append(v['prog_reversed']); ps.append(v['prog_null_same'])
    r=np.array(r); bs=[rng.choice(r,len(r)).mean() for _ in range(2000)]
    out[g]=dict(n=len(r),rho=r.mean(),lo=np.percentile(bs,2.5),hi=np.percentile(bs,97.5),
        pfwd=np.mean(pf),prev=np.mean(pr),psame=np.mean(ps),fwd_gt_rev=np.mean(np.array(pf)>np.array(pr)))
    o=out[g]; print(f"{g:22s} n={o['n']:4d} state rho {o['rho']:+.2f} [{o['lo']:+.2f},{o['hi']:+.2f}]  pair fwd {o['pfwd']:.2f} rev {o['prev']:.2f} same {o['psame']:.2f}  fwd>rev {o['fwd_gt_rev']:.2f}")
json.dump(out,open('vlm_summary.json','w'),indent=1)
