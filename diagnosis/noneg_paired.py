"""Wan2.2 with the default against an empty negative prompt, paired over prompts (seed 1, T = 8)."""
import numpy as np, sys
from scipy import stats
sys.argv=["x","feats"]
exec(open("analyze_chrono.py").read().split("def boot")[0])
def load(g):
    z=np.load(f"feats/{g}.npz",allow_pickle=True); m=z["seed"]==1
    keys=[pid_of(k) for k in z["key"][m]]
    return dict(zip(keys, range(len(keys)))), z["a_b32"][m][:, ::2], z["a_l14"][m][:, ::2]
ia,Ab,Al=load("Wan22"); ib,Bb,Bl=load("Wan22_noneg")
common=sorted(set(ia)&set(ib)); print("pairs",len(common))
for nm,A,B in [("b32",Ab,Bb),("l14",Al,Bl)]:
    sa=clip_stats(A[[ia[k] for k in common]]); sb=clip_stats(B[[ib[k] for k in common]])
    d=sb["rho"]-sa["rho"]; w=stats.wilcoxon(sb["rho"],sa["rho"])
    print(nm,"rho def %.3f noneg %.3f diff %+.3f [%+.3f,%+.3f] wilcoxon p=%.2g"%(sa["rho"].mean(),sb["rho"].mean(),d.mean(),*np.percentile([d[np.random.default_rng(i).integers(0,len(d),len(d))].mean() for i in range(4000)],[2.5,97.5]),w.pvalue),
      "S* %.0f%% -> %.0f%%"%(100*sa["Sstar"].mean(),100*sb["Sstar"].mean()),
      "R %.3f->%.3f p=%.2g"%(sa["R"].mean(),sb["R"].mean(),stats.wilcoxon(sb["R"],sa["R"]).pvalue),
      "corr per-clip rho %.2f"%np.corrcoef(sa["rho"],sb["rho"])[0,1])
