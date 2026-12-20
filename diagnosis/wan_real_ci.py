"""Prompt-paired differences between each 2025 model and the reference footage, with bootstrap intervals."""
import numpy as np, sys
sys.argv=["x","feats"]
exec(open("analyze_chrono.py").read().split("def boot")[0])
rng=np.random.default_rng(0)
def load(g,enc="a_b32"):
    z=np.load(f"feats/{g}.npz",allow_pickle=True); m=z["seed"]==1
    return {pid_of(k):a for k,a in zip(z["key"][m],z[enc][m][:, ::2])}
for enc in ["a_b32","a_l14"]:
    R=load("REAL",enc)
    for G_ in ["Wan22","HunyuanVideo15","Wan22_5B"]:
     W=load(G_,enc); ks=sorted(set(R)&set(W)); print(G_)
     sr=clip_stats(np.stack([R[k] for k in ks])); sw=clip_stats(np.stack([W[k] for k in ks]))
     for q in ["rho","R"]:
        d=sw[q]-sr[q]; bs=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(4000)]
        print(enc,q,"gen-real %+.3f [%+.3f,%+.3f] rel %.0f%%"%(d.mean(),*np.percentile(bs,[2.5,97.5]),100*d.mean()/sr[q].mean()))
