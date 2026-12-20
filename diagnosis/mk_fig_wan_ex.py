"""Online Resource figure: seed-1 frames for the prompt of median Wan2.2 progress in three categories."""
import glob, sys, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
sys.argv=["x","feats"]
exec(open("analyze_chrono.py").read().split("def boot")[0])
def rhos(g):
    z=np.load(f"feats/{g}.npz",allow_pickle=True); m=z["seed"]==1
    s=clip_stats(z["a_b32"][m][:, ::2]); return {pid_of(k):r for k,r in zip(z["key"][m],s["rho"])}
G=[("REAL","Real"),("Wan22","Wan2.2"),("CogVideoX-2B","CogVideoX-2B")]
RH={g:rhos(g) for g,_ in G}
import os
MAIN=os.environ.get("MAIN")=="1"
P=[("fruit_rotting_20.0","fruit rotting")] if MAIN else [("rusting_12","rusting"),("fruit_rotting_20.0","fruit rotting"),("plant_dying_13.0","plant dying")]
for p,_ in P:  # assert these are the median-Wan prompts
    cat=p.rsplit("_",1)[0]; ks=sorted([k for k in RH["Wan22"] if k.startswith(cat+"_")],key=lambda k:RH["Wan22"][k])
    assert ks[(len(ks)-1)//2]==p, (p, ks[(len(ks)-1)//2])
if MAIN:
    fig=plt.figure(figsize=(7.2,3.12)); gs=fig.add_gridspec(3,6,left=0.15,right=0.995,top=0.995,bottom=0.005,wspace=0.03,hspace=0.05); rows=[0,1,2]
else:
    fig=plt.figure(figsize=(7.2,10.0))
    gs=fig.add_gridspec(11,6,height_ratios=[1,1,1,0.22,1,1,1,0.22,1,1,1],left=0.17,right=0.995,top=0.975,bottom=0.005,wspace=0.03,hspace=0.06)
    rows=[0,1,2,4,5,6,8,9,10]
axs=np.array([[fig.add_subplot(gs[r,c]) for c in range(6)] for r in rows])
for i,(p,pn) in enumerate(P):
    for j,(g,gn) in enumerate(G):
        fs=sorted(glob.glob(f"wanex_frames/{g}/{p}/*.jpg")); assert len(fs)==6,(g,p)
        for t,f in enumerate(fs):
            ax=axs[3*i+j,t]; im=Image.open(f).convert("RGB"); w,h=im.size; s=min(w,h)
            im=im.crop(((w-s)//2,(h-s)//2,(w-s)//2+s,(h-s)//2+s)).resize((160,160))
            ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values(): sp.set_visible(False)
        axs[3*i+j,0].set_ylabel(f"{gn}\n$\\rho={RH[g][p]:+.2f}$",fontsize=7,rotation=0,ha="right",va="center")
    if not MAIN: axs[3*i,0].set_title(pn,fontsize=8,loc="left",fontweight="bold")
tag="_main" if MAIN else ""
fig.savefig(f"../figs/fig_wan_examples{tag}.pdf",dpi=200)
fig.savefig(f"fig_wan_examples{tag}_preview.png",dpi=110)
print("ok")
