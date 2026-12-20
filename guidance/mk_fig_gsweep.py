"""Figure fig_gsweep_v2: probe gain and LPIPS against readout gain for in-loop guidance, from gsweep_v2.json and gsweep_ref.json."""
import json, sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d=json.load(open("gsweep_v2.json")); ref=json.load(open("gsweep_ref.json"))
final = len(sys.argv)>1 and sys.argv[1]=="final"
if final: assert len(d["rows"])==36, len(d["rows"])
plt.rcParams.update({"font.size":8,"axes.spines.top":False,"axes.spines.right":False})
C={"CLIP directional":"#c0392b","learned regressor":"#4a6274","robust regressor":"#8fa3b1"}
fig,ax=plt.subplots(1,2,figsize=(7.0,2.8))
for rn,c in C.items():
    for st,ls,mk in [(25,"-","o"),(50,"--","s")]:
        R=[r for r in d["rows"] if r["readout"]==rn and r["steps"]==st]
        if not R: continue
        R.sort(key=lambda r:r["eta"])
        x=[r["readout_gain"] for r in R]; y=[r["probe_gain"] for r in R]; l=[r["lpips"] for r in R]
        ax[0].plot(x,y,ls=ls,marker=mk,ms=3,color=c,lw=1.1,label=f"{rn}, {st} steps")
        ax[1].plot(l,y,ls=ls,marker=mk,ms=3,color=c,lw=1.1)
ax[0].plot([0,1],[0,1],color="0.6",lw=0.8,ls=":"); ax[0].set_xlabel("readout gain (fraction of gap)"); ax[0].set_ylabel("probe gain (fraction of gap)")
ax[0].set_xlim(0,1); ax[0].set_ylim(-0.05,1.2)
lr=np.mean([ref[k]["lpips_lo_hi"] for k in ref])
ax[1].axvline(lr,color="0.4",lw=0.9,ls=":"); ax[1].text(lr-0.01,1.12,"plain low vs.\nplain high",ha="right",va="top",fontsize=7,color="0.3")
ax[1].set_xlabel("LPIPS to plain low-attribute generation"); ax[1].set_ylim(-0.05,1.2)
ax[0].legend(frameon=False,fontsize=6.5,loc="upper left")
fig.tight_layout()
fig.savefig("../figs/fig_gsweep_v2.pdf"); fig.savefig("fig_gsweep_v2.png",dpi=150)
print("rows",len(d["rows"]),"ref",ref)
