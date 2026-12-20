"""Figure fig_dynamics_ms and the progress-floor table, over six seeds, from results/ms_dyn_merged.json."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d=json.load(open("results/ms_dyn_merged.json"))
NZ=["0.0","0.5","1.0"]; X=[0,0.5,1.0]; COMP=["rust (chroma)","erosion (width)","char (darkness)"]
C={"free":"#c0392b","mono":"#4a6274"}; LAB={"free":"unconstrained","mono":"monotone"}
for t in d["dyn"]:
    for nz in NZ: assert len(d["dyn"][t][nz])==6, (t,nz,len(d["dyn"][t][nz]))
plt.rcParams.update({"font.size":8,"axes.spines.top":False,"axes.spines.right":False})
fig,ax=plt.subplots(2,3,figsize=(7.0,3.6),sharex=True)
for j in range(3):
    for t in ["free","mono"]:
        for r,key in enumerate(["probeV","backmag"]):
            A=np.array([[x[key][j] for x in d["dyn"][t][nz]] for nz in NZ])  # (3 noise, 5 seeds)
            ax[r,j].errorbar(X,A.mean(1),yerr=A.std(1),color=C[t],marker="o",ms=3,capsize=2,lw=1.2,label=LAB[t])
    L=np.array([[x["latentV"][j] for x in d["dyn"]["mono"][nz]] for nz in NZ])
    ax[0,j].plot(X,L.mean(1),ls=":",color=C["mono"],lw=1,label="monotone, latent")
    ax[0,j].set_title(COMP[j]); ax[1,j].set_xlabel("increment noise")
    ax[0,j].set_ylim(-0.02,0.6)
ax[0,0].set_ylabel("probe violation rate"); ax[1,0].set_ylabel("mean backward step\n(normalized)")
h,l=ax[0,0].get_legend_handles_labels(); fig.legend(h,l,frameon=False,fontsize=8,loc="upper center",ncol=3)
fig.tight_layout(rect=(0,0,1,0.95)); fig.savefig("../figs/fig_dynamics_ms.pdf"); fig.savefig("fig_dynamics_ms.png",dpi=150)
for t in ["free","mono"]:
    for nz in NZ:
        P=np.array([x["probeV"] for x in d["dyn"][t][nz]]); B=np.array([x["backmag"] for x in d["dyn"][t][nz]]); Lz=np.array([x["latentV"] for x in d["dyn"][t][nz]])
        print(t,nz,"V",np.round(P.mean(0),3),np.round(P.std(0),3),"meanV %.3f"%P.mean(),"B",np.round(B.mean(0),4),"meanB %.4f"%B.mean(),"lat %.4f"%Lz.max())
K=np.array([x["kappa"] for x in d["dyn"]["mono"]["0.0"]]); P0=np.array([x["probeV"] for x in d["dyn"]["mono"]["0.0"]])
print("kappa",np.round(K,3)); print("probeV mono0",np.round(P0,3))
for j in range(3): print(j,"corr kappa-probeV across seeds %.2f"%np.corrcoef(K[:,j],P0[:,j])[0,1])
for m in ["free","mono","floor"]:
    for s in ["1.0","0.1"]:
        a=np.array([[x["V"],x["prog"],x["static"]] for x in d["floor"][m][s]]); assert len(a)==7
        print(m,s,"V %.3f±%.3f prog %.2f±%.2f static %.2f±%.2f"%(a[:,0].mean(),a[:,0].std(),a[:,1].mean(),a[:,1].std(),a[:,2].mean(),a[:,2].std()))
