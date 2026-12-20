"""Bar chart of the readout breadth test (Sect. 4.3), from results/readout_breadth.log."""
import os, re
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); FIG=os.path.join(HERE,"..","figs"); os.makedirs(FIG,exist_ok=True)
rows=[(m[1].strip(),float(m[2]),m[3]=="Y") for m in re.finditer(r"^\s*(.+?)\s+rho=([+-][\d.]+) detect=(\w)",open(os.path.join(HERE,"results","readout_breadth.log")).read(),re.M)]
assert len(rows)==16, len(rows)
print(f"median {np.median([r[1] for r in rows]):.3f}  >=0.7: {sum(r[1]>=0.7 for r in rows)}/16  shuffles detected: {sum(r[2] for r in rows)}/16")
rows.sort(key=lambda r:-r[1])
plt.rcParams.update({"font.size":7.5,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
fig,ax=plt.subplots(figsize=(3.3,1.8))
ax.barh(range(16),[r[1] for r in rows],height=.72,color=["#2471a3" if r[1]>=0.7 else "#c0392b" for r in rows])
ax.set_yticks(range(16)); ax.set_yticklabels([r[0].replace("icecream","ice cream") for r in rows],fontsize=6)
ax.tick_params(axis="y",length=0); ax.invert_yaxis(); ax.set_ylim(15.6,-.6); ax.axvline(0.7,ls="--",c="#555",lw=.8)
ax.set_xlim(0,1.02); ax.set_xlabel("rank correlation with the interpolation level")
fig.savefig(os.path.join(FIG,"fig_breadth.pdf"),bbox_inches="tight",pad_inches=.02)
