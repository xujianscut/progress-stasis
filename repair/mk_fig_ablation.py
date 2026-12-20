"""Figure fig_ablation: probe recovery against the faithfulness margin for the 15 autoencoders of results/ablation_sweep.log."""
import re, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = re.findall(r"lam_swap=([\d.]+)\s+seed\d: gap=([+-][\d.]+)\s+leak=[\d.]+\s+recovery=([\d.]+)", open("results/ablation_sweep.log").read())
assert len(R) == 15; lam, m, rec = np.array(R, float).T
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(3.3, 2.1)); cols = ["#b0b7bd", "#8fa3b1", "#4a6274", "#d98880", "#c0392b"]
for c, l, mk in zip(cols, sorted(set(lam)), "osD^v"): ax.scatter(m[lam == l], rec[lam == l], c=c, marker=mk, s=26, edgecolor="k", linewidth=.3, label=f"{l:g}")
ax.axvline(0, ls=":", c="#888", lw=.8); ax.set_xlabel("faithfulness margin $m$"); ax.set_ylabel("probe recovery"); ax.set_xticks([0, .05, .1, .15])
ax.legend(title="swap weight", frameon=False, fontsize=7, title_fontsize=7, loc="upper left", bbox_to_anchor=(0.2, 1.05))
fig.tight_layout(pad=.3); fig.savefig("../figs/fig_ablation.pdf"); print("r = %.2f" % np.corrcoef(m, rec)[0, 1])
