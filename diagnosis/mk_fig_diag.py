"""Figure fig_diag: progress and detectable trends per group (CLIP B/32, seed 1, T = 8), with the placebo rates."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import importlib.util
sp = importlib.util.spec_from_file_location("t", "mk_tab_main.py")
NAMES = {}
src = open("mk_tab_main.py").read(); exec(src[src.index("NAMES = {"):src.index("gs = R")])
R = json.load(open("feats/results.json"))["groups"]
order = ["REAL"] + sorted([g for g in R if g != "REAL" and g in NAMES], key=lambda g: (NAMES[g][1], NAMES[g][0].lower()))
PL = json.load(open("placebo_lo.json"))["placebo"]["b32"]
missing = [g for g in order if g not in PL]; assert not missing, missing
lab = [NAMES[g][0].replace("$^{\\dagger}$", "*") for g in order]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw={"width_ratios": [1, 1.25]})
y = np.arange(len(order))[::-1]
for yi, g in zip(y, order):
    b = R[g]["b32"]; c = "#c0392b" if g == "REAL" else "#4a6274"
    ax[0].errorbar(b["rho"], yi, xerr=[[b["rho"] - b["rho_lo"]], [b["rho_hi"] - b["rho"]]], fmt="o", ms=3.5, color=c, capsize=2, lw=1)
ax[0].axvline(0, color="0.6", lw=0.8, ls=":"); ax[0].set_yticks(y); ax[0].set_yticklabels(lab); ax[0].set_xlabel(r"mean progress $\rho$ (95% CI)")
pos = np.array([R[g]["b32"]["sig_pos"] for g in order]) * 100; neg = np.array([R[g]["b32"]["sig_neg"] for g in order]) * 100; non = 100 - pos - neg
ax[1].barh(y, pos, color="#c0392b", label="forward")
ax[1].barh(y, non, left=pos, color="#d5d8dc", label="no detectable trend")
ax[1].barh(y, neg, left=pos + non, color="#4a6274", label="backward")
for yi, g in zip(y, order):   # placebo rates of the same clips (directions orthogonal to the attribute)
    ax[1].plot([100 * PL[g]["cov_pos"]] * 2, [yi - 0.42, yi + 0.42], color="k", lw=1.1)
    ax[1].plot([100 - 100 * PL[g]["cov_neg"]] * 2, [yi - 0.42, yi + 0.42], color="k", lw=1.1)
ax[1].plot([], [], color="k", lw=1.1, label="placebo rate")
ax[1].set_yticks(y); ax[1].set_yticklabels([]); ax[1].set_xlim(0, 100); ax[1].set_xlabel("clips (%)")
h, l = ax[1].get_legend_handles_labels(); k = [1, 3, 2, 0]
ax[1].legend([h[i] for i in k], [l[i] for i in k], frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, columnspacing=1.2, handlelength=1.6)
fig.tight_layout()
fig.savefig("../figs/fig_diag.pdf"); fig.savefig("fig_diag.png", dpi=150)
print(len(order), "groups")
