"""Figure fig_generic: attribute-free monotonicity of every group, from generic/*.json; also writes generic_summary.json."""
import json, glob, os, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
src = open("mk_tab_main.py").read(); NAMES = {}; exec(src[src.index("NAMES = {"):src.index("gs = R")])
G = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob("generic/*.json")}
assert "REAL" in G
order = ["REAL"] + sorted([g for g in G if g != "REAL"], key=lambda g: (NAMES[g][1], NAMES[g][0].lower()))
rng = np.random.default_rng(0)
def mci(v):
    v = np.asarray(v); bs = v[rng.integers(0, len(v), (4000, len(v)))].mean(1); return v.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)
stats = {}
for g in order:
    r = list(G[g].values())
    stats[g] = dict(V=mci([x["Vgen"] for x in r]), B=mci([x["B"] for x in r]), dT=mci([x["d"][-1] for x in r]),
                    Bmov=mci([x["B"] for x in r if max(x["d"]) > 0.05] or [np.nan]), n=len(r), nmov=sum(max(x["d"]) > 0.05 for x in r))
    print(f"{g:<28} n={len(r):3d} Vgen {stats[g]['V'][0]:.3f} B {stats[g]['B'][0]:.3f} dT {stats[g]['dT'][0]:.3f} | moving n={stats[g]['nmov']} B {stats[g]['Bmov'][0]:.3f}")
json.dump({g: {k: (list(v) if isinstance(v, tuple) else v) for k, v in s.items()} for g, s in stats.items()}, open("generic_summary.json", "w"), indent=1)
lab = [NAMES[g][0].replace("$^{\\dagger}$", "*") for g in order]; y = np.arange(len(order))[::-1]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.6), sharey=True)
for yi, g in zip(y, order):
    c = "#c0392b" if g == "REAL" else "#4a6274"
    for j, k in enumerate(["V", "dT"]):
        m, lo, hi = stats[g][k]; ax[j].errorbar(m, yi, xerr=[[m - lo], [hi - m]], fmt="o", ms=3.5, color=c, capsize=2, lw=1)
ax[0].axvline(stats["REAL"]["V"][0], color="#c0392b", lw=0.7, ls=":"); ax[0].set_yticks(y); ax[0].set_yticklabels(lab)
ax[0].set_xlabel(r"generic violation rate $V^{\mathrm{gen}}$"); ax[1].set_xlabel(r"distance from first frame at the end, $d_T$")
fig.tight_layout(); fig.savefig("../figs/fig_generic.pdf"); fig.savefig("fig_generic.png", dpi=150)
