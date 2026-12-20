"""Repair on Stable Diffusion content: per-process and mean values from results/semisyn/*.json."""
import json, glob, numpy as np
R = {}
for f in sorted(glob.glob("results/semisyn/semisyn_*.json")):
    R.update(json.load(open(f)))
PROCS = ["rust", "copper", "rot", "wilt", "mold", "yellowing"]
assert all(p in R for p in PROCS), sorted(R)
M = ["none", "guidance", "resample", "clamp", "isotonic"]
print("per process: probe, m/scale, kappa/scale, corr, truth_back")
for p in PROCS:
    r = R[p]; print(f"{p:<10}{r['probe']:<7} m {r['gap']/r['probe_scale']:.2f}  kappa {r['leak']/r['probe_scale']:.2f}  corr {r['corr']:.2f}  truth_back {r['truth_back']:.2f}  probe_scale {r['probe_scale']:.3f}")
    for k in M:
        x = r["methods"][k]
        print(f"    {k:<9} rec {x['recovery']:+.2f} back {x['back']:.2f} lpips_src {x['lpips_src']:.2f} lpips_true {x['lpips_true']:.2f} n_edit {x['n_edit']:.2f}" + (f" readout {x['readout_gain']:.2f}" if 'readout_gain' in x else ""))
print("\nmean over processes [min, max]")
for k in M:
    def agg(key):
        v = np.array([R[p]["methods"][k][key] for p in PROCS]); return v.mean(), v.min(), v.max()
    rec, back, ls, lt = agg("recovery"), agg("back"), agg("lpips_src"), agg("lpips_true")
    extra = " readout %.2f" % agg("readout_gain")[0] if k == "guidance" else ""
    print(f"{k:<9} rec {rec[0]:+.2f} [{rec[1]:+.2f},{rec[2]:+.2f}]  back {back[0]:.2f}  lpips_src {ls[0]:.2f} [{ls[1]:.2f},{ls[2]:.2f}]  lpips_true {lt[0]:.2f}{extra}")
print("truth_back mean %.2f" % np.mean([R[p]["truth_back"] for p in PROCS]))
print("m/scale", np.round([R[p]["gap"] / R[p]["probe_scale"] for p in PROCS], 2), "kappa/scale", np.round([R[p]["leak"] / R[p]["probe_scale"] for p in PROCS], 2))
