"""Online Resource table: target-axis vs placebo trend rates per group (seed 1, T=8), from placebo_lo.json."""
import json
R = json.load(open("placebo_lo.json"))["placebo"]
NAME = {"REAL": "Real footage", "Wan22": "Wan2.2", "Wan22_noneg": "Wan2.2, no negative prompt", "Wan22_5B": "Wan2.2-TI2V-5B", "HunyuanVideo15": "HunyuanVideo 1.5"}
NEW = ("Wan22", "Hunyuan")
order = ["REAL"] + sorted(g for g in R["b32"] if g not in ("REAL", "pooled_2023_24") and not g.startswith(NEW)) + ["pooled_2023_24", "Wan22", "Wan22_noneg", "Wan22_5B", "HunyuanVideo15"]
assert len(order) == 22 and all(g in R['b32'] for g in order), len(order)
rows = []
for g in order:
    c = []
    for enc in ["b32", "l14"]:
        r = R[enc][g]
        c += [f"{100*r['tgt_pos']:.0f}", f"{100*r['cov_pos']:.0f}", f"{100*r['tgt_neg']:.0f}", f"{100*r['cov_neg']:.0f}"]
    nm = NAME.get(g, "Pooled 2023--24" if g == "pooled_2023_24" else g.replace("_", " "))
    rows.append(("\\midrule\n" if g in ("pooled_2023_24",) else "") + nm + " & " + " & ".join(c) + "\\\\")
open("placebo_rows.tex", "w").write("\n".join(rows) + "\n")
for g in order:
    r = R["b32"][g]; print(f"{g:28s} fwd excess {100*(r['tgt_pos']-r['cov_pos']):+.1f}  bwd excess {100*(r['tgt_neg']-r['cov_neg']):+.1f}  S*cov {100*r['Sstar_cov']:.0f}")
