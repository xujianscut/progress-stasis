"""OR table of the natural-repair experiment from results/natrep_rusting_log.txt (rusting, printed summary) and natrep_rest.json."""
import json, re
S = {}
L = open("results/natrep_rusting_log.txt").read().splitlines()
g = [l for l in L if l.startswith("rusting grid")]; s = [l for l in L if l.startswith("rusting {")]
assert len(g) == 1 and len(s) == 1
m = re.search(r"margin\(probe\) ([\d.]+) defect ([\d.]+)", g[0]); S["rusting"] = dict(margin=float(m[1]), defect=float(m[2]), summary=json.loads(s[0][len("rusting "):]))
R = json.load(open("results/natrep_rest.json")); assert set(R) == {"fruit_rotting", "plant_dying"}
for c in R: S[c] = dict(margin=R[c]["margin"], defect=R[c]["defect"], summary=R[c]["summary"])
ARM = [("none", "VAE only"), ("isotonic", "Isotonic"), ("floor", "Isotonic + floor"), ("ramp", "Img2img ramp"), ("guidance", "Readout guidance$^{*}$")]
rows = []
for c in ["rusting", "fruit_rotting", "plant_dying"]:
    rows.append("\\midrule\n\\multicolumn{5}{l}{\\emph{%s}: margin $%.3f$, defect $%.3f$}\\\\" % (c.replace("_", " "), S[c]["margin"], S[c]["defect"]))
    for k, nm in ARM:
        r = S[c]["summary"][k]
        rows.append(f"{nm} & ${r['rho_b32']:+.2f}$ & ${r['rho_l14']:+.2f}$ & ${r['rho_probe']:+.2f}$ & ${r['lpips_src']:.3f}$\\\\")
open("natrep_rows.tex", "w").write("\n".join(rows) + "\n"); print("\n".join(rows))
