"""OR rows for the human studies from human_h1h2.json -> h1rows.tex, h2rows.tex."""
import json
O = json.load(open("human_h1h2.json")); H1, H2 = O["H1"], O["H2"]
src = open("../diagnosis/mk_tab_main.py").read(); exec(src[src.index("NAMES = {"):src.index("gs = R")])
f = lambda v: f"${v[0]:.2f}$ {{\\scriptsize[${v[1]:.2f}$, ${v[2]:.2f}$]}}"
order = ["REAL", "CogVideoX-2B", "EasyAnimateV3", "MagicTime", "OpenSora_12", "VideoCrafter2", "gen2324", "Wan22"]
assert all(g in H1 for g in order)
rows = []
for g in order:
    nm = "Real footage" if g == "REAL" else ("Pooled 2023--24" if g == "gen2324" else NAMES[g][0])
    r = H1[g]; rows.append(("\\midrule\n" if g == "gen2324" else "") + f"{nm} & {f(r['adv'])} & ${r['change']:.2f}$ & ${r['backward']:.2f}$ & ${r['rho']:+.2f}$\\\\")
open("h1rows.tex", "w").write("\n".join(rows) + "\n")
NM = dict(truth="True sequence", none="Injected, no repair", guidance="Latent CLIP guidance", resample="Resample", clamp="Cumulative clamp", isotonic="Isotonic projection")
rows = [f"{NM[m]} & {f(H2[m]['backward'])} & {f(H2[m]['prog'])} & {f(H2[m]['same'])}\\\\" for m in NM]
open("h2rows.tex", "w").write("\n".join(rows) + "\n"); print(open("h1rows.tex").read(), open("h2rows.tex").read())
