"""Emit LaTeX rows of the main diagnosis table from feats/results.json (seed 1, CLIP B/32, T=8)."""
import json, sys
R = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "feats/results.json"))
NAMES = {  # group -> (display name, year, cite key)
 "REAL": ("Real time-lapse", "", ""),
 "ModelScopeT2V": ("ModelScopeT2V", 2023, "wang2023modelscope"),
 "ZeroScope": ("ZeroScope", 2023, ""),
 "Text2Video-Zero": ("Text2Video-Zero", 2023, "khachatryan2023text2video"),
 "LaVie": ("LaVie", 2023, "wang2025lavie"),
 "Animatediff-V3": ("AnimateDiff v3", 2023, "guo2024animatediff"),
 "VideoCrafter2": ("VideoCrafter2", 2024, "chen2024videocrafter2"),
 "Latte": ("Latte", 2024, "ma2025latte"),
 "MCM-MSLAION": ("MCM", 2024, "zhai2024mcm"),
 "MagicTime": ("MagicTime", 2024, "yuan2025magictime"),
 "OpenSora_11": ("Open-Sora 1.1", 2024, "zheng2024opensora"),
 "OpenSora_12": ("Open-Sora 1.2", 2024, "zheng2024opensora"),
 "OpenSoraPlan-V11": ("Open-Sora-Plan 1.1", 2024, "lin2024opensoraplan"),
 "OpenSoraPlan-V11-TimeLapse": ("Open-Sora-Plan 1.1 TL", 2024, "lin2024opensoraplan"),
 "OpenSoraPlan-V12": ("Open-Sora-Plan 1.2$^{\\dagger}$", 2024, "lin2024opensoraplan"),
 "EasyAnimateV3": ("EasyAnimate v3", 2024, "xu2024easyanimate"),
 "CogVideoX-2B": ("CogVideoX-2B", 2024, "cogvideox"),
 "Wan22_5B": ("Wan2.2-TI2V-5B", 2025, "wan2025"),
 "HunyuanVideo15": ("HunyuanVideo 1.5", 2025, "hunyuanvideo15"),
 "Wan22": ("Wan2.2-T2V-A14B", 2025, "wan2025"),
}
gs = R["groups"]
missing = [g for g in NAMES if g not in gs]
if missing: print("% MISSING:", missing, file=sys.stderr)
order = ["REAL"] + sorted([g for g in gs if g != "REAL" and g in NAMES], key=lambda g: (NAMES[g][1], NAMES[g][0].lower()))   # ablation groups (Wan22_noneg) are reported in the text
for g in order:
    b, l = gs[g]["b32"], gs[g]["l14"]
    name = NAMES[g][0]
    row = (f"{name} & {b['n']} & ${b['rho']:+.2f}$ {{\\scriptsize$[{b['rho_lo']:+.2f},{b['rho_hi']:+.2f}]$}} & ${b['R']:.3f}$ & "
           f"${100*b['Sstar']:.0f}$ & ${100*b['sig_pos']:.0f}/{100*b['sig_neg']:.0f}$ & ${100*b['Stau']:.0f}$ & ${100*b['Stau_eq']:.0f}$ & ${l['rho']:+.2f}$ & ${100*l['Sstar']:.0f}$\\\\")
    print(row)
    if g == "REAL": print("\\midrule")
    if (NAMES[g][1] == 2024 and g == order[[NAMES[x][1] for x in order].index(2025) - 1]): print("\\midrule")
