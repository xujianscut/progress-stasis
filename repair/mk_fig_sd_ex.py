"""Repair examples on Stable Diffusion content (main: 3 processes; Online Resource: the other 3).
Rule: among the 8 held-out sequences with the reversal at frame 6, the one whose clamp recovery is closest to the process value of Table tab:sd."""
import json, glob, os, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
D = {}
for f in glob.glob("results/semisyn/*.json"): D.update(json.load(open(f)))
assert len(D) == 6, list(D)
NAME = dict(rust="rusting\nsteel", copper="copper\npatina", rot="rotting\napple", wilt="wilting\nrose", mold="molding\nbread", yellowing="yellowing\npaper")
COL = [("truth", 4, "frame 5"), ("truth", 5, "true frame 6"), ("none", 5, "injected"), ("guidance", 5, "guidance"), ("resample", 5, "resample"),
       ("clamp", 5, "clamp"), ("isotonic", 5, "isotonic"), ("truth", 6, "frame 7")]
def rec(p, k, li):
    r = [r for r in D[p]["per_case"][k] if r["dip"] == 5 and r["li"] == li]; assert len(r) == 1; return r[0]["num"] / r[0]["den"]
def pick(p):
    c = [rec(p, "clamp", li) for li in range(8)]; return int(np.argmin(np.abs(np.array(c) - D[p]["methods"]["clamp"]["recovery"])))
def fig(procs, out):
    n = len(procs); W = 5.17; left = .1; cell = W * (.998 - left) / 8; top = .17
    H = n * cell * 1.0 + top; F = plt.figure(figsize=(W, H))
    gs = F.add_gridspec(n, 8, left=left, right=.998, top=1 - top / H, bottom=.002, wspace=.03, hspace=.03)
    for i, p in enumerate(procs):
        li = pick(p); print(p, "seq", li, {k: round(rec(p, k, li), 2) for k in ("guidance", "resample", "clamp", "isotonic")})
        for j, (k, t, lab) in enumerate(COL):
            im = Image.open(f"results/semisyn/{p}_l{li}_{k}.png").convert("RGB"); assert im.size == (1536, 192)
            ax = F.add_subplot(gs[i, j]); ax.imshow(im.crop((t * 192, 0, t * 192 + 192, 192))); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values(): s.set_visible(False)
            if i == 0: ax.set_title(lab, fontsize=7, pad=2)
            if j == 0: ax.set_ylabel(NAME[p], fontsize=7, rotation=0, ha="right", va="center", labelpad=3)
            if 2 <= j <= 6:
                v = 0.0 if k == "none" else rec(p, k, li)
                ax.text(.04, .05, f"{v:.2f}".replace("-", "\u2212"), transform=ax.transAxes, fontsize=6, color="black", va="bottom", bbox=dict(fc="white", ec="none", pad=.8, alpha=.85))
    F.savefig(f"../figs/{out}.pdf", dpi=300); F.savefig(f"{out}.png", dpi=200); plt.close(F)
fig(["rust", "yellowing", "wilt"], "fig_sd_examples"); fig(["copper", "rot", "mold"], "fig_sd_examples_or")
