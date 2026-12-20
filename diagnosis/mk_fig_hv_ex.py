"""Seed-1 frames of the ripening prompt near the median HunyuanVideo 1.5 progress: real, HunyuanVideo 1.5, Wan2.2 and Open-Sora 1.2 (highest progress among the 2023-24 models)."""
import glob, sys, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
sys.argv = ["x", "feats"]
exec(open("analyze_chrono.py").read().split("def boot")[0])
def rhos(g):
    z = np.load(f"feats/{g}.npz", allow_pickle=True); m = z["seed"] == 1
    s = clip_stats(z["a_b32"][m][:, ::2]); return {pid_of(k): r for k, r in zip(z["key"][m], s["rho"])}
G = [("REAL", "Real"), ("HunyuanVideo15", "Hunyuan-\nVideo 1.5"), ("Wan22", "Wan2.2"), ("OpenSora_12", "Open-Sora 1.2")]
RH = {g: rhos(g) for g, _ in G}; import os; P = os.environ.get("PID", "ripening_07")
ks = sorted([k for k in RH["HunyuanVideo15"] if k.startswith("ripening_")], key=lambda k: RH["HunyuanVideo15"][k]); med = RH["HunyuanVideo15"][ks[(len(ks) - 1) // 2]]
assert abs(RH["HunyuanVideo15"][P] - med) < 0.03, (P, med)  # near the category median; the median prompt itself (ripening_14) has watermarked reference footage
W, left, A = 5.17, .17, 1.6; cw = W * (.998 - left) / 6; H = len(G) * cw / A * 1.02
F = plt.figure(figsize=(W, H)); gs = F.add_gridspec(len(G), 6, left=left, right=.998, top=.998, bottom=.002, wspace=.025, hspace=.04)
for i, (g, n) in enumerate(G):
    fs = sorted(glob.glob(f"wanex_frames/{g}/{P}/*.jpg")); assert len(fs) == 6
    for t, f in enumerate(fs):
        im = Image.open(f).convert("RGB"); w, h = im.size
        if g == "REAL": im = im.crop((0, 0, w, int(h * .93))); w, h = im.size  # camera timestamp in the bottom strip
        cwid, chei = (w, w / A) if w / h < A else (h * A, h)
        im = im.crop((int((w - cwid) / 2), int((h - chei) / 2), int((w + cwid) / 2), int((h + chei) / 2))).resize((320, 200))
        ax = F.add_subplot(gs[i, t]); ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(False)
        if t == 0: ax.set_ylabel(f"{n}\n$\\rho={RH[g][P]:+.2f}$", fontsize=7, rotation=0, ha="right", va="center", labelpad=3)
F.savefig("../figs/fig_ripening.pdf", dpi=300); F.savefig("fig_ripening.png", dpi=200); print({g: round(RH[g][P], 2) for g, _ in G})
