"""Online Resource figure: in-loop guidance examples (25 steps): plain low, guided low, plain high."""
import os, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
D = "gsweep_imgs"; RD = [("CLIP", "CLIP directional readout"), ("robust", "noise-augmented regressor")]
ETA = ["0.002", "0.01", "0.05"]
fs = [f"{D}/{r}_eta{e}_s25.jpg" for r, _ in RD for e in ETA]; assert all(os.path.exists(f) for f in fs), fs
fig, ax = plt.subplots(len(ETA), len(RD), figsize=(7.2, 3.9))
for j, (r, name) in enumerate(RD):
    for i, e in enumerate(ETA):
        im = Image.open(f"{D}/{r}_eta{e}_s25.jpg"); im = im.resize((im.size[0] // 2, im.size[1] // 2))
        a = ax[i, j]; a.imshow(im); a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values(): s.set_visible(False)
        if i == 0: a.set_title(name, fontsize=9)
        if j == 0: a.set_ylabel(rf"$\eta={e}$", fontsize=9)
        if i == len(ETA) - 1:
            for k, t in enumerate(["plain, low", "guided, low", "plain, high"]):
                a.text((k + .5) / 3, -0.06, t, transform=a.transAxes, ha="center", va="top", fontsize=7.5)
plt.subplots_adjust(left=.04, right=.995, top=.94, bottom=.06, wspace=.03, hspace=.04)
plt.savefig("../figs/fig_gsweep_examples.pdf"); plt.savefig("fig_gsweep_examples.png", dpi=110)
