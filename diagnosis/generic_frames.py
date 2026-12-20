"""Generic, attribute-free monotonicity on the six stored seed-1 frames of every clip.
d_t = 1 - cos(phi(x_t), phi(x_1)) with CLIP ViT-B/32; V_gen = fraction of adjacent decreases of d_t;
B = sum(max(0,-dd)) / sum(|dd|). Usage: python generic_frames.py GROUP [GROUP ...] -> generic/<GROUP>.json
"""
import os, sys, json, glob, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
ROOT = os.environ.get("CHRONO_ROOT", "."); OUT = f"{ROOT}/generic"; os.makedirs(OUT, exist_ok=True); DEV = "cuda"

@torch.no_grad()
def main(groups):
    m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEV).eval(); p = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    for g in groups:
        dirs = sorted(glob.glob(f"{ROOT}/frames/{g}/*")); assert dirs, g; res = {}
        for d in dirs:
            fs = [f"{d}/{i}.jpg" for i in range(6)]
            if not all(os.path.exists(f) for f in fs): continue
            x = F.normalize(m.get_image_features(**p(images=[Image.open(f).convert("RGB") for f in fs], return_tensors="pt").to(DEV)).float(), dim=-1)
            dt = (1 - x @ x[0]).cpu().numpy(); dd = np.diff(dt)
            res[os.path.basename(d)] = {"d": dt.tolist(), "Vgen": float((dd < 0).mean()),
                                        "B": float(np.clip(-dd, 0, None).sum() / (np.abs(dd).sum() + 1e-12))}
        json.dump(res, open(f"{OUT}/{g}.json", "w"))
        print(g, len(res), "Vgen %.3f B %.3f dT %.3f" % (np.mean([r["Vgen"] for r in res.values()]), np.mean([r["B"] for r in res.values()]),
                                                       np.mean([r["d"][-1] for r in res.values()])), flush=True)

if __name__ == "__main__":
    main(sys.argv[1:])
