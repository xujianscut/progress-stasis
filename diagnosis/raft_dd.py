"""
VBench-style Dynamic Degree for every seed-1 clip of a group, to compare motion
with attribute development. Frames are sampled at ~8 fps over the whole clip (at most 64 pairs), resized to
short side 256, RAFT-large flow between consecutive sampled frames; per pair the mean of the top 5% flow
magnitudes; a clip is dynamic if at least round(4 * npairs / 15) pairs exceed 6.0 px (VBench rule at 256 px).
Usage: python raft_dd.py GROUP [GROUP ...]  -> dd/<GROUP>.json
"""
import os, sys, json, zipfile, tempfile, numpy as np, torch, torch.nn.functional as F, cv2
from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
from chrono_v3_feats import parse
DEV = "cuda"; ROOT = os.environ.get("CHRONO_ROOT", "."); OUT = f"{ROOT}/dd"; os.makedirs(OUT, exist_ok=True)

def frames_8fps(zf, name, maxpairs=64):
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        f.write(zf.read(name)); p = f.name
    cap = cv2.VideoCapture(p); fps = cap.get(cv2.CAP_PROP_FPS) or 8.0; out = []
    step = max(1, int(round(fps / 8.0))); i = 0
    while True:
        ok, x = cap.read()
        if not ok: break
        if i % step == 0: out.append(cv2.cvtColor(x, cv2.COLOR_BGR2RGB))
        i += 1
    cap.release(); os.unlink(p)
    if len(out) > maxpairs + 1:
        out = [out[j] for j in np.linspace(0, len(out) - 1, maxpairs + 1).round().astype(int)]
    return out

@torch.no_grad()
def main(groups):
    w = Raft_Large_Weights.DEFAULT; model = raft_large(weights=w).to(DEV).eval(); tf = w.transforms()
    for g in groups:
        if os.path.exists(f"{OUT}/{g}.json"): continue
        zp = f"{ROOT}/Videos/Reference_Videos.zip" if g == "REAL" else f"{ROOT}/Results/Open_Source/{g}.zip"
        assert os.path.exists(zp), zp
        zf = zipfile.ZipFile(zp); res = {}
        for n in sorted(zf.namelist()):
            q = parse(n) if n.endswith(".mp4") else None
            if q is None or q[0] != 1: continue
            fr = frames_8fps(zf, n)
            if len(fr) < 3: continue
            x = torch.from_numpy(np.stack(fr)).permute(0, 3, 1, 2).float() / 255
            H, W = x.shape[2:]; s = 256 / min(H, W)
            x = F.interpolate(x, (int(H * s) // 8 * 8, int(W * s) // 8 * 8), mode="bilinear", align_corners=False)
            scores = []
            for i in range(0, len(x) - 1, 16):
                a, b = x[i:i + 16], x[i + 1:i + 17]; a = a[:len(b)]
                a, b = tf(a, b)
                fl = model(a.to(DEV), b.to(DEV))[-1]
                mag = fl.norm(dim=1).flatten(1)
                k = max(1, int(0.05 * mag.shape[1]))
                scores += mag.topk(k, dim=1).values.mean(1).cpu().tolist()
            scores = np.array(scores); need = max(1, int(round(4 * len(scores) / 15)))
            res[q[2]] = {"flow": float(scores.mean()), "dynamic": bool((scores > 6.0).sum() >= need), "npairs": int(len(scores))}
        json.dump(res, open(f"{OUT}/{g}.json", "w"))
        print(g, len(res), "clips, dynamic", round(np.mean([r["dynamic"] for r in res.values()]), 3),
              "flow", round(np.mean([r["flow"] for r in res.values()]), 2), flush=True)

if __name__ == "__main__":
    main(sys.argv[1:])
