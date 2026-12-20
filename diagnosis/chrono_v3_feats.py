"""
Per-clip CLIP readouts for REAL reference + all ChronoMagic-Bench open-source models,
over all prompts of the 9 monotone-attribute categories and all available seeds. Saves RAW per-frame
attribute projections (T=16 uniform frames) for two CLIP encoders, plus video metadata and, for seed 1,
6 uniform frames (JPEG) for the VLM readout and the human study.
Usage: python chrono_v3_feats.py GROUP [GROUP ...]   (GROUP = REAL or a zip stem in Results/Open_Source)
"""
import os, re, sys, json, zipfile, tempfile, numpy as np, torch, torch.nn.functional as F, cv2
from transformers import CLIPModel, CLIPProcessor
DEV = "cuda"; T = 16; ROOT = os.environ.get("CHRONO_ROOT", "."); OUT = f"{ROOT}/feats"; FR = f"{ROOT}/frames"
CATS = {
 "rusting": ("shiny clean metal", "rusty corroded orange metal"),
 "ice_melting": ("a solid ice cube", "a puddle of water"),
 "melting": ("a solid frozen block", "a melted liquid puddle"),
 "fruit_rotting": ("fresh ripe fruit", "rotten moldy brown fruit"),
 "plant_dying": ("a healthy green plant", "a dead brown wilted plant"),
 "candle_burning": ("a tall unburned candle", "a short melted burned candle stub"),
 "ripening": ("an unripe green fruit", "a ripe colorful fruit"),
 "water_freezing": ("liquid water", "solid white ice"),
 "building_construction": ("an empty construction site", "a completed finished building"),
}
ENCODERS = {"b32": "openai/clip-vit-base-patch32", "l14": "openai/clip-vit-large-patch14"}
PAT = re.compile(r"(?:^|/)(?:(\d+)/)?(" + "|".join(sorted(CATS, key=len, reverse=True)) + r")_(\d+)(\.\d+)?\.mp4$")

def parse(name):
    """return (seed, cat, prompt_id) or None; real videos have no seed folder -> seed 1."""
    m = PAT.search(name)
    if not m: return None
    seed = int(m.group(1)) if m.group(1) else 1
    return seed, m.group(2), f"{m.group(2)}_{int(m.group(3)):02d}{m.group(4) or ''}"

def read(zf, name):
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        f.write(zf.read(name)); p = f.name
    cap = cv2.VideoCapture(p)
    tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = []
    if tot >= T: idx = np.linspace(0, tot - 1, T).astype(int)
    elif tot >= T // 2: idx = np.repeat(np.linspace(0, tot - 1, T // 2).round().astype(int), 2)   # short clips (e.g. 8 frames): every other index = 8 distinct frames
    else: idx = []
    if len(idx):
        for i in idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, x = cap.read()
            if ok: frames.append(cv2.cvtColor(x, cv2.COLOR_BGR2RGB))
    cap.release(); os.unlink(p)
    meta = {"frames": tot, "fps": fps, "w": w, "h": h, "dur": tot / fps if fps else float("nan")}
    return (frames if len(frames) == T else None), meta

@torch.no_grad()
def main(groups):
    os.makedirs(OUT, exist_ok=True)
    enc = {}
    for k, path in ENCODERS.items():
        m = CLIPModel.from_pretrained(path, torch_dtype=torch.float16).to(DEV).eval(); p = CLIPProcessor.from_pretrained(path)
        axes = {}
        for c, (s, e) in CATS.items():
            t = F.normalize(m.get_text_features(**p(text=[s, e], return_tensors="pt", padding=True).to(DEV)).float(), dim=-1)
            axes[c] = F.normalize(t[1] - t[0], dim=-1)
        enc[k] = (m, p, axes)
    for g in groups:
        zp = f"{ROOT}/Videos/Reference_Videos.zip" if g == "REAL" else f"{ROOT}/Results/Open_Source/{g}.zip"
        assert os.path.exists(zp), zp
        zf = zipfile.ZipFile(zp)
        items = [(n, parse(n)) for n in zf.namelist() if n.endswith(".mp4")]
        items = [(n, q) for n, q in items if q is not None]
        assert items, f"no category clips matched in {zp}"
        rec = {"key": [], "seed": [], "cat": [], "pid": [], "meta": []}
        A = {k: [] for k in enc}; GEN = []
        for n, (seed, cat, pid) in sorted(items):
            fr, meta = read(zf, n)
            if fr is None: continue
            for k, (m, p, axes) in enc.items():
                f = F.normalize(m.get_image_features(**p(images=[cv2.resize(x, (224, 224)) for x in fr], return_tensors="pt").to(DEV, torch.float16)).float(), dim=-1)
                A[k].append((f @ axes[cat]).cpu().numpy())
                if k == "b32": GEN.append((1 - f @ f[0]).cpu().numpy())   # generic distance from the first frame
            rec["key"].append(n); rec["seed"].append(seed); rec["cat"].append(cat); rec["pid"].append(pid); rec["meta"].append(meta)
            if seed == 1:
                d = f"{FR}/{g}/{pid}"; os.makedirs(d, exist_ok=True)
                for j, i in enumerate(np.linspace(0, T - 1, 6).round().astype(int)):
                    x = fr[i]; s = 384 / max(x.shape[:2])
                    cv2.imwrite(f"{d}/{j}.jpg", cv2.cvtColor(cv2.resize(x, (int(x.shape[1] * s), int(x.shape[0] * s))), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
        assert rec["key"], f"no readable clips in {g}"
        np.savez(f"{OUT}/{g}.npz", **{f"a_{k}": np.stack(v) for k, v in A.items()}, d_gen=np.stack(GEN),
                 seed=np.array(rec["seed"]), cat=np.array(rec["cat"]), pid=np.array(rec["pid"]), key=np.array(rec["key"]))
        json.dump(rec["meta"], open(f"{OUT}/{g}_meta.json", "w"))
        print(f"{g}: {len(rec['key'])} clips, seeds {sorted(set(rec['seed']))}, cats {len(set(rec['cat']))}", flush=True)

if __name__ == "__main__":
    main(sys.argv[1:])
