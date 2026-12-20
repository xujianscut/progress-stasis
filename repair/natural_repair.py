"""Repair NATURALLY under-developing text-to-video clips with the attribute latent.
For three ChronoMagic categories (rusting, fruit rotting, plant dying) we take clips of the 2023-24 generators whose
readout shows no detectable trend (S* = 1, seed 1). Training clips (disjoint from evaluation clips) provide content:
SD-Turbo img2img from their first and last protocol frames with the text conditioning interpolated from a start-state
to an end-state prompt gives an in-domain grid (content x 8 attribute levels). One swap-disentangled autoencoder per
category is trained on it in SD-VAE latent space (same architecture, objective and schedule as Sect. 7.4). Evaluation
clips are edited as residual edits in the SD-VAE latent space:
  none      : frames re-encoded and decoded by the SD VAE only (the reference for every metric)
  isotonic  : z_a <- isotonic projection of the encoded z_a (monotone only)
  floor     : z_a <- isotonic projection, then z_a(t) >= z_a(1) + (t-1) eps with eps = (z_hi - z_a(1))_+ / 7, where z_hi is
              the 95th percentile of the encoded top grid level (monotone + progress floor, Prop. 4, kept inside the trained range)
  ramp      : baseline without the attribute latent: img2img of every frame with the conditioning at level t/7 (same noise)
  guidance  : readout-only latent guidance of each frame toward a linear ramp of B/32 readout targets
Metrics: protocol readouts (CLIP B/32 and L/14 axes of the protocol), the category's readout-independent colour probe
(selected on training noises), LPIPS of each edited frame to its source frame, and adjacent-frame LPIPS.
Usage: python natural_repair.py OUTDIR [N_PER_CAT] [N_GUID]
"""
import os, sys, re, json, zipfile, tempfile, numpy as np, torch, torch.nn as nn, torch.nn.functional as F, cv2
from diffusers import AutoPipelineForText2Image, AutoPipelineForImage2Image
from transformers import CLIPModel, CLIPProcessor
from scipy import stats
from PIL import Image
import lpips
DEV = "cuda"; RES = 512; L, A = 48, 8; NTR0 = 8
ROOT = os.environ.get("CHRONO_ROOT", "../diagnosis"); OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
NPC = int(sys.argv[2]) if len(sys.argv) > 2 else 24; NG = int(sys.argv[3]) if len(sys.argv) > 3 else 8
NTRAIN = 40; STRENGTH = 0.85; I2I_STEPS = 7
CATS = {  # category -> (SD grid start prompt, SD grid end prompt); protocol axes come from chrono_v3_feats.CATS
 "rusting": ("a close-up photo of a clean shiny metal object", "a close-up photo of a heavily rusted orange corroded metal object"),
 "fruit_rotting": ("a photo of fresh ripe fruit on a table", "a photo of completely rotten brown moldy decayed fruit on a table"),
 "plant_dying": ("a photo of a healthy green plant in a pot", "a photo of a dead dried brown wilted plant in a pot"),
}
sys.path.insert(0, ROOT); from chrono_v3_feats import CATS as AXTXT
PROBE_KINDS = ["rb", "green", "yellow", "dark", "desat", "brown", "unred"]
def probe(img, kind):
    r, g, b = img[:, 0], img[:, 1], img[:, 2]
    if kind == "rb": v = (r - b).clamp(min=0)
    elif kind == "green": v = (g - r).clamp(min=0) + (g - b).clamp(min=0) * 0.5
    elif kind == "yellow": v = ((r + g) / 2 - b).clamp(min=0)
    elif kind == "desat": v = -(img.amax(1) - img.amin(1))
    elif kind == "brown": v = ((r - b).clamp(min=0)) * (1 - img.mean(1))
    elif kind == "unred": v = -(r - (g + b) / 2)
    else: v = 1 - img.mean(1)
    return v.flatten(1).mean(1)
def spearman(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y)); return float(np.corrcoef(rx, ry)[0, 1])
class AE(nn.Module):   # identical to sd_semisyn_v2.py
    def __init__(self, zc_ch=16):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(4, 64, 3, 1, 1), nn.SiLU(), nn.Conv2d(64, 128, 4, 2, 1), nn.SiLU(),
                                 nn.Conv2d(128, 128, 4, 2, 1), nn.SiLU(), nn.Conv2d(128, 128, 4, 2, 1), nn.SiLU())
        self.ha = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 1))
        self.hc = nn.Conv2d(128, zc_ch, 1)
        self.ea = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 16 * 8 * 8))
        self.dec = nn.Sequential(nn.Conv2d(zc_ch + 16, 128, 3, 1, 1), nn.SiLU(), nn.ConvTranspose2d(128, 128, 4, 2, 1), nn.SiLU(),
                                 nn.ConvTranspose2d(128, 128, 4, 2, 1), nn.SiLU(), nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.SiLU(),
                                 nn.Conv2d(64, 4, 3, 1, 1))
    def encode(self, z): h = self.enc(z); return self.ha(h), self.hc(h)
    def decode(self, za, zc): return self.dec(torch.cat([zc, self.ea(za).view(-1, 16, 8, 8)], 1))
def pava(y):
    b = [[float(v), 1.0] for v in y]; k = 0
    while k < len(b) - 1:
        if b[k][0] <= b[k + 1][0] + 1e-9: k += 1
        else:
            v = (b[k][0] * b[k][1] + b[k + 1][0] * b[k + 1][1]) / (b[k][1] + b[k + 1][1]); b[k] = [v, b[k][1] + b[k + 1][1]]; del b[k + 1]; k = max(0, k - 1)
    o = []
    for v, w in b: o += [v] * int(round(w))
    return np.array(o[:len(y)])
def floor(z, eps):
    zi = pava(z); o = zi.copy()
    for t in range(1, len(o)): o[t] = max(zi[t], o[t - 1] + eps)
    return o
def rho_t(a):
    t = np.arange(len(a)); return float(np.corrcoef(t, a)[0, 1]) if np.std(a) > 0 else 0.0
TC = stats.t.ppf(0.975, 6); RC = TC / np.sqrt(TC ** 2 + 6)
PAT = re.compile(r"(?:^|/)(?:(\d+)/)?(" + "|".join(sorted(AXTXT, key=len, reverse=True)) + r")_(\d+)(\.\d+)?\.mp4$")
def read8(zf, name):
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f: f.write(zf.read(name)); p = f.name
    cap = cv2.VideoCapture(p); tot = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if tot >= 16: idx = np.linspace(0, tot - 1, 16).astype(int)[::2]
    else: idx = np.linspace(0, tot - 1, 8).round().astype(int)
    fr = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i)); ok, x = cap.read()
        if ok: fr.append(cv2.cvtColor(x, cv2.COLOR_BGR2RGB))
    cap.release(); os.unlink(p)
    if len(fr) != 8: return None
    out = []
    for x in fr:
        h, w = x.shape[:2]; s = min(h, w); x = x[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
        out.append(cv2.resize(x, (RES, RES), interpolation=cv2.INTER_AREA))
    return torch.tensor(np.stack(out), device=DEV).permute(0, 3, 1, 2).float() / 255

def main():
    pipe = AutoPipelineForText2Image.from_pretrained("stabilityai/sd-turbo", torch_dtype=torch.float32).to(DEV); pipe.set_progress_bar_config(disable=True)
    for p_ in pipe.vae.parameters(): p_.requires_grad_(False)
    i2i = AutoPipelineForImage2Image.from_pipe(pipe); i2i.set_progress_bar_config(disable=True)
    sf = pipe.vae.config.scaling_factor
    def img2img(x, emb, seed):   # x (1,3,H,W) in [0,1] -> SD latent
        return i2i(image=x, prompt_embeds=emb, strength=STRENGTH, num_inference_steps=I2I_STEPS, guidance_scale=0.0,
                   generator=torch.Generator(DEV).manual_seed(seed), output_type="latent").images[0]
    vdec = lambda z: (pipe.vae.decode(z / sf, return_dict=False)[0] / 2 + 0.5).clamp(0, 1)
    venc = lambda x: pipe.vae.encode(x * 2 - 1).latent_dist.mean * sf
    def temb(p):
        ids = pipe.tokenizer(p, padding="max_length", max_length=pipe.tokenizer.model_max_length, truncation=True, return_tensors="pt").input_ids.to(DEV)
        return pipe.text_encoder(ids)[0]
    clips = {}
    for k, path in {"b32": "openai/clip-vit-base-patch32", "l14": "openai/clip-vit-large-patch14"}.items():
        m = CLIPModel.from_pretrained(path).to(DEV).eval(); pr = CLIPProcessor.from_pretrained(path)
        for p_ in m.parameters(): p_.requires_grad_(False)
        ax = {}
        with torch.no_grad():
            for c, (s, e) in AXTXT.items():
                t = F.normalize(m.get_text_features(**pr(text=[s, e], return_tensors="pt", padding=True).to(DEV)).float(), dim=-1)
                ax[c] = F.normalize(t[1] - t[0], dim=-1)
        clips[k] = (m, pr, ax)
    CM = torch.tensor(clips["b32"][1].image_processor.image_mean, device=DEV).view(1, 3, 1, 1)
    CS = torch.tensor(clips["b32"][1].image_processor.image_std, device=DEV).view(1, 3, 1, 1)
    def readout(imgs, cat, k):   # protocol readout: same preprocessing as chrono_v3_feats (uint8 -> 224 -> processor)
        m, pr, ax = clips[k]
        u8 = [cv2.resize((x.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8), (224, 224)) for x in imgs]
        with torch.no_grad():
            f = F.normalize(m.get_image_features(**pr(images=u8, return_tensors="pt").to(DEV)).float(), dim=-1)
        return (f @ ax[cat]).cpu().numpy()
    def readout_diff(img, cat):  # differentiable B/32 readout for guidance
        m, _, ax = clips["b32"]; x = (F.interpolate(img, 224, mode="bicubic", align_corners=False) - CM) / CS
        return (F.normalize(m.get_image_features(pixel_values=x), dim=-1) @ ax[cat]).squeeze(-1)
    lpf = lpips.LPIPS(net="alex").to(DEV)
    def lp(a, b): return float(lpf(F.interpolate(a, 256, mode="bilinear") * 2 - 1, F.interpolate(b, 256, mode="bilinear") * 2 - 1).mean())

    # ---- clip selection: 2023-24 generators, seed 1, no detectable trend (S*=1) on the protocol B/32 readout
    rng = np.random.default_rng(0)
    gens = sorted(f[:-4] for f in os.listdir(f"{ROOT}/feats") if f.endswith(".npz") and f[:-4] not in ("REAL", "Wan22", "Wan22s12", "Wan22_noneg", "OpenSoraPlan-V12"))
    pool = {c: [] for c in CATS}
    for g in gens:
        d = np.load(f"{ROOT}/feats/{g}.npz", allow_pickle=True); m1 = d["seed"] == 1
        for key, cat, a in zip(d["key"][m1], d["cat"][m1], d["a_b32"][m1][:, ::2]):
            if cat in CATS and abs(rho_t(a)) < RC: pool[cat].append((g, str(key)))
    sel, trn = {}, {}
    for c in CATS:
        perm = rng.permutation(len(pool[c])); sel[c] = [pool[c][i] for i in perm[:NPC]]; trn[c] = [pool[c][i] for i in perm[NPC:NPC + NTRAIN]]
    print({c: len(pool[c]) for c in CATS}, "stagnant candidates; eval", {c: len(v) for c, v in sel.items()}, "train", {c: len(v) for c, v in trn.items()}, flush=True)
    # real reference clips of the same categories: probe change per category (for scale)
    zr = zipfile.ZipFile(f"{ROOT}/Videos/Reference_Videos.zip")
    allres = {}
    for cat, (sp, ep) in CATS.items():
        if cat in os.environ.get("SKIP", "").split(","): continue
        # ---- in-domain grid: img2img of training-clip frames along the start->end conditioning, and autoencoder (Sect. 7.4)
        with torch.no_grad():
            e0, e1 = temb(sp), temb(ep); al = torch.linspace(0, 1, A, device=DEV); src = []
            for (g, key) in trn[cat]:
                X = read8(zipfile.ZipFile(f"{ROOT}/Results/Open_Source/{g}.zip"), key)
                if X is not None: src += [X[0:1], X[7:8]]
            L_ = len(src); G = torch.zeros(L_, A, 4, 64, 64, device=DEV)
            for li, x in enumerate(src):
                for ai in range(A):
                    a = float(al[ai]); G[li, ai] = img2img(x, (1 - a) * e0 + a * e1, 5000 + li)
            Ptr = torch.stack([vdec(G[li]) for li in range(NTR0)])
            psel = {k: float(np.mean([spearman(np.arange(A), probe(Ptr[i], k).cpu().numpy()) for i in range(NTR0)])) for k in PROBE_KINDS}
            pk = max(psel, key=psel.get); del Ptr
        mu, sd = G.mean(), G.std(); Gn = (G - mu) / sd
        torch.manual_seed(0); ae = AE().to(DEV); opt = torch.optim.Adam(ae.parameters(), 5e-4)
        for it in range(8000):
            li = torch.randint(0, L_, (32,), device=DEV); ai = torch.randint(0, A, (32,), device=DEV)
            lj = torch.randint(0, L_, (32,), device=DEV); aj = torch.randint(0, A, (32,), device=DEV)
            x = Gn[li, ai]; za, zc = ae.encode(x); _, zc2 = ae.encode(Gn[lj, aj])
            loss = F.mse_loss(ae.decode(za, zc), x) + F.mse_loss(ae.decode(za, zc2), Gn[lj, ai]) + 0.5 * F.mse_loss(za.squeeze(1), al[ai])
            opt.zero_grad(); loss.backward(); opt.step()
        ae.eval()
        # faithfulness on the grid: margin (probe change from z_a=0 to 1 at fixed z_c) and defect (resampling z_c)
        with torch.no_grad():
            xs = Gn[:NTR0].reshape(-1, 4, 64, 64); za, zc = ae.encode(xs); dpx = lambda a_, c_: vdec(ae.decode(a_, c_) * sd + mu)
            gap = float(torch.cat([probe(dpx(torch.ones_like(za[i:i+8]), zc[i:i+8]), pk) - probe(dpx(torch.zeros_like(za[i:i+8]), zc[i:i+8]), pk) for i in range(0, len(za), 8)]).mean())
            perm = torch.randperm(len(zc), device=DEV)
            leak = float(torch.cat([(probe(dpx(za[i:i+8], zc[perm][i:i+8]), pk) - probe(dpx(za[i:i+8], zc[i:i+8]), pk)).abs() for i in range(0, len(za), 8)]).mean())
            ztop = ae.encode(Gn[:, -1])[0].squeeze(1).cpu().numpy(); z_hi = float(np.percentile(ztop, 95))
        print(cat, "grid", L_, "probe", pk, {k: round(v, 2) for k, v in psel.items()}, "margin(probe) %.4f defect %.4f z_hi %.3f" % (gap, leak, z_hi), flush=True)
        rows = []
        for ci, (g, key) in enumerate(sel[cat]):
            zf = zipfile.ZipFile(f"{ROOT}/Results/Open_Source/{g}.zip"); X = read8(zf, key)
            if X is None: continue
            with torch.no_grad():
                Z = torch.cat([venc(X[i:i+4]) for i in range(0, 8, 4)]); Xv = torch.cat([vdec(Z[i:i+4]) for i in range(0, 8, 4)])
                za, zc = ae.encode((Z - mu) / sd); z = za.squeeze(1).cpu().numpy(); base = ae.decode(za, zc)
                def edit(zz):
                    zt = torch.tensor(zz, device=DEV).float().unsqueeze(1)
                    Ze = Z + (ae.decode(zt, zc) - base) * sd
                    return torch.cat([vdec(Ze[i:i+4]) for i in range(0, 8, 4)])
                eps = max(z_hi - z[0], 0.0) / 7
                ramp = torch.stack([vdec(img2img(X[t:t+1], (1 - t / 7) * e0 + (t / 7) * e1, 7000 + ci)[None])[0] for t in range(8)])
                seqs = {"none": Xv, "isotonic": edit(pava(z)), "floor": edit(floor(z, eps)), "ramp": ramp}
            if ci < NG:   # readout-only guidance toward a linear ramp of readout targets (Sect. 6 objective, per frame)
                r0 = readout(Xv, cat, "b32"); tgt = r0[0] + np.linspace(0, 1, 8) * DR_REAL[cat]
                out = [Xv[0]]
                for t in range(1, 8):
                    z0 = Z[t:t+1].clone(); zz = z0.clone().requires_grad_(True); o = torch.optim.Adam([zz], lr=0.05)
                    for _ in range(100):
                        ls = (readout_diff(vdec(zz), cat) - float(tgt[t])) ** 2 + 0.002 * ((zz - z0) ** 2).mean(); o.zero_grad(); ls.backward(); o.step()
                    with torch.no_grad(): out.append(vdec(zz.detach())[0])
                seqs["guidance"] = torch.stack(out)
            rec = {"gen": g, "key": key, "z_a": z.tolist(), "eps": eps}
            for k, S in seqs.items():
                with torch.no_grad():
                    pr_ = probe(S, pk).cpu().numpy()
                    rb, rl = readout(S, cat, "b32"), readout(S, cat, "l14")
                    rec[k] = dict(rho_b32=rho_t(rb), rho_l14=rho_t(rl), d_b32=float(rb[-1] - rb[0]), R_b32=float(rb.max() - rb.min()),
                                  fwd_b32=float(rho_t(rb) > RC), rho_probe=rho_t(pr_), d_probe=float(pr_[-1] - pr_[0]),
                                  lpips_src=float(np.mean([lp(S[i:i+1], Xv[i:i+1]) for i in range(8)])),
                                  lpips_adj=float(np.mean([lp(S[i:i+1], S[i+1:i+2]) for i in range(7)])))
            rows.append(rec)
            if ci < 6:   # filmstrips for the figure
                for k, S in seqs.items():
                    strip = torch.cat([F.interpolate(S[i][None], 160, mode="bilinear", align_corners=False) for i in range(8)], 3)[0]
                    Image.fromarray((strip.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)).save(f"{OUT}/{cat}_{ci}_{k}.jpg", quality=92)
            print(cat, ci, g, key.split("/")[-1], {k: (round(v["rho_b32"], 2), round(v["rho_probe"], 2), round(v["lpips_src"], 3)) for k, v in rec.items() if isinstance(v, dict)}, flush=True)
        summ = {}
        for k in ["none", "isotonic", "floor", "ramp", "guidance"]:
            v = [r[k] for r in rows if k in r]
            if v: summ[k] = {mk: float(np.mean([x[mk] for x in v])) for mk in v[0]} | {"n": len(v)}
        allres[cat] = dict(probe=pk, probe_selection=psel, margin=gap, defect=leak, z_hi=z_hi, grid=L_, summary=summ, clips=rows)
        print(cat, json.dumps({k: {mk: round(x, 3) for mk, x in v.items()} for k, v in summ.items()}), flush=True)
        json.dump(allres, open(f"{OUT}/natural_repair_{os.environ.get('TAG', 'all')}.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else (o.tolist() if hasattr(o, "tolist") else str(o)))
    print("ALLDONE")

# mean protocol readout change (last minus first of the 8 protocol frames) of real footage per category, for the guidance targets
_d = np.load(f"{ROOT}/feats/REAL.npz", allow_pickle=True)
DR_REAL = {c: float(np.mean([a[::2][-1] - a[::2][0] for a, cc in zip(_d["a_b32"], _d["cat"]) if cc == c])) for c in CATS}
assert all(v > 0 for v in DR_REAL.values()), DR_REAL
if __name__ == "__main__":
    print("real readout change per category", DR_REAL, flush=True); main()
