"""
Semi-synthetic validation on Stable Diffusion content, six gradual processes,
512x512 (autoencoder in SD-VAE latent space), five methods, one readout-independent probe per process. Also writes the filmstrips for the
human study H2.
Grid: SD-Turbo text-embedding interpolation (start->end prompt) over L fixed latents x A levels.
Per process we train the swap-disentangled AE on the grid, inject a reversal (frame `dip` replaced by an
early level of the same latent) into held-out sequences, and repair it with
  (1) none (injected sequence as is)            (2) latent CLIP guidance on the injected frame (SD VAE latent)
  (3) reject/resample (high-level frame of a different latent)   (4) cumulative clamp on z_a
  (5) isotonic projection on z_a (ours)
Clamp/isotonic are applied as residual edits: G + sd*(D(z_a*,z_c) - D(z_a,z_c)), so detail comes from the original SD latents.
Metrics (independent probe): adjacent violation rate, recovery of the probe gap at the injected frame,
LPIPS of the repaired frame to the TRUE frame grid[l, dip] (content fidelity) and to its neighbours.
"""
import os, sys, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from diffusers import AutoPipelineForText2Image
from transformers import CLIPModel, CLIPProcessor
import lpips
from PIL import Image
DEV = "cuda"; RES = 512; L, A = 48, 8; NTEST = 8; DIPS, LO = [3, 5, 6], 1
OUT = "results/semisyn"; os.makedirs(OUT, exist_ok=True)
CM = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=DEV).view(1, 3, 1, 1)
CS = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=DEV).view(1, 3, 1, 1)
PROC = {
 "rust": ("a close-up photo of a clean shiny steel plate", "a close-up photo of a heavily rusted orange corroded steel plate",
          "shiny clean metal", "rusty corroded orange metal", "rb"),
 "copper": ("a photo of a shiny new copper statue", "a photo of a copper statue covered in green verdigris patina",
            "shiny new copper", "green verdigris patina copper", "green"),
 "rot": ("a photo of a fresh red apple on a table", "a photo of a completely rotten brown moldy decayed apple on a table",
         "a fresh red apple", "a rotten brown moldy apple", "dark"),
 "wilt": ("a photo of a fresh blooming red rose", "a photo of a dead dried wilted brown rose",
          "a fresh blooming rose", "a dead wilted dried brown rose", "dark"),
 "mold": ("a photo of a fresh slice of white bread", "a photo of a slice of bread covered in green and blue mold",
          "fresh clean bread", "moldy green bread", "green"),
 "yellowing": ("a photo of a crisp white sheet of paper on a desk", "a photo of an old yellowed aged sheet of paper on a desk",
               "crisp white paper", "old yellowed paper", "yellow"),
}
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

class AE(nn.Module):
    """attribute/content split in SD-VAE latent space: z_a scalar (global), z_c spatial map 16x8x8."""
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
    def encode(self, z):
        h = self.enc(z); return self.ha(h), self.hc(h)
    def decode(self, za, zc):
        return self.dec(torch.cat([zc, self.ea(za).view(-1, 16, 8, 8)], 1))

def pava(y):
    b = [[float(v), 1.0] for v in y]; k = 0
    while k < len(b) - 1:
        if b[k][0] <= b[k + 1][0] + 1e-9: k += 1
        else:
            v = (b[k][0] * b[k][1] + b[k + 1][0] * b[k + 1][1]) / (b[k][1] + b[k + 1][1]); b[k] = [v, b[k][1] + b[k + 1][1]]; del b[k + 1]; k = max(0, k - 1)
    o = []
    for v, w in b: o += [v] * int(round(w))
    return np.array(o[:len(y)])

def main(procs):
    pipe = AutoPipelineForText2Image.from_pretrained("stabilityai/sd-turbo", torch_dtype=torch.float32).to(DEV); pipe.set_progress_bar_config(disable=True)
    for p in list(pipe.vae.parameters()): p.requires_grad_(False)
    clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEV).eval(); cproc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    for p in clip.parameters(): p.requires_grad_(False)
    lpf = lpips.LPIPS(net="alex").to(DEV)
    sf = pipe.vae.config.scaling_factor
    vdec = lambda z: (pipe.vae.decode(z / sf, return_dict=False)[0] / 2 + 0.5).clamp(0, 1)
    def emb(p):
        ids = pipe.tokenizer(p, padding="max_length", max_length=pipe.tokenizer.model_max_length, truncation=True, return_tensors="pt").input_ids.to(DEV)
        return pipe.text_encoder(ids)[0]
    def cread(img, u):
        x = (F.interpolate(img, 224, mode="bicubic", align_corners=False) - CM) / CS
        return (F.normalize(clip.get_image_features(pixel_values=x), dim=-1) @ u).squeeze(-1)
    def lp(a, b): return float(lpf(F.interpolate(a, 256, mode="bilinear") * 2 - 1, F.interpolate(b, 256, mode="bilinear") * 2 - 1).mean())
    allres = {}
    for name in procs:
        sp, ep, cs, ce, pk = PROC[name]
        with torch.no_grad():
            e0, e1 = emb(sp), emb(ep); al = torch.linspace(0, 1, A, device=DEV)
            G = torch.zeros(L, A, 4, 64, 64, device=DEV)
            for li in range(L):
                lat = torch.randn(1, 4, 64, 64, generator=torch.Generator(DEV).manual_seed(li), device=DEV)
                for ai in range(A):
                    a = float(al[ai])
                    G[li, ai] = pipe(prompt_embeds=(1 - a) * e0 + a * e1, num_inference_steps=3, guidance_scale=0.0, latents=lat.clone(), output_type="latent").images[0]
            P = torch.stack([vdec(G[li]) for li in range(NTEST)])            # pixels of held-out sequences (NTEST,A,3,512,512)
            t = F.normalize(clip.get_text_features(**cproc(text=[cs, ce], return_tensors="pt", padding=True).to(DEV)), dim=-1); u = F.normalize(t[1] - t[0], dim=-1)
            Ptr = torch.stack([vdec(G[li]) for li in range(NTEST, NTEST + 8)])   # training noises only, for probe selection
            sel = {k: float(np.mean([spearman(np.arange(A), probe(Ptr[i], k).cpu().numpy()) for i in range(8)])) for k in PROBE_KINDS}
            pk = max(sel, key=sel.get); del Ptr
        print(name, "probe selection (train noises):", {k: round(v, 2) for k, v in sel.items()}, "->", pk, flush=True)
        mu, sd = G.mean(), G.std(); Gn = (G - mu) / sd                       # normalized latents for the AE
        tr = torch.arange(NTEST, L, device=DEV); torch.manual_seed(0); m = AE().to(DEV); opt = torch.optim.Adam(m.parameters(), 5e-4)
        for it in range(8000):
            li = tr[torch.randint(0, len(tr), (32,), device=DEV)]; ai = torch.randint(0, A, (32,), device=DEV)
            lj = tr[torch.randint(0, len(tr), (32,), device=DEV)]; aj = torch.randint(0, A, (32,), device=DEV)
            x = Gn[li, ai]; za, zc = m.encode(x); _, zc2 = m.encode(Gn[lj, aj])
            loss = F.mse_loss(m.decode(za, zc), x) + F.mse_loss(m.decode(za, zc2), Gn[lj, ai]) + 0.5 * F.mse_loss(za.squeeze(1), al[ai])
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        dec_px = lambda za, zc: vdec(m.decode(za, zc) * sd + mu)
        with torch.no_grad():
            xs = Gn[:NTEST].reshape(-1, 4, 64, 64); za, zc = m.encode(xs)
            hi = torch.ones_like(za); lo0 = torch.zeros_like(za)
            gap = float(torch.cat([probe(dec_px(hi[i:i+8], zc[i:i+8]), pk) - probe(dec_px(lo0[i:i+8], zc[i:i+8]), pk) for i in range(0, len(za), 8)]).mean())
            perm = torch.randperm(len(zc), device=DEV)
            leak = float(torch.cat([(probe(dec_px(za[i:i+8], zc[perm][i:i+8]), pk) - probe(dec_px(za[i:i+8], zc[i:i+8]), pk)).abs() for i in range(0, len(za), 8)]).mean())
            corr = float(np.corrcoef(za.squeeze(1).cpu().numpy(), al.repeat(NTEST).cpu().numpy())[0, 1])
            rec = torch.cat([dec_px(za[i:i+8], zc[i:i+8]) for i in range(0, len(za), 8)])
            ae_lp = lp(rec, P.reshape(-1, 3, RES, RES))
            pr_scale = float(probe(P[:, -1], pk).mean() - probe(P[:, 0], pk).mean())
        rows = {k: [] for k in ["none", "guidance", "resample", "clamp", "isotonic"]}; truth_back = []
        for DIP in DIPS:
          for li in range(NTEST):
            with torch.no_grad():
                zseq = Gn[li].clone(); zseq[DIP] = Gn[li, LO]
                pseq = P[li].clone(); pseq[DIP] = P[li, LO]; truth = P[li, DIP][None]
                Ginj = G[li].clone(); Ginj[DIP] = G[li, LO]
                za, zc = m.encode(zseq); z = za.squeeze(1).cpu().numpy()
                base = m.decode(za, zc)
                def dz(zz):   # residual edit: add the AE's attribute-induced change to the original SD latents
                    zt = torch.tensor(zz, device=DEV).float().unsqueeze(1)
                    return vdec(Ginj + (m.decode(zt, zc) - base) * sd)
                d_raw, d_iso, d_clp = pseq.clone(), dz(pava(z)), dz(np.maximum.accumulate(z))
                tgt = float(cread(truth, u)); r_lo = float(cread(pseq[DIP][None], u))
                ptru = probe(P[li], pk).cpu().numpy(); truth_back.append(float(ptru[DIP] < ptru[DIP - 1]))
            with torch.enable_grad():
                z0 = G[li, LO][None].clone(); zz = z0.clone().requires_grad_(True); o = torch.optim.Adam([zz], lr=0.05)
                for _ in range(150):
                    loss = (cread(vdec(zz), u) - tgt) ** 2 + 0.002 * ((zz - z0) ** 2).mean(); o.zero_grad(); loss.backward(); o.step()
            with torch.no_grad():
                xg = vdec(zz.detach()); g_read = float(cread(xg, u))
                xr = P[(li + 1) % NTEST, DIP][None]
                seqs = {"none": d_raw, "guidance": pseq.clone(), "resample": pseq.clone(), "clamp": d_clp, "isotonic": d_iso}
                seqs["guidance"][DIP] = xg[0]; seqs["resample"][DIP] = xr[0]
                p_true_px, p_inj_px = float(probe(truth, pk)), float(probe(pseq[DIP][None], pk))
                for k, s_ in seqs.items():
                    pr = probe(s_, pk).cpu().numpy()
                    row = {"dip": DIP, "li": li, "V": float(np.mean(np.diff(pr) < -0.02 * abs(pr_scale))),
                           "back": float(pr[DIP] < pr[DIP - 1]),
                           "num": float(pr[DIP] - p_inj_px), "den": float(p_true_px - p_inj_px),
                           "n_edit": int(((s_ - pseq).abs().flatten(1).amax(1) > 1e-3).sum()),
                           "lpips_src": lp(s_[DIP][None], pseq[DIP][None]), "lpips_true": lp(s_[DIP][None], truth),
                           "lpips_nb": (lp(s_[DIP][None], s_[DIP - 1][None]) + lp(s_[DIP][None], s_[DIP + 1][None])) / 2}
                    if k == "guidance": row["readout_gain"] = float((g_read - r_lo) / (tgt - r_lo + 1e-9))
                    rows[k].append(row)
                    if DIP == 5:
                        strip = torch.cat([F.interpolate(s_[i][None], 192, mode="bilinear", align_corners=False) for i in range(A)], 3)[0]
                        Image.fromarray((strip.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)).save(f"{OUT}/{name}_l{li}_{k}.png")
                if DIP == 5:
                    strip = torch.cat([F.interpolate(P[li, i][None], 192, mode="bilinear", align_corners=False) for i in range(A)], 3)[0]
                    Image.fromarray((strip.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)).save(f"{OUT}/{name}_l{li}_truth.png")
        summ = {}
        for k, v in rows.items():
            summ[k] = {mk: float(np.mean([r[mk] for r in v])) for mk in v[0] if mk not in ("dip", "li", "num", "den")}
            summ[k]["recovery"] = float(sum(r["num"] for r in v) / sum(r["den"] for r in v))
        allres[name] = {"probe": pk, "probe_selection": sel, "gap": gap, "leak": leak, "corr": corr, "ae_lpips": ae_lp, "probe_scale": pr_scale,
                        "truth_back": float(np.mean(truth_back)), "methods": summ, "per_case": rows}
        print(name, json.dumps({"probe": pk, "gap": round(gap, 4), "leak": round(leak, 4), "corr": round(corr, 3), "ae_lpips": round(ae_lp, 3), "scale": round(pr_scale, 4), "truth_back": round(float(np.mean(truth_back)), 3)}),
              {k: {mk: round(x, 3) for mk, x in v.items()} for k, v in summ.items()}, flush=True)
        json.dump(allres, open(f"{OUT}/semisyn_{'_'.join(procs)}.json", "w"), indent=1)
    print("ALLDONE")

if __name__ == "__main__":
    main(sys.argv[1:] or list(PROC))
