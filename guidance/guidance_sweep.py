"""
In-loop readout guidance on a STANDARD multi-step diffusion model.
Base: Stable Diffusion v1.5, DDIM, 25 and 50 steps, classifier-free guidance 7.5, 512x512.
Readouts: CLIP ViT-B/32 directional score, a learned CNN attribute regressor, and a noise-augmented
("robust") regressor, both trained on plain SD1.5 graded images. Guidance: at every reverse step the
readout loss on the decoded x0-prediction is back-propagated through UNet+VAE+readout to z_t, and z_t is
moved by a normalized gradient step of size eta*sqrt(1-abar_t). 6 strengths x 2 step budgets x 3
readouts = 36 settings, 8 initial latents each. Reports readout gain, independent-probe gain (mean
orange-blue chroma), LPIPS to the plain low-attribute generation. Saves gsweep_v2.json + example images.
"""
import os, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from diffusers import StableDiffusionPipeline, DDIMScheduler
from transformers import CLIPModel
import lpips
from PIL import Image
DEV = "cuda"; OUT = "gsweep_imgs"; os.makedirs(OUT, exist_ok=True)
MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"; CFG = 7.5; NLAT = 8
ETAS = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05]; STEPS = [25, 50]
CM = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=DEV).view(1, 3, 1, 1)
CS = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=DEV).view(1, 3, 1, 1)
SP = "a close-up photo of a clean shiny steel plate"; EP = "a close-up photo of a heavily rusted orange corroded steel plate"
A_LO, A_HI = 0.15, 0.85

def probe(img): return (img[:, 0] - img[:, 2]).clamp(min=0).flatten(1).mean(1)

class Reg(nn.Module):
    def __init__(s):
        super().__init__()
        s.n = nn.Sequential(nn.Conv2d(3, 32, 4, 2, 1), nn.SiLU(), nn.Conv2d(32, 64, 4, 2, 1), nn.SiLU(), nn.Conv2d(64, 64, 4, 2, 1), nn.SiLU(),
                            nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Linear(64 * 16, 64), nn.SiLU(), nn.Linear(64, 1))
    def forward(s, x): return s.n(F.interpolate(x, 128, mode="bilinear", align_corners=False)).squeeze(1)

def main():
    pipe = StableDiffusionPipeline.from_pretrained(MODEL, torch_dtype=torch.float16, safety_checker=None).to(DEV)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config); pipe.set_progress_bar_config(disable=True)
    for p in list(pipe.unet.parameters()) + list(pipe.vae.parameters()) + list(pipe.text_encoder.parameters()): p.requires_grad_(False)
    clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEV).eval()
    for p in clip.parameters(): p.requires_grad_(False)
    lpf = lpips.LPIPS(net="alex").to(DEV)
    tok = lambda s: pipe.tokenizer(s, padding="max_length", max_length=pipe.tokenizer.model_max_length, truncation=True, return_tensors="pt").input_ids.to(DEV)
    with torch.no_grad():
        e0, e1, eu = [pipe.text_encoder(tok(s))[0] for s in (SP, EP, "")]
        tt = F.normalize(clip.get_text_features(input_ids=torch.cat([pipe.tokenizer([SP], padding="max_length", max_length=77, return_tensors="pt").input_ids,
                                                                     pipe.tokenizer([EP], padding="max_length", max_length=77, return_tensors="pt").input_ids]).to(DEV)), dim=-1)
    u = F.normalize(tt[1] - tt[0], dim=-1)
    sf = pipe.vae.config.scaling_factor
    dec = lambda z: (pipe.vae.decode((z / sf).half(), return_dict=False)[0].float() / 2 + 0.5).clamp(0, 1)
    def cread(img):
        x = (F.interpolate(img, 224, mode="bicubic", align_corners=False) - CM) / CS
        return (F.normalize(clip.get_image_features(pixel_values=x), dim=-1) @ u).squeeze(-1)
    def lat(i):
        return torch.randn(1, 4, 64, 64, generator=torch.Generator(DEV).manual_seed(i), device=DEV, dtype=torch.float16)
    @torch.no_grad()
    def plain(a, z, steps):
        pe = ((1 - a) * e0 + a * e1).half()
        return pipe(prompt_embeds=pe, negative_prompt_embeds=eu.half(), num_inference_steps=steps, guidance_scale=CFG,
                    latents=z.clone(), output_type="latent").images.float()
    def eps_cfg(z, t, pe):
        e = pipe.unet(torch.cat([z, z]).half(), t, encoder_hidden_states=torch.cat([eu, pe]).half()).sample.float()
        return e[:1] + CFG * (e[1:] - e[:1])
    def inloop(readout, a, z0, target, steps, eta):
        sch = pipe.scheduler; sch.set_timesteps(steps, device=DEV); pe = ((1 - a) * e0 + a * e1)
        z = z0.float() * sch.init_noise_sigma
        for t in sch.timesteps:
            ab = sch.alphas_cumprod[t].to(DEV).float()
            with torch.enable_grad():
                zg = z.detach().requires_grad_(True); e = eps_cfg(zg, t, pe)
                x0 = (zg - (1 - ab).sqrt() * e) / ab.sqrt()
                loss = ((readout(dec(x0)) - target) ** 2).sum(); g = torch.autograd.grad(loss, zg)[0]
            z = (z - eta * (1 - ab).sqrt() * g / (g.std() + 1e-8)).detach()
            with torch.no_grad(): z = sch.step(eps_cfg(z, t, pe), t, z).prev_sample.float()
        return z
    # train learned / robust regressors on plain graded SD1.5 images (held-out latents 100..)
    res = {"config": {"model": MODEL, "scheduler": "DDIM", "cfg": CFG, "res": 512, "etas": ETAS, "steps": STEPS, "nlat": NLAT}, "rows": []}
    for steps in STEPS:
        imgs, Y = [], []
        with torch.no_grad():
            for li in range(100, 112):
                for a in np.linspace(0, 1, 6):
                    imgs.append(F.interpolate(dec(plain(float(a), lat(li), steps)), 256, mode="bilinear", align_corners=False)); Y.append(float(a))
        imgs = torch.cat(imgs); Y = torch.tensor(Y, device=DEV)
        regs = {}
        for name, nz in [("learned regressor", 0.0), ("robust regressor", 0.08)]:
            torch.manual_seed(0); r = Reg().to(DEV); opt = torch.optim.Adam(r.parameters(), 1e-3)
            for _ in range(1200):
                idx = torch.randint(0, len(imgs), (32,), device=DEV); x = imgs[idx]
                if nz > 0: x = (x + nz * torch.randn_like(x)).clamp(0, 1)
                F.mse_loss(r(x), Y[idx]).backward(); opt.step(); opt.zero_grad()
            r.eval(); [p.requires_grad_(False) for p in r.parameters()]; regs[name] = r
        READS = {"CLIP directional": cread, **regs}
        base = {}
        with torch.no_grad():
            for li in range(NLAT):
                i_lo, i_hi = dec(plain(A_LO, lat(li), steps)), dec(plain(A_HI, lat(li), steps)); base[li] = (i_lo, i_hi)
        for rn, rf in READS.items():
            for eta in ETAS:
                rg, pg, fd = [], [], []
                for li in range(NLAT):
                    i_lo, i_hi = base[li]
                    with torch.no_grad(): tgt = float(rf(i_hi)); g_lo = float(rf(i_lo)); p_lo, p_hi = float(probe(i_lo)), float(probe(i_hi))
                    out = dec(inloop(rf, A_LO, lat(li), tgt, steps, eta)).detach()
                    with torch.no_grad():
                        rg.append(float(np.clip((float(rf(out)) - g_lo) / (tgt - g_lo + 1e-9), -1, 2)))
                        pg.append(float(np.clip((float(probe(out)) - p_lo) / (p_hi - p_lo + 1e-9), -1, 2)))
                        fd.append(float(lpf(out * 2 - 1, i_lo * 2 - 1)))
                    if li == 0:
                        Image.fromarray((torch.cat([i_lo, out, i_hi], 3)[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)).save(f"{OUT}/{rn.split()[0]}_eta{eta}_s{steps}.jpg")
                row = {"readout": rn, "eta": eta, "steps": steps, "readout_gain": float(np.mean(rg)), "probe_gain": float(np.mean(pg)),
                       "probe_gain_sd": float(np.std(pg)), "lpips": float(np.mean(fd))}
                res["rows"].append(row); print(row, flush=True)
                json.dump(res, open("gsweep_v2.json", "w"), indent=1)
    print("ALLDONE")

if __name__ == "__main__":
    main()
