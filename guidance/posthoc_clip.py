"""Post-hoc latent guidance toward a CLIP readout on an injected reversal (Sect. 6.2, Fig. 5 and left of Fig. 6).
A late frame's latent is replaced by an early, low-attribute one and then optimized toward the isotonic readout
target at two strengths. Scored with measures that do not use the guided readout: an orange-blue color probe and LPIPS."""
import os, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from diffusers import AutoPipelineForText2Image
from transformers import CLIPModel, CLIPProcessor
import lpips

DEV = "cuda"; WORK = "../figs"; SD_ID = "stabilityai/sd-turbo"
CM = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=DEV).view(1, 3, 1, 1)
CS = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=DEV).view(1, 3, 1, 1)

PROCS = [
    ("rusting_nail", "a photo of a shiny new metal nail",
     "a photo of a heavily rusted corroded orange metal nail", "shiny clean metal", "rusty corroded metal"),
    ("rotting_apple", "a photo of a fresh red apple on a table",
     "a photo of a completely rotten brown moldy decayed apple on a table",
     "a fresh ripe apple", "a rotten moldy decayed apple"),
]


def pava(y):
    b = [[float(v), 1.0] for v in y]; k = 0
    while k < len(b) - 1:
        if b[k][0] <= b[k + 1][0] + 1e-12: k += 1
        else:
            v = (b[k][0]*b[k][1] + b[k+1][0]*b[k+1][1]) / (b[k][1]+b[k+1][1])
            b[k] = [v, b[k][1]+b[k+1][1]]; del b[k+1]; k = max(0, k-1)
    out = []
    for v, w in b: out += [v]*int(round(w))
    return np.array(out[:len(y)])


class RO:
    def __init__(self, clip, u): self.clip, self.u = clip, u
    def __call__(self, img):
        x = F.interpolate(img, 224, mode="bicubic", align_corners=False); x = (x - CM) / CS
        f = F.normalize(self.clip.get_image_features(pixel_values=x), dim=-1)
        return (f @ self.u).squeeze()


def txt_axis(clip, cproc, s, e):
    x = cproc(text=[s, e], return_tensors="pt", padding=True).to(DEV)
    t = F.normalize(clip.get_text_features(**x), dim=-1)
    return F.normalize(t[1] - t[0], dim=-1)


@torch.no_grad()
def gen_latents(pipe, sp, ep, N, seed):
    tok, te = pipe.tokenizer, pipe.text_encoder
    def emb(p):
        ids = tok(p, padding="max_length", max_length=tok.model_max_length, truncation=True,
                  return_tensors="pt").input_ids.to(DEV)
        return te(ids)[0]
    e0, e1 = emb(sp), emb(ep)
    g = torch.Generator(DEV).manual_seed(seed)
    lat0 = torch.randn(1, pipe.unet.config.in_channels, 64, 64, generator=g, device=DEV)
    return [pipe(prompt_embeds=(1-a)*e0 + a*e1, num_inference_steps=3, guidance_scale=0.0,
                 latents=lat0.clone(), output_type="latent").images.detach() for a in np.linspace(0,1,N)]


def decode(pipe, z):
    return (pipe.vae.decode(z / pipe.vae.config.scaling_factor, return_dict=False)[0] / 2 + 0.5).clamp(0, 1)


def color_proxy(img):   # CLIP-free: orange-brown chroma (rust/rot) = mean relu(R-B)
    r, b = img[:, 0], img[:, 2]
    return float((r - b).clamp(min=0).mean())


def guide(pipe, ro, z_init, target, lam, steps, lr):
    z = z_init.clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=lr); tgt = torch.tensor(float(target), device=DEV)
    for _ in range(steps):
        opt.zero_grad(); img = decode(pipe, z); a = ro(img)
        (((a - tgt) ** 2) + lam * ((z - z_init) ** 2).mean()).backward(); opt.step()
    with torch.no_grad():
        img = decode(pipe, z)
    return z.detach(), img.detach()


def to_pil(t, s=128): return Image.fromarray((t[0].permute(1,2,0).cpu().numpy()*255).astype("uint8")).resize((s,s))


def main():
    pipe = AutoPipelineForText2Image.from_pretrained(SD_ID, torch_dtype=torch.float32).to(DEV)
    pipe.set_progress_bar_config(disable=True)
    clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEV).eval()
    for p in clip.parameters(): p.requires_grad_(False)
    cproc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    lpf = lpips.LPIPS(net="alex").to(DEV)
    for p in lpf.parameters(): p.requires_grad_(False)

    N, LO, HI = 10, 3, 8
    REG = {"weak": (0.05, 40, 0.04), "strong": (0.002, 150, 0.05)}
    print(f"[stress] inject z[{HI}]:=z[{LO}] (big visible reversal), guide to isotonic target\n")
    for name, sp, ep, cs, ce in PROCS:
        u = txt_axis(clip, cproc, cs, ce); ro = RO(clip, u)
        zs = gen_latents(pipe, sp, ep, N, 0)
        with torch.no_grad():
            imgs = [decode(pipe, z) for z in zs]
            a = np.array([float(ro(im)) for im in imgs])
            cp = np.array([color_proxy(im) for im in imgs])
        # inject big violation at HI
        zs_inj = list(zs); zs_inj[HI] = zs[LO].clone()
        with torch.no_grad():
            img_inj = decode(pipe, zs_inj[HI]); a_inj = float(ro(img_inj)); cp_inj = color_proxy(img_inj)
        a2 = a.copy(); a2[HI] = a_inj
        target = pava(a2)[HI]                       # isotonic pulls the injected dip up to neighbours
        print(f"### {name}: clean a[{HI}]={a[HI]:+.3f} cp={cp[HI]:.3f} | injected a={a_inj:+.3f} "
              f"cp={cp_inj:.3f} | target={target:+.3f}  (neighbours a[{HI-1}]={a[HI-1]:+.3f} a[{HI+1}]={a[HI+1]:+.3f})")
        panels = [to_pil(imgs[HI-1]), to_pil(img_inj)]
        for reg, (lam, steps, lr) in REG.items():
            _, gimg = guide(pipe, ro, zs_inj[HI], target, lam, steps, lr)
            with torch.no_grad():
                ag = float(ro(gimg)); cpg = color_proxy(gimg)
                lp_vs_inj = float(lpf(gimg*2-1, img_inj*2-1))
                lp_vs_clean = float(lpf(gimg*2-1, imgs[HI]*2-1))
            dclip = ag - a_inj; dcp = cpg - cp_inj
            verdict = "REAL" if (dclip > 0.03 and dcp > 0.02 and lp_vs_inj > 0.05) else \
                      ("GAMED" if (dclip > 0.03 and dcp < 0.01) else "weak/none")
            print(f"    [{reg:>6}] guideCLIP {a_inj:+.3f}->{ag:+.3f} (Δ{dclip:+.3f}) | "
                  f"COLOR {cp_inj:.3f}->{cpg:.3f} (Δ{dcp:+.3f}) | LPIPS vs_inj={lp_vs_inj:.3f} "
                  f"vs_clean={lp_vs_clean:.3f}  => {verdict}")
            panels.append(to_pil(gimg))
        panels.append(to_pil(imgs[HI+1]))
        strip = Image.new("RGB", (128*len(panels), 128))
        for i, p in enumerate(panels): strip.paste(p, (i*128, 0))
        strip.save(os.path.join(WORK, f"stress_{name}.png"))
        print(f"    [montage: neighbour{HI-1} | injected-low | guided-weak | guided-strong | neighbour{HI+1}]\n")



if __name__ == "__main__":
    main()
