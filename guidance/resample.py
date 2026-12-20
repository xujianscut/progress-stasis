"""Resampling baseline on the same injected reversal (Sect. 6.2): generate candidates along the conditioning path and from
fresh seeds, and keep the first one whose readout does not fall below the previous frame. Reports the readout, the
color probe, LPIPS to the frame it replaces, and the number of tries."""
import os, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from diffusers import AutoPipelineForText2Image
from transformers import CLIPModel, CLIPProcessor
import lpips

DEV = "cuda"; WORK = "../figs"; SD_ID = "stabilityai/sd-turbo"
CM = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=DEV).view(1,3,1,1)
CS = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=DEV).view(1,3,1,1)
PROCS = [
    ("rusting_nail", "a photo of a shiny new metal nail",
     "a photo of a heavily rusted corroded orange metal nail", "shiny clean metal", "rusty corroded metal"),
    ("rotting_apple", "a photo of a fresh red apple on a table",
     "a photo of a completely rotten brown moldy decayed apple on a table",
     "a fresh ripe apple", "a rotten moldy decayed apple"),
]


class RO:
    def __init__(self, clip, u): self.clip, self.u = clip, u
    @torch.no_grad()
    def __call__(self, img):
        x = F.interpolate(img, 224, mode="bicubic", align_corners=False); x = (x-CM)/CS
        return float((F.normalize(self.clip.get_image_features(pixel_values=x), dim=-1) @ self.u).squeeze())


def txt_axis(clip, cproc, s, e):
    x = cproc(text=[s, e], return_tensors="pt", padding=True).to(DEV)
    t = F.normalize(clip.get_text_features(**x), dim=-1); return F.normalize(t[1]-t[0], dim=-1)


def emb(pipe, p):
    ids = pipe.tokenizer(p, padding="max_length", max_length=pipe.tokenizer.model_max_length,
                         truncation=True, return_tensors="pt").input_ids.to(DEV)
    return pipe.text_encoder(ids)[0]


@torch.no_grad()
def gen(pipe, e0, e1, alpha, lat):
    pe = (1-alpha)*e0 + alpha*e1
    z = pipe(prompt_embeds=pe, num_inference_steps=3, guidance_scale=0.0,
             latents=lat.clone(), output_type="latent").images
    return (pipe.vae.decode(z / pipe.vae.config.scaling_factor, return_dict=False)[0]/2+0.5).clamp(0,1)


def color_proxy(img):
    return float((img[:,0]-img[:,2]).clamp(min=0).mean())


def base_latent(pipe, seed):
    g = torch.Generator(DEV).manual_seed(seed)
    return torch.randn(1, pipe.unet.config.in_channels, 64, 64, generator=g, device=DEV)


def to_pil(t, s=128): return Image.fromarray((t[0].permute(1,2,0).cpu().numpy()*255).astype("uint8")).resize((s,s))


def main():
    pipe = AutoPipelineForText2Image.from_pretrained(SD_ID, torch_dtype=torch.float32).to(DEV)
    pipe.set_progress_bar_config(disable=True)
    clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEV).eval()
    cproc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    lpf = lpips.LPIPS(net="alex").to(DEV)
    N, LO, HI = 10, 3, 8
    alphas = np.linspace(0, 1, N)
    for name, sp, ep, cs, ce in PROCS:
        u = txt_axis(clip, cproc, cs, ce); ro = RO(clip, u)
        e0, e1 = emb(pipe, sp), emb(pipe, ep)
        lat0 = base_latent(pipe, 0)
        imgs = [gen(pipe, e0, e1, a, lat0) for a in alphas]
        a = np.array([ro(im) for im in imgs]); cp = np.array([color_proxy(im) for im in imgs])
        a_prev = a[HI-1]                                   # monotone floor to beat
        clean8 = imgs[HI]
        # inject: frame HI := frame LO (clean metal) -> big visible reversal
        inj = imgs[LO]; a_inj = a[LO]; cp_inj = cp[LO]
        print(f"### {name}: neighbour a[{HI-1}]={a_prev:+.3f} cp={cp[HI-1]:.3f} | injected(low) a={a_inj:+.3f} cp={cp_inj:.3f}")
        # REJECTION: scan alpha forward on shared latent (identity-preserving) then fresh seeds
        cands = [("lat0", s, a_c) for s, a_c in [(0, alphas[HI]+d) for d in np.linspace(0, 1-alphas[HI], 5)]]
        tries, chosen = 0, None
        # (a) shared-latent, increasing alpha
        for d in np.linspace(0, 1-alphas[HI], 6):
            ac = min(1.0, alphas[HI]+d); tries += 1
            im = gen(pipe, e0, e1, ac, lat0); av = ro(im)
            if av >= a_prev - 0.003:
                chosen = ("shared-lat, a=%.2f" % ac, im, av, color_proxy(im)); break
        # (b) fallback: fresh seeds at intended alpha
        if chosen is None:
            for sd in [1, 2, 3, 4]:
                tries += 1
                im = gen(pipe, e0, e1, alphas[HI], base_latent(pipe, sd)); av = ro(im)
                if av >= a_prev - 0.003:
                    chosen = ("fresh-seed %d" % sd, im, av, color_proxy(im)); break
        if chosen is None:
            print("    [rejection FAILED to find monotone real sample in budget]"); continue
        desc, gimg, ag, cpg = chosen
        lp_id = float(lpf(gimg*2-1, clean8*2-1))          # vs the correct clean frame 8 (identity)
        lp_inj = float(lpf(gimg*2-1, inj*2-1))
        real = (ag >= a_prev - 0.01) and (cpg > 0.6*cp[HI])   # color ~ genuine rusted level
        print(f"    REJECT [{desc}] in {tries} tries: readout {a_inj:+.3f}->{ag:+.3f} | "
              f"COLOR {cp_inj:.3f}->{cpg:.3f} (neighbour cp={cp[HI]:.3f}) | LPIPS vs_clean8={lp_id:.3f} "
              f"=> {'REAL correction' if real else 'insufficient'}")
        # montage: neighbour7 | injected-low | GRADIENT-gamed(from stress, regen quick) | REJECTED | neighbour9
        strip = Image.new("RGB", (128*4, 128))
        for i, p in enumerate([to_pil(imgs[HI-1]), to_pil(inj), to_pil(gimg), to_pil(imgs[HI+1])]):
            strip.paste(p, (i*128, 0))
        strip.save(os.path.join(WORK, f"reject_{name}.png"))
        print(f"    [montage reject_{name}.png: neighbour7 | injected-low | REJECTED-sample | neighbour9]\n")


if __name__ == "__main__":
    main()
