"""Reference cost for the guidance sweep: LPIPS and probe between plain low- and high-attribute SD 1.5 generations from the
same latent -> gsweep_ref.json."""
import json, numpy as np, torch, importlib.util
s=importlib.util.spec_from_file_location("g","guidance_sweep.py"); g=importlib.util.module_from_spec(s); s.loader.exec_module(g)
from diffusers import StableDiffusionPipeline, DDIMScheduler
import lpips, torch.nn.functional as F
DEV="cuda"
pipe=StableDiffusionPipeline.from_pretrained(g.MODEL,torch_dtype=torch.float16,safety_checker=None).to(DEV)
pipe.scheduler=DDIMScheduler.from_config(pipe.scheduler.config); pipe.set_progress_bar_config(disable=True)
lpf=lpips.LPIPS(net="alex").to(DEV)
tok=lambda s: pipe.tokenizer(s,padding="max_length",max_length=77,truncation=True,return_tensors="pt").input_ids.to(DEV)
sf=pipe.vae.config.scaling_factor
dec=lambda z:(pipe.vae.decode((z/sf).half(),return_dict=False)[0].float()/2+0.5).clamp(0,1)
out={}
with torch.no_grad():
    e0,e1,eu=[pipe.text_encoder(tok(s))[0] for s in (g.SP,g.EP,"")]
    for steps in g.STEPS:
        L,P=[],[]
        for li in range(g.NLAT):
            z=torch.randn(1,4,64,64,generator=torch.Generator(DEV).manual_seed(li),device=DEV,dtype=torch.float16)
            ims=[]
            for a in (g.A_LO,g.A_HI):
                pe=((1-a)*e0+a*e1).half()
                ims.append(dec(pipe(prompt_embeds=pe,negative_prompt_embeds=eu.half(),num_inference_steps=steps,guidance_scale=g.CFG,latents=z.clone(),output_type="latent").images.float()))
            L.append(float(lpf(ims[0]*2-1,ims[1]*2-1))); P.append(float(g.probe(ims[1])-g.probe(ims[0])))
        out[steps]={"lpips_lo_hi":float(np.mean(L)),"lpips_sd":float(np.std(L)),"probe_hi_minus_lo":float(np.mean(P))}
        print(steps,out[steps],flush=True)
json.dump(out,open("gsweep_ref.json","w"),indent=1)
print("ALLDONE")
