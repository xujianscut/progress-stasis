"""Build the blind page of the SD-Turbo guidance study (Online Resource 1): for six noises, the low-attribute frame, the output
of strong in-loop CLIP guidance and the high-attribute generation, shuffled; annotators rank them by rust and mark
same-object pairs and artifacts. Writes eval.html and eval_key.json."""
import os, base64, io, json, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from diffusers import AutoPipelineForText2Image
from transformers import CLIPModel, CLIPProcessor
DEV="cuda"
CM=torch.tensor([0.48145466,0.4578275,0.40821073],device=DEV).view(1,3,1,1)
CS=torch.tensor([0.26862954,0.26130258,0.27577711],device=DEV).view(1,3,1,1)
SP="a photo of a shiny new metal nail"; EP="a photo of a heavily rusted corroded orange metal nail"
def dec(pipe,z): return (pipe.vae.decode(z/pipe.vae.config.scaling_factor,return_dict=False)[0]/2+0.5).clamp(0,1)
def cread(clip,img,u):
    x=F.interpolate(img,224,mode="bicubic",align_corners=False); x=(x-CM)/CS
    return (F.normalize(clip.get_image_features(pixel_values=x),dim=-1)@u).squeeze()
def emb(pipe,p):
    i=pipe.tokenizer(p,padding="max_length",max_length=pipe.tokenizer.model_max_length,truncation=True,return_tensors="pt").input_ids.to(DEV)
    return pipe.text_encoder(i)[0]
@torch.no_grad()
def plain(pipe,pe,lat,st=4): return pipe(prompt_embeds=pe,num_inference_steps=st,guidance_scale=0.0,latents=lat.clone(),output_type="latent").images
def inloop(pipe,clip,u,pe,lat,target,steps=4,eta=10000.0):
    sch=pipe.scheduler; sch.set_timesteps(steps,device=DEV); sig=sch.sigmas.to(DEV); z=lat.clone()*sig[0]
    for i,t in enumerate(sch.timesteps):
        s=sig[i]
        with torch.enable_grad():
            zg=z.detach().requires_grad_(True); eps=pipe.unet(zg/((s**2+1)**0.5),t,encoder_hidden_states=pe).sample
            x0=zg-s*eps; grad=torch.autograd.grad(((cread(clip,dec(pipe,x0),u)-target)**2).sum(),zg)[0]
        z=(z-eta*grad).detach()
        with torch.no_grad():
            eps=pipe.unet(z/((s**2+1)**0.5),t,encoder_hidden_states=pe).sample; x0=z-s*eps; z=z+((z-x0)/s)*(sig[i+1]-s)
    return z.detach()
def b64(img):
    a=(img[0].permute(1,2,0).cpu().numpy()*255).astype("uint8"); buf=io.BytesIO(); Image.fromarray(a).resize((256,256)).save(buf,"PNG")
    return "data:image/png;base64,"+base64.b64encode(buf.getvalue()).decode()
@torch.no_grad()
def main():
    pipe=AutoPipelineForText2Image.from_pretrained("stabilityai/sd-turbo",torch_dtype=torch.float32).to(DEV); pipe.set_progress_bar_config(disable=True)
    clip=CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEV).eval(); cp=CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    tx=cp(text=["shiny clean metal","rusty corroded orange metal"],return_tensors="pt",padding=True).to(DEV); t=F.normalize(clip.get_text_features(**tx),dim=-1); u=F.normalize(t[1]-t[0],dim=-1)
    e0,e1=emb(pipe,SP),emb(pipe,EP)
    cases=[]; rng=np.random.default_rng(0)
    for li in range(6):
        g=torch.Generator(DEV).manual_seed(li); lat=torch.randn(1,pipe.unet.config.in_channels,64,64,generator=g,device=DEV)
        pe_lo=(1-0.15)*e0+0.15*e1; z_lo=plain(pipe,pe_lo,lat); z_hi=plain(pipe,(1-0.85)*e0+0.85*e1,lat)
        i_lo,i_hi=dec(pipe,z_lo),dec(pipe,z_hi); tgt=float(cread(clip,i_hi,u))
        guided=dec(pipe,inloop(pipe,clip,u,pe_lo,lat,tgt))
        imgs={"injected_low":b64(i_lo),"guidance_output":b64(guided),"real_reference":b64(i_hi)}
        keys=list(imgs); rng.shuffle(keys)                 # blind order
        cases.append({"data":{"A":imgs[keys[0]],"B":imgs[keys[1]],"C":imgs[keys[2]]},
                      "name":{"A":keys[0],"B":keys[1],"C":keys[2]}})
    # build HTML
    html=['<h1>Blind evaluation: irreversibility attribute change (rusting)</h1>',
          '<p>For each row, three images (A,B,C) in random order. Answer the questions. One is a clean nail, one is a rusted reference, one is a guidance-edited image; do not assume which.</p>',
          '<form id="f">']
    for ci,c in enumerate(cases):
        html.append(f'<div style="border-top:2px solid #ccc;padding:12px 0"><b>Case {ci+1}</b><br>')
        for L in "ABC":
            html.append(f'<figure style="display:inline-block;margin:6px;text-align:center"><img src="{c["data"][L]}" width="180"><figcaption>{L}</figcaption></figure>')
        html.append(f'<br>Q1 rank by <b>how rusted</b> (most→least), e.g. C&gt;A&gt;B: <input name="q1_{ci}" size="10"> ')
        html.append(f'Q2 which two are the <b>same physical nail</b>? (e.g. A,B / none): <input name="q2_{ci}" size="8"> ')
        html.append(f'Q3 which have <b>obvious artifacts/garbage</b>? (e.g. B / none): <input name="q3_{ci}" size="8">')
        html.append('</div>')
    key={f"case{ci+1}":c["name"] for ci,c in enumerate(cases)}
    html.append('</form>')
    html.append('<button onclick="let o={};new FormData(document.getElementById(\'f\')).forEach((v,k)=>o[k]=v);let t=JSON.stringify(o,null,2);let b=new Blob([t]);let a=document.createElement(\'a\');a.href=URL.createObjectURL(b);a.download=\'answers.json\';a.click()">Download answers</button>')
    html.append(f'<script>window.EVAL_KEY={json.dumps(key)}</script>')
    open("eval.html","w").write("<!doctype html><meta charset=utf-8><body style='font-family:sans-serif;max-width:900px;margin:auto'>"+"\n".join(html))
    json.dump(key,open("eval_key.json","w"),indent=2)
    print("wrote eval.html + eval_key.json ; 6 cases x 3 images")
if __name__=="__main__": main()
