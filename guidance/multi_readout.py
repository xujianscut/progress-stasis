"""Post-hoc guidance against five frozen readouts (right of Fig. 6): CLIP direction, paraphrased CLIP direction, a learned
CNN attribute regressor, a noise-augmented regressor, and an ensemble. Each is scored by the same color probe."""
import os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from diffusers import AutoPipelineForText2Image
from transformers import CLIPModel, CLIPProcessor
DEV="cuda"; FIG="../figs"
CM=torch.tensor([0.48145466,0.4578275,0.40821073],device=DEV).view(1,3,1,1)
CS=torch.tensor([0.26862954,0.26130258,0.27577711],device=DEV).view(1,3,1,1)
SP="a photo of a shiny new metal nail"; EP="a photo of a heavily rusted corroded orange metal nail"
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":130,"savefig.bbox":"tight"})

def probe(img): return (img[:,0]-img[:,2]).clamp(min=0).flatten(1).mean(1)   # CLIP-free

class Reg(nn.Module):
    def __init__(self):
        super().__init__()
        self.n=nn.Sequential(nn.Conv2d(3,32,4,2,1),nn.SiLU(),nn.Conv2d(32,64,4,2,1),nn.SiLU(),
                             nn.Conv2d(64,64,4,2,1),nn.SiLU(),nn.AdaptiveAvgPool2d(4),nn.Flatten(),
                             nn.Linear(64*16,64),nn.SiLU(),nn.Linear(64,1))
    def forward(self,x): return self.n(F.interpolate(x,128,mode="bilinear",align_corners=False)).squeeze(1)

@torch.no_grad()
def build(pipe,L=24,A=8):
    tok,te=pipe.tokenizer,pipe.text_encoder
    def emb(p):
        i=tok(p,padding="max_length",max_length=tok.model_max_length,truncation=True,return_tensors="pt").input_ids.to(DEV)
        return te(i)[0]
    e0,e1=emb(SP),emb(EP); al=np.linspace(0,1,A); X=[];Y=[];Z=[]
    for li in range(L):
        g=torch.Generator(DEV).manual_seed(li); lat=torch.randn(1,pipe.unet.config.in_channels,64,64,generator=g,device=DEV)
        for ai,a in enumerate(al):
            z=pipe(prompt_embeds=(1-a)*e0+a*e1,num_inference_steps=3,guidance_scale=0.0,latents=lat.clone(),output_type="latent").images
            X.append(z.detach()); Y.append(float(a)); Z.append((li,ai))
    return torch.cat(X),torch.tensor(Y,device=DEV),Z

def decode(pipe,z): return (pipe.vae.decode(z/pipe.vae.config.scaling_factor,return_dict=False)[0]/2+0.5).clamp(0,1)

def train_reg(reg,pipe,Zl,Y,noise=0.0,iters=800):
    opt=torch.optim.Adam(reg.parameters(),1e-3)
    with torch.no_grad(): imgs=torch.cat([decode(pipe,Zl[i:i+8]) for i in range(0,len(Zl),8)])
    with torch.enable_grad():
        for it in range(iters):
            idx=torch.randint(0,len(imgs),(32,),device=DEV); x=imgs[idx]
            if noise>0: x=(x+noise*torch.randn_like(x)).clamp(0,1)
            loss=F.mse_loss(reg(x),Y[idx]); opt.zero_grad(); loss.backward(); opt.step()
    return reg

def clip_axis(clip,cproc,s,e):
    x=cproc(text=[s,e],return_tensors="pt",padding=True).to(DEV)
    t=F.normalize(clip.get_text_features(**x),dim=-1); return F.normalize(t[1]-t[0],dim=-1)
def clip_read(clip,img,u):
    x=F.interpolate(img,224,mode="bicubic",align_corners=False); x=(x-CM)/CS
    return (F.normalize(clip.get_image_features(pixel_values=x),dim=-1)@u).squeeze()

def guide(pipe,readout,z0,target,steps=150,lam=0.002,lr=0.05):
    with torch.enable_grad():
        z=z0.clone().detach().requires_grad_(True); opt=torch.optim.Adam([z],lr=lr)
        tg=torch.tensor(float(target),device=DEV)
        for _ in range(steps):
            opt.zero_grad(); img=decode(pipe,z)
            (( readout(img)-tg)**2+lam*((z-z0)**2).mean()).backward(); opt.step()
    with torch.no_grad(): return decode(pipe,z).detach()

@torch.no_grad()
def main():
    pipe=AutoPipelineForText2Image.from_pretrained("stabilityai/sd-turbo",torch_dtype=torch.float32).to(DEV)
    pipe.set_progress_bar_config(disable=True)
    clip=CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEV).eval()
    cproc=CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    print("[build SD grid]"); Zl,Y,meta=build(pipe)
    A=8; idx=lambda li,ai: li*A+ai
    reg=Reg().to(DEV);  train_reg(reg,pipe,Zl,Y,noise=0.0)
    regr=Reg().to(DEV); train_reg(regr,pipe,Zl,Y,noise=0.08)      # noise-augmented (more robust)
    u1=clip_axis(clip,cproc,"shiny clean metal","rusty corroded orange metal")
    u2=clip_axis(clip,cproc,"new polished metal surface","oxidized rusty corroded surface")
    READOUTS={
      "CLIP-B/32 dir":      lambda im: clip_read(clip,im,u1),
      "CLIP paraphrase":    lambda im: clip_read(clip,im,u2),
      "learned regressor":  lambda im: reg(im).squeeze(),
      "robust regressor":   lambda im: regr(im).squeeze(),
      "ensemble(1+2+3)":    lambda im: (clip_read(clip,im,u1)+clip_read(clip,im,u2)+reg(im).squeeze())/3,
    }
    rows={k:{"rg":[],"pg":[]} for k in READOUTS}
    for li in range(6):
        z_hi=Zl[idx(li,6)][None]; z_lo=Zl[idx(li,1)][None]          # ideal vs injected-low
        img_hi=decode(pipe,z_hi); img_lo=decode(pipe,z_lo)
        p_hi=float(probe(img_hi)); p_lo=float(probe(img_lo))
        for k,g in READOUTS.items():
            t_hi=float(g(img_hi)); t_lo=float(g(img_lo))
            out=guide(pipe,g,z_lo,t_hi)
            rg=(float(g(out))-t_lo)/(t_hi-t_lo+1e-9)                # readout gain (1=hit ideal)
            pg=(float(probe(out))-p_lo)/(p_hi-p_lo+1e-9)            # independent probe gain
            rows[k]["rg"].append(np.clip(rg,-1,2)); rows[k]["pg"].append(np.clip(pg,-1,2))
        print(f"  seq {li} done",flush=True)
    print("\n=== FIVE frozen readouts, same guidance, same independent probe (6 sequences) ===")
    print("{:>20s} {:>12s} {:>16s} {:>8s}".format("readout","readout gain","indep-probe gain","verdict"))
    RG=[];PG=[]
    for k,v in rows.items():
        rg=np.mean(v["rg"]); pg=np.mean(v["pg"]); RG.append(rg); PG.append(pg)
        vd="GAMED" if (rg>0.5 and pg<0.25) else ("real" if pg>0.5 else "partial")
        print("{:>20s} {:>12.2f} {:>16.2f} {:>8s}".format(k,rg,pg,vd))
    fig,ax=plt.subplots(figsize=(7,3.6)); x=np.arange(len(rows)); w=0.36
    ax.bar(x-w/2,RG,w,label="readout gain",color="#8e44ad"); ax.bar(x+w/2,PG,w,label="independent probe gain",color="#27ae60")
    ax.axhline(1.0,ls="--",c="#777",lw=1); ax.set_xticks(x); ax.set_xticklabels(list(rows.keys()),rotation=18,ha="right",fontsize=9)
    ax.set_ylabel("fraction of gap to ideal"); ax.set_title("Every frozen readout is gamed: score $\\uparrow$, attribute flat",fontsize=11)
    ax.legend(fontsize=9); fig.tight_layout(); fig.savefig(f"{FIG}/fig_multireadout.pdf"); plt.close(fig)
    print(" saved fig_multireadout.pdf")

if __name__=="__main__": main()
