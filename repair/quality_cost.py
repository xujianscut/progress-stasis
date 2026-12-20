"""Cost of encoding and decoding every frame (Sect. 7.5) on 24 SD sequences: LPIPS and PSNR to the original, adjacent-frame LPIPS,
net drift from the first frame, and a Frechet distance on CLIP features, for plain reconstruction and the monotone track."""
import os, sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from scipy.linalg import sqrtm
from diffusers import AutoPipelineForText2Image
from transformers import CLIPModel, CLIPProcessor
import lpips
DEV="cuda"; RES=128; L,A=24,8
SP="a photo of a shiny new metal nail"; EP="a photo of a heavily rusted corroded orange metal nail"
CM=torch.tensor([0.48145466,0.4578275,0.40821073],device=DEV).view(1,3,1,1)
CS=torch.tensor([0.26862954,0.26130258,0.27577711],device=DEV).view(1,3,1,1)

class AE(nn.Module):
    def __init__(self,zc=16):
        super().__init__(); ch=[3,32,64,128,128]; e=[]
        for i in range(4): e+=[nn.Conv2d(ch[i],ch[i+1],4,2,1),nn.SiLU()]
        self.enc=nn.Sequential(*e,nn.Flatten()); self.fd=128*8*8
        self.head=nn.Linear(self.fd,1+zc); self.din=nn.Linear(1+zc,self.fd)
        d=[128,128,64,32,3]; dd=[]
        for i in range(4): dd+=[nn.ConvTranspose2d(d[i],d[i+1],4,2,1), nn.SiLU() if i<3 else nn.Sigmoid()]
        self.dec=nn.Sequential(*dd)
    def encode(self,x): h=self.head(self.enc(x)); return h[:,:1],h[:,1:]
    def decode(self,za,zc): return self.dec(self.din(torch.cat([za,zc],1)).view(-1,128,8,8))
def pava(y):
    b=[[float(v),1.0] for v in y]; k=0
    while k<len(b)-1:
        if b[k][0]<=b[k+1][0]+1e-9: k+=1
        else:
            v=(b[k][0]*b[k][1]+b[k+1][0]*b[k+1][1])/(b[k][1]+b[k+1][1]); b[k]=[v,b[k][1]+b[k+1][1]]; del b[k+1]; k=max(0,k-1)
    o=[]
    for v,w in b: o+=[v]*int(round(w))
    return np.array(o[:len(y)])
@torch.no_grad()
def grid(pipe):
    tok,te=pipe.tokenizer,pipe.text_encoder
    def emb(p):
        i=tok(p,padding="max_length",max_length=tok.model_max_length,truncation=True,return_tensors="pt").input_ids.to(DEV)
        return te(i)[0]
    e0,e1=emb(SP),emb(EP); al=np.linspace(0,1,A); g=torch.zeros(L,A,3,RES,RES,device=DEV)
    for li in range(L):
        gg=torch.Generator(DEV).manual_seed(li); lat=torch.randn(1,pipe.unet.config.in_channels,64,64,generator=gg,device=DEV)
        for ai,a in enumerate(al):
            im=pipe(prompt_embeds=(1-a)*e0+a*e1,num_inference_steps=3,guidance_scale=0.0,latents=lat.clone()).images[0]
            t=torch.tensor(np.array(im),device=DEV).permute(2,0,1).float()/255.
            g[li,ai]=F.interpolate(t[None],RES,mode="bilinear",align_corners=False)[0]
    return g,torch.tensor(al,device=DEV).float()
def train(m,g,al,iters=4000):
    opt=torch.optim.Adam(m.parameters(),1.5e-3)
    with torch.enable_grad():
        for it in range(iters):
            li=torch.randint(0,L,(64,),device=DEV); ai=torch.randint(0,A,(64,),device=DEV)
            lj=torch.randint(0,L,(64,),device=DEV); aj=torch.randint(0,A,(64,),device=DEV)
            x=g[li,ai]; za,zc=m.encode(x); _,zc2=m.encode(g[lj,aj])
            loss=F.mse_loss(m.decode(za,zc),x)+F.mse_loss(m.decode(za,zc2),g[lj,ai])+0.5*F.mse_loss(za.squeeze(1),al[ai])
            opt.zero_grad(); loss.backward(); opt.step()
    return m
@torch.no_grad()
def cfeat(clip,x):
    z=F.interpolate(x,224,mode="bicubic",align_corners=False); z=(z-CM)/CS
    return F.normalize(clip.get_image_features(pixel_values=z),dim=-1)
def fd(a,b):
    a=a.cpu().numpy().astype(np.float64); b=b.cpu().numpy().astype(np.float64)
    m1,m2=a.mean(0),b.mean(0); c1,c2=np.cov(a,rowvar=False),np.cov(b,rowvar=False)
    cc=sqrtm(c1@c2)
    if np.iscomplexobj(cc): cc=cc.real
    return float(((m1-m2)**2).sum()+np.trace(c1+c2-2*cc))

@torch.no_grad()
def main():
    pipe=AutoPipelineForText2Image.from_pretrained("stabilityai/sd-turbo",torch_dtype=torch.float32).to(DEV); pipe.set_progress_bar_config(disable=True)
    clip=CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEV).eval()
    lpf=lpips.LPIPS(net="alex").to(DEV)
    g,al=grid(pipe)
    for seed in map(int,(sys.argv[1] if len(sys.argv)>1 else "0,1,2,3").split(",")):
        torch.manual_seed(seed); m=AE().to(DEV); train(m,g,al); m.eval()
        tracks={"ORIGINAL (SD)":[], "AE-RECON":[], "MONOTONE (ours)":[]}
        fid_,psnr_,flick_,drift_={},{},{},{}
        for k in tracks: fid_[k]=[];psnr_[k]=[];flick_[k]=[];drift_[k]=[]
        for li in range(L):
            seq=g[li]                                        # (A,3,H,W) original
            za,zc=m.encode(seq); zan=za.squeeze(1).cpu().numpy()
            rec=m.decode(za,zc)
            mono=m.decode(torch.tensor(pava(zan),device=DEV).unsqueeze(1).float(),zc)
            for k,x in [("ORIGINAL (SD)",seq),("AE-RECON",rec),("MONOTONE (ours)",mono)]:
                tracks[k].append(cfeat(clip,x))
                if k!="ORIGINAL (SD)":
                    fid_[k].append(float(lpf(x*2-1,seq*2-1).mean()))
                    psnr_[k].append(float(10*torch.log10(1/F.mse_loss(x,seq))))
                flick_[k].append(float(lpf(x[1:]*2-1,x[:-1]*2-1).mean()))
                f=cfeat(clip,x); drift_[k].append(float((1-(f@f[0:1].T).squeeze(1))[-1]))
        print(f"\n=== AE seed {seed}: cost of the post-hoc autoencoding pipeline (24 SD sequences) ===")
        print("{:>18s} {:>10s} {:>8s} {:>12s} {:>12s} {:>10s}".format("track","LPIPS vs SD","PSNR","flicker","net drift","CLIP-FD"))
        O=torch.cat(tracks["ORIGINAL (SD)"])
        for k in tracks:
            f=np.mean(fid_[k]) if fid_[k] else 0.0; p=np.mean(psnr_[k]) if psnr_[k] else float("inf")
            print("{:>18s} {:>10s} {:>8s} {:>12.4f} {:>12.4f} {:>10.3f}".format(
                k, "--" if not fid_[k] else f"{f:.3f}", "--" if not fid_[k] else f"{p:.1f}",
                np.mean(flick_[k]), np.mean(drift_[k]), 0.0 if k=="ORIGINAL (SD)" else fd(torch.cat(tracks[k]),O)))

if __name__=="__main__": main()
