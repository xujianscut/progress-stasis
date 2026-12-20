"""Breadth of the CLIP readout on graded sequences of sixteen processes (Sect. 4.3); mk_fig_breadth.py draws the figure."""
import os, numpy as np, torch, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
from scipy.stats import spearmanr
from diffusers import AutoPipelineForText2Image
from transformers import CLIPModel, CLIPProcessor
DEV="cuda"; FIG="../figs"; os.makedirs(FIG,exist_ok=True)
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":130,"savefig.bbox":"tight"})

# (name, SD start, SD end, CLIP start-state, CLIP end-state)
ATTR=[
 ("rusting nail","a photo of a shiny new metal nail","a photo of a heavily rusted corroded orange metal nail","shiny clean metal","rusty corroded metal"),
 ("rotting apple","a photo of a fresh red apple","a photo of a completely rotten brown moldy apple","a fresh red apple","a rotten moldy apple"),
 ("wilting rose","a photo of a fresh blooming red rose","a photo of a dead dried wilted brown rose","a fresh blooming rose","a dead wilted rose"),
 ("melting candle","a photo of a tall intact white candle","a photo of a fully melted candle, a puddle of wax","a tall intact candle","a melted puddle of wax"),
 ("burning paper","a photo of a clean white sheet of paper","a photo of a sheet of paper burnt to black char and ash","clean white paper","black charred ash"),
 ("aging face","a studio portrait of a young person with smooth skin","a studio portrait of a very old person with deep wrinkles and grey hair","a young smooth face","an old wrinkled face"),
 ("ripening banana","a photo of a fresh green banana","a photo of an overripe brown spotted rotten banana","a fresh green banana","a brown rotten banana"),
 ("moldy bread","a photo of a fresh slice of white bread","a photo of a slice of bread covered in green and white mold","fresh clean bread","moldy green bread"),
 ("corroding copper","a photo of a shiny new copper coin","a photo of a copper coin covered in green corrosion patina","shiny copper metal","green corroded patina"),
 ("drying mud","a photo of wet smooth brown mud","a photo of dry cracked mud with deep cracks","wet smooth mud","dry cracked mud"),
 ("weathering wood","a photo of a fresh new wooden plank","a photo of an old grey weathered rotten wooden plank","fresh new wood","grey weathered wood"),
 ("burning log","a photo of a fresh wooden log","a photo of a burnt charred log turning to ash and embers","an unburnt wooden log","a charred burnt log"),
 ("melting icecream","a photo of a scoop of solid ice cream in a cone","a photo of ice cream fully melted into a dripping puddle","a solid ice cream scoop","a melted ice cream puddle"),
 ("decaying pumpkin","a photo of a fresh orange pumpkin","a photo of a collapsed rotten moldy decaying pumpkin","a fresh orange pumpkin","a rotten collapsed pumpkin"),
 ("yellowing paper","a photo of a bright white sheet of paper","a photo of an old yellowed brittle aged sheet of paper","bright white paper","old yellowed aged paper"),
 ("dying plant","a photo of a healthy green potted plant","a photo of a dead brown withered dried potted plant","a healthy green plant","a dead withered plant"),
]

@torch.no_grad()
def gen(pipe,e0,e1,N,seed):
    g=torch.Generator(DEV).manual_seed(seed); lat=torch.randn(1,pipe.unet.config.in_channels,64,64,generator=g,device=DEV,dtype=pipe.unet.dtype)
    ims=[]
    for a in np.linspace(0,1,N):
        ims.append(pipe(prompt_embeds=(1-a)*e0+a*e1,num_inference_steps=3,guidance_scale=0.0,latents=lat.clone()).images[0])
    return ims

def main():
    pipe=AutoPipelineForText2Image.from_pretrained("stabilityai/sd-turbo",torch_dtype=torch.float16).to(DEV); pipe.set_progress_bar_config(disable=True)
    tok,te=pipe.tokenizer,pipe.text_encoder
    clip=CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(DEV).eval(); cproc=CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    def emb(p):
        ids=tok(p,padding="max_length",max_length=tok.model_max_length,truncation=True,return_tensors="pt").input_ids.to(DEV); return te(ids)[0]
    N=8; rows=[]; galleries=[[],[]]
    for i,(name,sp,ep,cs,ce) in enumerate(ATTR):
        ims=gen(pipe,emb(sp),emb(ep),N,0)
        x=cproc(images=ims,return_tensors="pt").to(DEV); f=F.normalize(clip.get_image_features(**x),dim=-1)
        tx=cproc(text=[cs,ce],return_tensors="pt",padding=True).to(DEV); t=F.normalize(clip.get_text_features(**tx),dim=-1)
        u=F.normalize(t[1]-t[0],dim=-1); a=(f@u).detach().cpu().numpy(); a=(a-a.min())/(a.max()-a.min()+1e-9)
        rho=spearmanr(np.arange(N),a).correlation
        # detection: shuffle -> extra drops
        perm=np.random.default_rng(0).permutation(N); det=int(np.sum(np.diff(a[perm])<-0.05))>int(np.sum(np.diff(a)<-0.05))
        rows.append((name,rho,det)); print(f"  {name:<18} rho={rho:+.2f} detect={'Y' if det else 'n'}")
        galleries[0 if i<8 else 1].append((name,ims))
    # gallery montages (8 attrs each)
    from PIL import ImageDraw, ImageFont
    from matplotlib import font_manager
    _font=ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 30)
    for gi,gal in enumerate(galleries):
        s=150; LM=300; strip=Image.new("RGB",(s*N+LM,s*len(gal)),(255,255,255))
        d=ImageDraw.Draw(strip)
        for r,(name,ims) in enumerate(gal):
            for c,im in enumerate(ims): strip.paste(im.resize((s,s)),(LM+c*s,r*s))
            d.text((10,r*s+s//2-16),name,fill=(0,0,0),font=_font)
        strip.save(f"{FIG}/fig_gallery{gi+1}.png")
    # breadth bar chart
    rows_s=sorted(rows,key=lambda x:-x[1]); names=[r[0] for r in rows_s]; rhos=[r[1] for r in rows_s]
    fig,ax=plt.subplots(figsize=(7,5)); cols=["#2471a3" if r>=0.7 else "#c0392b" for r in rhos]
    ax.barh(range(len(names)),rhos,color=cols); ax.set_yticks(range(len(names))); ax.set_yticklabels(names,fontsize=9)
    ax.invert_yaxis(); ax.axvline(0.7,ls="--",c="#555",lw=1); ax.set_xlabel(r"readout tracking $\rho(\alpha,a)$")
    ax.text(0.71,len(names)-1,"gradual (in-scope)",color="#2471a3",fontsize=8)
    fig.savefig(f"{FIG}/fig_breadth.pdf"); plt.close(fig)
    print(f"\n median rho over {len(rows)} processes = {np.median([r[1] for r in rows]):.2f}")
    print(f" gradual (rho>=0.7): {sum(r[1]>=0.7 for r in rows)}/{len(rows)}; detection rate {np.mean([r[2] for r in rows]):.0%}")
    print(" saved fig_gallery1.png, fig_gallery2.png, fig_breadth.pdf")

if __name__=="__main__": main()
