"""Faithfulness margin against repair quality (Online Resource 1): 15 autoencoders, swap weights {0, 0.1, 0.3, 1, 3}, three seeds.
The component ablation printed at the end sets z_a to 0 and 1, which presumes the scale fixed by the supervision term; the ablation
reported in the paper is ablation_sup.py, whose margin uses the quantiles of z_a."""
import os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
DEV="cuda"; FIG="../figs"; H=64
GREY=torch.tensor([0.6,0.6,0.6],device=DEV); ORANGE=torch.tensor([0.75,0.35,0.10],device=DEV)
plt.rcParams.update({"font.size":12,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":130,"savefig.bbox":"tight"})

def render(a,pos,bg,width,seed=None):
    B=a.shape[0]; g=torch.Generator(DEV)
    if seed is not None: g.manual_seed(seed)
    canvas=bg.view(B,1,1,1)*torch.ones(B,3,H,H,device=DEV)
    cols=torch.arange(H,device=DEV).view(1,H)
    m=((cols-pos.view(B,1)).abs()<(width.view(B,1)/2)).view(B,1,1,H).float()
    color=((1-a).view(B,1)*GREY+a.view(B,1)*ORANGE)
    canvas=canvas*(1-m)+color.view(B,3,1,1)*m
    spk=(torch.rand(B,1,H,H,device=DEV,generator=g)<(a.view(B,1,1,1)*0.4)).float()*m
    return (canvas*(1-spk)+ORANGE.view(1,3,1,1)*spk).clamp(0,1)
def color_proxy(img): return (img[:,0]-img[:,2]).clamp(min=0).flatten(1).mean(1)
def sample_batch(B,seed):
    g=torch.Generator(DEV).manual_seed(seed)
    a=torch.rand(B,device=DEV,generator=g); pos=12+40*torch.rand(B,device=DEV,generator=g)
    bg=0.2+0.5*torch.rand(B,device=DEV,generator=g); width=8+16*torch.rand(B,device=DEV,generator=g)
    return render(a,pos,bg,width,seed=seed),a,pos,bg,width
class AE(nn.Module):
    def __init__(self,zc=8):
        super().__init__()
        self.enc=nn.Sequential(nn.Conv2d(3,32,4,2,1),nn.SiLU(),nn.Conv2d(32,64,4,2,1),nn.SiLU(),nn.Conv2d(64,64,4,2,1),nn.SiLU(),nn.Flatten())
        self.head=nn.Linear(64*8*8,1+zc); self.din=nn.Linear(1+zc,64*8*8)
        self.dec=nn.Sequential(nn.SiLU(),nn.ConvTranspose2d(64,64,4,2,1),nn.SiLU(),nn.ConvTranspose2d(64,32,4,2,1),nn.SiLU(),nn.ConvTranspose2d(32,3,4,2,1),nn.Sigmoid())
    def encode(self,x): h=self.head(self.enc(x)); return h[:,:1],h[:,1:]
    def decode(self,za,zc): return self.dec(self.din(torch.cat([za,zc],1)).view(-1,64,8,8))
def pava(y):
    b=[[float(v),1.0] for v in y]; k=0
    while k<len(b)-1:
        if b[k][0]<=b[k+1][0]+1e-9: k+=1
        else:
            v=(b[k][0]*b[k][1]+b[k+1][0]*b[k+1][1])/(b[k][1]+b[k+1][1]); b[k]=[v,b[k][1]+b[k+1][1]]; del b[k+1]; k=max(0,k-1)
    o=[]
    for v,w in b: o+=[v]*int(round(w))
    return np.array(o[:len(y)])
def train(lam_swap=1.0,lam_sup=0.5,iters=5000):
    m=AE().to(DEV); opt=torch.optim.Adam(m.parameters(),2e-3)
    for it in range(iters):
        x,a,pos,bg,width=sample_batch(128,it); B=x.shape[0]
        za,zc=m.encode(x); xr=m.decode(za,zc); perm=torch.randperm(B,device=DEV)
        loss=F.mse_loss(xr,x)+lam_sup*F.mse_loss(za.squeeze(1),a)
        if lam_swap>0:
            tgt=render(a,pos[perm],bg[perm],width[perm],seed=10000+it)
            loss=loss+lam_swap*F.mse_loss(m.decode(za,zc[perm]),tgt)
        opt.zero_grad(); loss.backward(); opt.step()
    return m
@torch.no_grad()
def evaluate(m,seeds=range(8)):
    x,a,_,_,_=sample_batch(128,55555); za,zc=m.encode(x)
    gap=(color_proxy(m.decode(torch.ones_like(za),zc)).mean()-color_proxy(m.decode(torch.zeros_like(za),zc)).mean()).item()
    zc_std=color_proxy(m.decode(za,torch.randn_like(zc))).std().item()
    recs=[]
    for sd in seeds:
        T=10; pos=torch.full((T,),32.,device=DEV); bg=torch.full((T,),0.4,device=DEV); width=torch.full((T,),14.,device=DEV)
        at=torch.linspace(0.05,0.95,T,device=DEV).clone(); dip=3+(sd%4); at[dip]=0.15
        seq=render(at,pos,bg,width,seed=700+sd); z,zc2=m.encode(seq); z=z.squeeze(1).cpu().numpy()
        cr=color_proxy(m.decode(torch.tensor(z,device=DEV).unsqueeze(1).float(),zc2)).cpu().numpy()
        cm=color_proxy(m.decode(torch.tensor(pava(z),device=DEV).unsqueeze(1).float(),zc2)).cpu().numpy()
        env=(cm[dip-1]+cm[dip+1])/2; recs.append(np.clip((cm[dip]-cr[dip])/(env-cr[dip]+1e-9),0,1.5))
    return gap,zc_std,float(np.mean(recs)),float(np.std(recs))

def main():
    # Robust theory-link: sweep swap weight x seeds -> scatter recovery vs margin.
    # Training noise spreads points along the gap axis; the CLAIM is recovery requires gap>0 (A1).
    torch.manual_seed(0)
    print("=== margin -> repair quality (swap-weight x 3 seeds) ===")
    gaps,recs,leaks,lamtag=[],[],[],[]
    for lw in [0.0,0.1,0.3,1.0,3.0]:
        for sd in range(3):
            torch.manual_seed(100*sd+7)
            m=train(lam_swap=lw,lam_sup=0.5,iters=6000)
            g,s,r,rs=evaluate(m)
            gaps.append(g); recs.append(r); leaks.append(s); lamtag.append(lw)
            print(f"  lam_swap={lw:<4} seed{sd}: gap={g:+.3f}  leak={s:.3f}  recovery={r:.2f}")
    gaps=np.array(gaps); recs=np.array(recs)
    pear=np.corrcoef(gaps,recs)[0,1]
    # bin by gap for a clean trend line
    print(f"\n  Pearson corr(gap, recovery) = {pear:+.2f}  over {len(gaps)} trained models")
    lo=recs[gaps<0.05].mean() if (gaps<0.05).any() else float('nan')
    hi=recs[gaps>0.10].mean() if (gaps>0.10).any() else float('nan')
    print(f"  mean recovery | gap<0.05 : {lo:.2f}   | gap>0.10 : {hi:.2f}")
    print("\n=== (E) component ablation (mean over 3 seeds) ===")
    for name,(lw,ls) in {"full (swap+sup)":(1.0,0.5),"no swap":(0.0,0.5),"no z_a sup":(1.0,0.0)}.items():
        gg=[]
        for sd in range(3):
            torch.manual_seed(100*sd+7); m=train(lam_swap=lw,lam_sup=ls,iters=6000); g,_,_,_=evaluate(m); gg.append(g)
        print(f"  {name:<18}: margin = {np.mean(gg):+.3f} +- {np.std(gg):.3f}")
    # Figure: scatter recovery vs margin, colored by swap weight
    fig,ax=plt.subplots(figsize=(5.6,3.6))
    sc=ax.scatter(gaps,recs,c=lamtag,cmap="viridis",s=70,edgecolor="k",linewidth=.3)
    ax.axvline(0.0,ls=":",c="#888"); ax.set_xlabel(r"margin  $\alpha(z_a{=}1)-\alpha(z_a{=}0)$")
    ax.set_ylabel("independent-probe recovery")
    cb=fig.colorbar(sc,ax=ax); cb.set_label("swap weight",fontsize=9)
    fig.tight_layout(); fig.savefig(f"{FIG}/fig_ablation.pdf"); plt.close(fig)
    print("\nsaved figs/fig_ablation.pdf")

if __name__=="__main__": main()
