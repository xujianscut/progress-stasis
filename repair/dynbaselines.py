"""Monotone latent dynamics with a three-attribute partial order (Sect. 7.3). A bar has three irreversible attributes: rust (chroma),
erosion (width) and char (darkness), each with its own probe. The dynamics z(t+1) = z(t) + softplus(f(z, z_c, t)) is
componentwise non-decreasing; the baseline drops the softplus. Both are trained on short trajectories and rolled out longer
with noise.
This script compares the trajectory fit of five increment parameterizations (Online Resource 1)."""
import os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from PIL import Image
DEV="cuda"; FIG="../figs"; H=64; os.makedirs(FIG,exist_ok=True)
GREY=torch.tensor([0.6,0.6,0.6],device=DEV); ORANGE=torch.tensor([0.75,0.35,0.10],device=DEV)
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":130,"savefig.bbox":"tight"})
COMP=["rust","erosion","char"]

def render(a,pos,bg,w0,seed=None):
    """a:(B,3) in [0,1] = (rust, erosion, char)."""
    B=a.shape[0]; g=torch.Generator(DEV)
    if seed is not None: g.manual_seed(seed)
    rust,ero,char=a[:,0],a[:,1],a[:,2]
    canvas=bg.view(B,1,1,1)*torch.ones(B,3,H,H,device=DEV)
    width=w0*(1-0.6*ero)                                  # erosion removes material (irreversible)
    cols=torch.arange(H,device=DEV).view(1,H)
    m=((cols-pos.view(B,1)).abs()<(width.view(B,1)/2)).view(B,1,1,H).float()
    color=((1-rust).view(B,1)*GREY+rust.view(B,1)*ORANGE)
    color=color*(1-0.75*char).view(B,1)                   # charring darkens (irreversible)
    canvas=canvas*(1-m)+color.view(B,3,1,1)*m
    spk=(torch.rand(B,1,H,H,device=DEV,generator=g)<(rust.view(B,1,1,1)*0.4)).float()*m
    return (canvas*(1-spk)+(ORANGE.view(1,3,1,1)*(1-0.75*char).view(B,1,1,1))*spk).clamp(0,1)

def probes(img):
    """CLIP-free independent probes, one per irreversible component. Returns (B,3)."""
    r,g_,b=img[:,0],img[:,1],img[:,2]
    p_rust=(r-b).clamp(min=0).flatten(1).mean(1)                       # orange chroma
    colmax=img.mean(1).max(1).values                                   # (B,H) per-column max
    bgv=img.mean(1).flatten(1).median(1).values.view(-1,1)
    barcols=((colmax-bgv).abs()>0.05).float().sum(1)                   # bar width in px
    p_ero=-barcols                                                     # material lost => increases
    bar=(img.mean(1)*(((colmax-bgv).abs()>0.05).float().unsqueeze(1))).flatten(1)
    p_char=1-bar.sum(1)/(((colmax-bgv).abs()>0.05).float().sum(1)*H+1e-6)   # darkness of bar
    return torch.stack([p_rust,p_ero,p_char],1)

def sample_static(B,seed):
    g=torch.Generator(DEV).manual_seed(seed)
    a=torch.rand(B,3,device=DEV,generator=g)
    pos=torch.full((B,),32.,device=DEV); bg=0.2+0.5*torch.rand(B,device=DEV,generator=g)
    w0=16+8*torch.rand(B,device=DEV,generator=g)
    return render(a,pos,bg,w0,seed=seed),a,pos,bg,w0

def sample_traj(B,T,seed):
    """monotone (partial-order) trajectories: each component non-decreasing."""
    g=torch.Generator(DEV).manual_seed(seed)
    a0=0.1*torch.rand(B,3,device=DEV,generator=g)
    steps=torch.rand(B,T-1,3,device=DEV,generator=g)*(0.8/(T-1))
    a=torch.cat([a0[:,None],a0[:,None]+steps.cumsum(1)],1).clamp(0,1)   # (B,T,3)
    pos=torch.full((B,),32.,device=DEV); bg=0.2+0.5*torch.rand(B,device=DEV,generator=g)
    w0=16+8*torch.rand(B,device=DEV,generator=g)
    ims=torch.stack([render(a[:,t],pos,bg,w0,seed=seed*100+t) for t in range(T)],1)
    return ims,a,pos,bg,w0

class AE(nn.Module):
    def __init__(self,zc=8):
        super().__init__()
        self.enc=nn.Sequential(nn.Conv2d(3,32,4,2,1),nn.SiLU(),nn.Conv2d(32,64,4,2,1),nn.SiLU(),
                               nn.Conv2d(64,64,4,2,1),nn.SiLU(),nn.Flatten())
        self.head=nn.Linear(64*8*8,3+zc); self.din=nn.Linear(3+zc,64*8*8)
        self.dec=nn.Sequential(nn.SiLU(),nn.ConvTranspose2d(64,64,4,2,1),nn.SiLU(),
                               nn.ConvTranspose2d(64,32,4,2,1),nn.SiLU(),nn.ConvTranspose2d(32,3,4,2,1),nn.Sigmoid())
    def encode(self,x): h=self.head(self.enc(x)); return h[:,:3],h[:,3:]
    def decode(self,za,zc): return self.dec(self.din(torch.cat([za,zc],1)).view(-1,64,8,8))

class Dyn(nn.Module):
    """free|mono(softplus)|proj(unconstrained proposal projected onto monotone cone each step,
    the 'projected/constrained diffusion' analogue)|endpt(endpoint-conditioned: given ground-truth
    final attribute as input, a privileged upper-bound baseline)|sat(gated saturating)."""
    def __init__(self,zc=8,mode="mono"):
        super().__init__(); self.mode=mode
        din=3+zc+1+(3 if mode=="endpt" else 0)
        dout=6 if mode=="sat" else 3
        self.f=nn.Sequential(nn.Linear(din,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,dout))
    def step(self,za,zc,t,noise=0.0,zend=None):
        parts=[za,zc,torch.full_like(za[:,:1],t)]
        if self.mode=="endpt": parts.append(zend if zend is not None else torch.zeros_like(za))
        o=self.f(torch.cat(parts,1))
        if self.mode=="sat":
            d,g=o[:,:3],o[:,3:]
            if noise>0: d=d+noise*torch.randn_like(d)
            return za+torch.sigmoid(g)*F.softplus(d)
        d=o
        if noise>0: d=d+noise*torch.randn_like(d)
        if self.mode=="free":  return za+d
        if self.mode=="mono":  return za+F.softplus(d)
        if self.mode=="proj":  return torch.maximum(za,za+d)      # project onto monotone cone
        if self.mode=="endpt": return za+F.softplus(d)
        return za+d

def train_ae(ae,iters=5000):
    opt=torch.optim.Adam(ae.parameters(),2e-3)
    for it in range(iters):
        x,a,pos,bg,w0=sample_static(128,it); za,zc=ae.encode(x); perm=torch.randperm(128,device=DEV)
        tgt=render(a,pos[perm],bg[perm],w0[perm],seed=9000+it)
        loss=F.mse_loss(ae.decode(za,zc),x)+F.mse_loss(ae.decode(za,zc[perm]),tgt)+0.5*F.mse_loss(za,a)
        opt.zero_grad(); loss.backward(); opt.step()
    return ae

def train_dyn(dyn,ae,T=8,iters=3000):
    opt=torch.optim.Adam(dyn.parameters(),1e-3)
    for it in range(iters):
        ims,a,pos,bg,w0=sample_traj(32,T,it)
        with torch.no_grad():
            za0,zc=ae.encode(ims[:,0])
        za=za0; loss=0
        for t in range(T-1):
            za=dyn.step(za,zc,t/T,zend=a[:,-1])
            loss=loss+F.mse_loss(za,a[:,t+1])
        opt.zero_grad(); loss.backward(); opt.step()
    return dyn

@torch.no_grad()
def rollout(dyn,ae,B,T,seed,noise):
    ims,a,pos,bg,w0=sample_traj(B,3,seed)                 # only need frame 0 + nuisance
    za,zc=ae.encode(ims[:,0]); zs=[za]
    for t in range(T-1):
        za=dyn.step(za,zc,t/T,noise=noise); zs.append(za)
    Z=torch.stack(zs,1)                                    # (B,T,3)
    frames=torch.stack([ae.decode(Z[:,t],zc) for t in range(T)],1)
    P=torch.stack([probes(frames[:,t]) for t in range(T)],1)   # (B,T,3)
    return Z,frames,P

def viol_per_comp(P,margin=0.002):
    """violation rate per component from the independent probes."""
    d=P[:,1:]-P[:,:-1]                                     # (B,T-1,3)
    return (d<-margin).float().mean((0,1))                 # (3,)

def main():
    torch.manual_seed(0); ae=AE().to(DEV)
    with torch.enable_grad(): train_ae(ae)
    ae.eval()
    res={}
    for tag,mono in [("unconstrained",False),("monotone-dyn (ours)",True)]:
        torch.manual_seed(1); dyn=Dyn(monotone=mono).to(DEV)
        with torch.enable_grad(): train_dyn(dyn,ae)
        dyn.eval()
        out={}
        for noise in [0.0,0.5,1.0]:
            Z,fr,P=rollout(dyn,ae,64,16,777,noise)         # T=16 = 2x training horizon (extrapolation)
            vp=viol_per_comp(P).cpu().numpy()
            vz=((Z[:,1:]-Z[:,:-1])<-1e-4).float().mean((0,1)).cpu().numpy()   # latent violations
            out[noise]=(vp,vz)
            print(f"  {tag:<20} noise={noise}: probe V per comp {np.round(vp,3)} | latent V {np.round(vz,3)}")
        res[tag]=out
        if mono: mono_fr=fr
        else: unc_fr=fr
    # figure: per-component violation vs noise
    fig,axes=plt.subplots(1,3,figsize=(11,3.2))
    for k,ax in enumerate(axes):
        for tag,c in [("unconstrained","#c0392b"),("monotone-dyn (ours)","#2471a3")]:
            ns=[0.0,0.5,1.0]; ys=[res[tag][n][0][k] for n in ns]
            ax.plot(ns,ys,"o-",c=c,label=tag)
        ax.set_title(f"component: {COMP[k]}",fontsize=11); ax.set_xlabel("dynamics noise"); ax.set_ylim(-0.02,None)
        if k==0: ax.set_ylabel("violation rate (independent probe)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{FIG}/fig_dynamics.pdf"); plt.close(fig)
    # montage: one rollout, unconstrained vs monotone
    def strip(fr,path):
        s=72; T=fr.shape[1]; im=Image.new("RGB",(s*T,s*2))
        for t in range(T):
            for r,f in enumerate([unc_fr,mono_fr]):
                a=(f[0,t].permute(1,2,0).cpu().numpy()*255).astype("uint8")
                im.paste(Image.fromarray(a).resize((s,s)),(t*s,r*s))
        im.save(path)
    strip(mono_fr,f"{FIG}/fig_dyn_montage.png")
    print("\n saved fig_dynamics.pdf, fig_dyn_montage.png")

if __name__=="__main__": main()

import numpy as _np
MODES=[("unconstrained","free"),("softplus (ours)","mono"),("projected-clamp","proj"),
       ("endpoint-cond*","endpt"),("saturating-gated","sat")]
@torch.no_grad()
def fit_report(seeds=(0,1,2,3)):
    print("\n=== dynamics BASELINES: fit at noise=0, mean+/-std over %d seeds ==="%len(seeds))
    acc={t:[] for t,_ in MODES}
    for sd in seeds:
        torch.manual_seed(sd); ae=AE().to(DEV)
        with torch.enable_grad(): train_ae(ae)
        ae.eval()
        for tag,mode in MODES:
            torch.manual_seed(100+sd); dyn=Dyn(mode=mode).to(DEV)
            with torch.enable_grad(): train_dyn(dyn,ae)
            dyn.eval()
            ims,a,pos,bg,w0=sample_traj(128,16,4242+sd)
            za,zc=ae.encode(ims[:,0]); Z=[za]
            for t in range(15): za=dyn.step(za,zc,t/16,noise=0.0,zend=a[:,-1]); Z.append(za)
            Z=torch.stack(Z,1)
            acc[tag].append((float(((Z-a)**2).mean()),float((Z[:,-1]-a[:,-1]).abs().mean())))
    base=_np.array(acc["unconstrained"])[:,0].mean()
    print("  %-18s %-22s %-22s %s"%("dynamics","traj_MSE","endpoint_err","ratio"))
    for tag,_ in MODES:
        A=_np.array(acc[tag]); tm,ep=A[:,0],A[:,1]
        print("  %-18s %.4f +/- %.4f      %.4f +/- %.4f     %.2fx"%(tag,tm.mean(),tm.std(),ep.mean(),ep.std(),tm.mean()/base))
    print("  [*] endpoint-cond is given the true final attribute (privileged upper bound).")
fit_report()
