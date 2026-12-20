"""Controlled renderer (Sect. 7.2): isotonic projection of the encoded attribute on injected reversals over eight seeds, the
disentanglement check, and the trajectory figure. fig_gaming_bar draws the left panel of the readout-gaming bar figure (Sect. 6.2) from the numbers in
../guidance/results/posthoc_clip.log and resample.log."""
import os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
DEV = "cuda"; WORK = "../figs"; H = 64
os.makedirs(WORK, exist_ok=True)
GREY = torch.tensor([0.6,0.6,0.6],device=DEV); ORANGE = torch.tensor([0.75,0.35,0.10],device=DEV)
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 130, "savefig.bbox": "tight"})
C_RAW, C_MONO, C_TGT, C_IN = "#c0392b", "#2471a3", "#7f8c8d", "#000000"


def render(a,pos,bg,width,seed=None):
    B=a.shape[0]; g=torch.Generator(DEV)
    if seed is not None: g.manual_seed(seed)
    canvas=bg.view(B,1,1,1)*torch.ones(B,3,H,H,device=DEV)
    cols=torch.arange(H,device=DEV).view(1,H)
    m=((cols-pos.view(B,1)).abs()<(width.view(B,1)/2)).view(B,1,1,H).float()
    color=((1-a).view(B,1)*GREY+a.view(B,1)*ORANGE)
    canvas=canvas*(1-m)+color.view(B,3,1,1)*m
    noise=torch.rand(B,1,H,H,device=DEV,generator=g)
    spk=(noise<(a.view(B,1,1,1)*0.4)).float()*m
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
        self.enc=nn.Sequential(nn.Conv2d(3,32,4,2,1),nn.SiLU(),nn.Conv2d(32,64,4,2,1),nn.SiLU(),
                               nn.Conv2d(64,64,4,2,1),nn.SiLU(),nn.Flatten())
        self.head=nn.Linear(64*8*8,1+zc); self.dec_in=nn.Linear(1+zc,64*8*8)
        self.dec=nn.Sequential(nn.SiLU(),nn.ConvTranspose2d(64,64,4,2,1),nn.SiLU(),
                               nn.ConvTranspose2d(64,32,4,2,1),nn.SiLU(),
                               nn.ConvTranspose2d(32,3,4,2,1),nn.Sigmoid())
    def encode(self,x): h=self.head(self.enc(x)); return h[:,:1],h[:,1:]
    def decode(self,za,zc): return self.dec(self.dec_in(torch.cat([za,zc],1)).view(-1,64,8,8))
    def forward(self,x): za,zc=self.encode(x); return self.decode(za,zc),za,zc

def pava(y):
    b=[[float(v),1.0] for v in y]; k=0
    while k<len(b)-1:
        if b[k][0]<=b[k+1][0]+1e-9: k+=1
        else:
            v=(b[k][0]*b[k][1]+b[k+1][0]*b[k+1][1])/(b[k][1]+b[k+1][1]); b[k]=[v,b[k][1]+b[k+1][1]]; del b[k+1]; k=max(0,k-1)
    o=[]
    for v,w in b: o+=[v]*int(round(w))
    return np.array(o[:len(y)])

def train(model,iters=6000):
    opt=torch.optim.Adam(model.parameters(),2e-3)
    for it in range(iters):
        x,a,pos,bg,width=sample_batch(128,it); B=x.shape[0]
        xr,za,zc=model(x); perm=torch.randperm(B,device=DEV)
        tgt=render(a,pos[perm],bg[perm],width[perm],seed=10000+it)
        loss=F.mse_loss(xr,x)+F.mse_loss(model.decode(za,zc[perm]),tgt)+0.5*F.mse_loss(za.squeeze(1),a)
        opt.zero_grad(); loss.backward(); opt.step()
    return model


@torch.no_grad()
def controlled_ablation(model, seeds=range(8)):
    """Multi-seed injected-reversal: unconstrained (raw decode) vs monotone-by-construction."""
    T=10; rows=[]
    for sd in seeds:
        pos=torch.full((T,),32.,device=DEV); bg=torch.full((T,),0.4,device=DEV); width=torch.full((T,),14.,device=DEV)
        a_true=torch.linspace(0.05,0.95,T,device=DEV).clone()
        dip=3+(sd%4)  # vary injection position
        a_true[dip]=0.15
        seq=render(a_true,pos,bg,width,seed=700+sd)
        za,zc=model.encode(seq); za=za.squeeze(1).cpu().numpy()
        za_m=pava(za)
        d_raw=model.decode(torch.tensor(za,device=DEV).unsqueeze(1).float(),zc)
        d_mono=model.decode(torch.tensor(za_m,device=DEV).unsqueeze(1).float(),zc)
        cr=color_proxy(d_raw).cpu().numpy(); cm=color_proxy(d_mono).cpu().numpy()
        viol=lambda c: float(np.mean(np.diff(c)<-0.005))
        env=(cm[dip-1]+cm[dip+1])/2
        rise=(cm[dip]-cr[dip])/(env-cr[dip]+1e-9)   # fraction of gap to neighbour envelope recovered
        idm=float(F.mse_loss(d_mono[dip],d_mono[dip-1]))
        rows.append((viol(cr),viol(cm),rise,idm))
        if sd==0: traj=(a_true.cpu().numpy(),za,za_m,cr,cm,dip)
    R=np.array(rows)
    return R, traj

@torch.no_grad()
def disentangle(model):
    x,a,pos,bg,width=sample_batch(64,55555)
    za,zc=model.encode(x)
    # z_a sweep (attribute should respond)
    grid=np.linspace(0,1,11); resp=[color_proxy(model.decode(torch.full_like(za,v),zc)).mean().item() for v in grid]
    # z_c perturbation (attribute should be invariant)
    inv=[]
    for s in range(8):
        g=torch.Generator(DEV).manual_seed(9000+s); zc2=torch.randn_like(zc)
        inv.append(color_proxy(model.decode(za,zc2)).mean().item())
    return grid,np.array(resp),np.array(inv),float(color_proxy(model.decode(za,zc)).mean())


def fig_gaming_bar():
    # measured on real SD content (injected reversal); progress = fraction of gap to real neighbour closed
    methods=["Frozen-readout\nguidance","Reject /\nresample"]
    readout=[0.62,1.07]; probe=[0.03,1.19]
    x=np.arange(len(methods)); w=0.36
    fig,ax=plt.subplots(figsize=(5.6,3.4))
    b1=ax.bar(x-w/2,readout,w,label="readout gain",color="#8e44ad")
    b2=ax.bar(x+w/2,probe,w,label="independent probe gain",color="#27ae60")
    ax.axhline(1.0,ls="--",c="#7f8c8d",lw=1); ax.text(1.35,1.02,"real target",fontsize=8,color="#7f8c8d")
    ax.set_xticks(x); ax.set_xticklabels(methods); ax.set_ylabel("fraction of gap to real state")
    ax.annotate("GAMED",(0-w/2,0.62),textcoords="offset points",xytext=(-4,4),fontsize=9,color="#8e44ad",weight="bold")
    ax.legend(fontsize=9); ax.set_ylim(0,1.35)
    fig.savefig(f"{WORK}/fig_gaming_bar.pdf"); plt.close(fig)

def fig_traj(traj):
    a_true,za,za_m,cr,cm,dip=traj; t=np.arange(len(za))
    fig,(a1,a2)=plt.subplots(1,2,figsize=(9,3.3))
    a1.plot(t,za,"o-",c=C_RAW,label=r"encoded $z_a$ (has reversal)")
    a1.plot(t,za_m,"s--",c=C_MONO,label=r"monotone $z_a$ (isotonic)")
    a1.axvspan(dip-0.3,dip+0.3,color="#f9e79f",alpha=.6)
    a1.set_xlabel("frame"); a1.set_ylabel(r"$z_a$"); a1.legend(fontsize=8)
    a2.plot(t,cr,"o-",c=C_RAW,label="raw decode (reversal rendered)")
    a2.plot(t,cm,"s-",c=C_MONO,label="monotone decode (repaired)")
    a2.axvspan(dip-0.3,dip+0.3,color="#f9e79f",alpha=.6)
    a2.set_xlabel("frame")
    a2.set_ylabel("color probe"); a2.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{WORK}/fig_traj.pdf"); plt.close(fig)

def fig_disentangle(grid,resp,inv,base):
    fig,(a1,a2)=plt.subplots(1,2,figsize=(8.4,3.2))
    a1.plot(grid,resp,"o-",c="#2471a3"); a1.set_xlabel(r"$z_a$"); a1.set_ylabel("decoded color probe")
    a2.bar(range(len(inv)),inv,color="#95a5a6"); a2.axhline(base,c="#c0392b",ls="--",label="original")
    a2.set_xlabel(r"random $z_c$ resample"); a2.set_ylabel("decoded color probe")
    a2.set_title("Attribute invariant to $z_c$",fontsize=11); a2.set_ylim(0,max(inv.max(),base)*1.4); a2.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{WORK}/fig_disentangle.pdf"); plt.close(fig)


def main():
    for seed in range(8):   # some seeds end with a decoder that ignores z_a (probe range near 0); use the first faithful one
        torch.manual_seed(seed); model=AE().to(DEV); train(model); model.eval()
        grid,resp,inv,base=disentangle(model); print(f"AE seed {seed}: probe range over z_a {resp[-1]-resp[0]:.3f}, spread under z_c {inv.std():.4f}",flush=True)
        if resp[-1]-resp[0]>0.05: break
    R,traj=controlled_ablation(model)
    print("=== CONTROLLED REPAIR (mean+-std over 8 sequences/injection positions) ===")
    print(f"  unconstrained violation rate : {R[:,0].mean():.3f} +- {R[:,0].std():.3f}")
    print(f"  monotone-by-constr viol rate : {R[:,1].mean():.3f} +- {R[:,1].std():.3f}")
    print(f"  probe-gap recovered at repair: {R[:,2].mean():.2f} +- {R[:,2].std():.2f}  (1.0=neighbour level)")
    print(f"  identity MSE (repair vs nbr) : {R[:,3].mean():.4f}")
    print(f"=== DISENTANGLE: z_a gap={resp[-1]-resp[0]:.3f}  z_c-induced std={inv.std():.4f} (base {base:.3f}) ===")
    fig_gaming_bar(); fig_traj(traj); fig_disentangle(grid,resp,inv,base)
    print("figures saved:", os.listdir(WORK))


if __name__=="__main__":
    main()
