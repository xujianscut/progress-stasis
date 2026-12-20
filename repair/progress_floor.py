"""Progress floor against stasis (Sect. 7.3): z(t+1) = z(t) + eps + softplus(f(z, z_c, t)) guarantees no reversal and at least
(T-1) eps of progress. Compared with unconstrained and monotone-only dynamics; s = 0.1 scales the learned increment to imitate an
under-developing generator."""
import os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
DEV="cuda"; FIG="../figs"; H=64
GREY=torch.tensor([0.6,0.6,0.6],device=DEV); ORANGE=torch.tensor([0.75,0.35,0.10],device=DEV)
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":130,"savefig.bbox":"tight"})
COMP=["rust","erosion","char"]

def render(a,pos,bg,w0,seed=None):
    B=a.shape[0]; g=torch.Generator(DEV)
    if seed is not None: g.manual_seed(seed)
    rust,ero,char=a[:,0],a[:,1],a[:,2]
    canvas=bg.view(B,1,1,1)*torch.ones(B,3,H,H,device=DEV)
    width=w0*(1-0.6*ero); cols=torch.arange(H,device=DEV).view(1,H)
    m=((cols-pos.view(B,1)).abs()<(width.view(B,1)/2)).view(B,1,1,H).float()
    color=((1-rust).view(B,1)*GREY+rust.view(B,1)*ORANGE)*(1-0.75*char).view(B,1)
    canvas=canvas*(1-m)+color.view(B,3,1,1)*m
    spk=(torch.rand(B,1,H,H,device=DEV,generator=g)<(rust.view(B,1,1,1)*0.4)).float()*m
    return (canvas*(1-spk)+(ORANGE.view(1,3,1,1)*(1-0.75*char).view(B,1,1,1))*spk).clamp(0,1)
def probes(img):
    r,b=img[:,0],img[:,2]
    p1=(r-b).clamp(min=0).flatten(1).mean(1)
    colmax=img.mean(1).max(1).values; bgv=img.mean(1).flatten(1).median(1).values.view(-1,1)
    msk=((colmax-bgv).abs()>0.05).float(); p2=-msk.sum(1)
    bar=(img.mean(1)*msk.unsqueeze(1)).flatten(1)
    p3=1-bar.sum(1)/(msk.sum(1)*H+1e-6)
    return torch.stack([p1,p2,p3],1)
def sample_static(B,seed):
    g=torch.Generator(DEV).manual_seed(seed)
    a=torch.rand(B,3,device=DEV,generator=g); pos=torch.full((B,),32.,device=DEV)
    bg=0.2+0.5*torch.rand(B,device=DEV,generator=g); w0=16+8*torch.rand(B,device=DEV,generator=g)
    return render(a,pos,bg,w0,seed=seed),a,pos,bg,w0
def sample_traj(B,T,seed):
    g=torch.Generator(DEV).manual_seed(seed)
    a0=0.1*torch.rand(B,3,device=DEV,generator=g)
    st=torch.rand(B,T-1,3,device=DEV,generator=g)*(0.8/(T-1))
    a=torch.cat([a0[:,None],a0[:,None]+st.cumsum(1)],1).clamp(0,1)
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
    def __init__(self,zc=8,mode="mono",eps=0.05):
        super().__init__(); self.mode=mode; self.eps=eps
        self.f=nn.Sequential(nn.Linear(3+zc+1,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,3))
    def step(self,za,zc,t,noise=0.0,s=1.0):
        d=self.f(torch.cat([za,zc,torch.full_like(za[:,:1],t)],1))
        if noise>0: d=d+noise*torch.randn_like(d)
        if self.mode=="free": return za+s*d
        if self.mode=="mono": return za+s*F.softplus(d)
        return za+self.eps+s*F.softplus(d)                 # floored: >= eps progress per step
def train_ae(ae,iters=5000):
    opt=torch.optim.Adam(ae.parameters(),2e-3)
    for it in range(iters):
        x,a,pos,bg,w0=sample_static(128,it); za,zc=ae.encode(x); perm=torch.randperm(128,device=DEV)
        loss=F.mse_loss(ae.decode(za,zc),x)+F.mse_loss(ae.decode(za,zc[perm]),render(a,pos[perm],bg[perm],w0[perm],seed=9000+it))+0.5*F.mse_loss(za,a)
        opt.zero_grad(); loss.backward(); opt.step()
    return ae
def train_dyn(dyn,ae,T=8,iters=3000):
    opt=torch.optim.Adam(dyn.parameters(),1e-3)
    for it in range(iters):
        ims,a,pos,bg,w0=sample_traj(32,T,it)
        with torch.no_grad(): za0,zc=ae.encode(ims[:,0])
        za=za0; loss=0
        for t in range(T-1):
            za=dyn.step(za,zc,t/T); loss=loss+F.mse_loss(za,a[:,t+1])
        opt.zero_grad(); loss.backward(); opt.step()
    return dyn
@torch.no_grad()
def rollout(dyn,ae,B,T,seed,noise,s):
    ims,a,pos,bg,w0=sample_traj(B,3,seed); za,zc=ae.encode(ims[:,0]); zs=[za]
    for t in range(T-1):
        za=dyn.step(za,zc,t/T,noise=noise,s=s); zs.append(za)
    Z=torch.stack(zs,1)
    fr=torch.stack([ae.decode(Z[:,t],zc) for t in range(T)],1)
    P=torch.stack([probes(fr[:,t]) for t in range(T)],1)
    return Z,P
def main():
    torch.manual_seed(0); ae=AE().to(DEV)
    with torch.enable_grad(): train_ae(ae)
    ae.eval()
    MODES=[("unconstrained","free"),("monotone only","mono"),("monotone + progress floor (ours)","floor")]
    out={}
    for tag,mode in MODES:
        torch.manual_seed(1); dyn=Dyn(mode=mode).to(DEV)
        with torch.enable_grad(): train_dyn(dyn,ae)
        dyn.eval(); row={}
        for s in [1.0,0.1]:                                  # s=0.1 => under-changing generator (stasis pressure)
            Z,P=rollout(dyn,ae,64,16,777,0.3,s)
            V=((Z[:,1:]-Z[:,:-1])<-1e-4).float().mean().item()          # latent violation (any comp)
            prog=(Z[:,-1]-Z[:,0]).mean(0)                               # per-comp total progress
            static=((Z[:,-1]-Z[:,0]).abs().max(1).values<0.1).float().mean().item()
            row[s]=(V,prog.mean().item(),static)
            print(f"  {tag:<32} s={s}: V={V:.3f} | mean progress={prog.mean().item():+.3f} | static rollouts={100*static:.0f}%")
        out[tag]=row
    print("\n=== Monotonicity alone is vacuous against stasis; a structural floor fixes it ===")
    print("{:>34s} {:>22s} {:>22s}".format("dynamics","normal (s=1.0)","under-changing (s=0.1)"))
    print("{:>34s} {:>22s} {:>22s}".format("","V / progress / static%","V / progress / static%"))
    for tag,_ in MODES:
        a=out[tag][1.0]; b=out[tag][0.1]
        print("{:>34s} {:>7.3f}/{:+.3f}/{:>4.0f}% {:>7.3f}/{:+.3f}/{:>4.0f}%".format(
            tag,a[0],a[1],100*a[2],b[0],b[1],100*b[2]))
    fig,axes=plt.subplots(1,2,figsize=(10,3.4))
    for ax,s,t in [(axes[0],1.0,"normal generator"),(axes[1],0.1,"under-changing generator (stasis)")]:
        tags=[m[0] for m in MODES]; V=[out[k][s][0] for k in tags]; P=[out[k][s][1] for k in tags]
        x=np.arange(3); w=0.36
        ax.bar(x-w/2,V,w,label="violation rate",color="#c0392b")
        ax.bar(x+w/2,P,w,label="progress made",color="#27ae60")
        ax.set_xticks(x); ax.set_xticklabels(["uncon.","mono","mono+floor"],fontsize=9)
        ax.set_title(t,fontsize=10); ax.axhline(0,c="#333",lw=.8)
        if s==1.0: ax.legend(fontsize=8); ax.set_ylabel("value")
    fig.suptitle("A monotone constraint scores perfectly on a generator that does nothing",fontsize=11)
    fig.tight_layout(); fig.savefig(f"{FIG}/fig_floor.pdf"); plt.close(fig)
    print("\n saved fig_floor.pdf")
if __name__=="__main__": main()
