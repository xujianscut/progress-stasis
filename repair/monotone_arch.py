"""Minimal version of the disentangled attribute autoencoder in the controlled renderer; writes a montage of an input with a
reversal, its reconstruction and the repaired sequence."""
import os, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
DEV = "cuda"; WORK = "../figs"; H = 64
GREY = torch.tensor([0.6, 0.6, 0.6], device=DEV); ORANGE = torch.tensor([0.75, 0.35, 0.10], device=DEV)


def render(a, pos, bg, width, seed=None):
    B = a.shape[0]; g = torch.Generator(DEV)
    if seed is not None: g.manual_seed(seed)
    canvas = bg.view(B, 1, 1, 1) * torch.ones(B, 3, H, H, device=DEV)
    cols = torch.arange(H, device=DEV).view(1, H)
    mask = (cols - pos.view(B, 1)).abs() < (width.view(B, 1) / 2)     # (B,H) columns
    m = mask.view(B, 1, 1, H).float()
    color = ((1 - a).view(B, 1) * GREY + a.view(B, 1) * ORANGE)       # (B,3)
    canvas = canvas * (1 - m) + color.view(B, 3, 1, 1) * m
    # rust speckles: orange dots on bar, density ~ a
    noise = torch.rand(B, 1, H, H, device=DEV, generator=g)
    spk = (noise < (a.view(B, 1, 1, 1) * 0.4)).float() * m
    canvas = canvas * (1 - spk) + ORANGE.view(1, 3, 1, 1) * spk
    return canvas.clamp(0, 1)


def color_proxy(img):  # CLIP-free independent attribute probe
    return (img[:, 0] - img[:, 2]).clamp(min=0).flatten(1).mean(1)


def sample_batch(B, seed):
    g = torch.Generator(DEV).manual_seed(seed)
    a = torch.rand(B, device=DEV, generator=g)
    pos = 12 + 40 * torch.rand(B, device=DEV, generator=g)
    bg = 0.2 + 0.5 * torch.rand(B, device=DEV, generator=g)
    width = 8 + 16 * torch.rand(B, device=DEV, generator=g)
    return render(a, pos, bg, width, seed=seed), a, pos, bg, width


class AE(nn.Module):
    def __init__(self, zc=8):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(3, 32, 4, 2, 1), nn.SiLU(), nn.Conv2d(32, 64, 4, 2, 1),
                                 nn.SiLU(), nn.Conv2d(64, 64, 4, 2, 1), nn.SiLU(), nn.Flatten())
        self.head = nn.Linear(64 * 8 * 8, 1 + zc)
        self.dec_in = nn.Linear(1 + zc, 64 * 8 * 8)
        self.dec = nn.Sequential(nn.SiLU(), nn.ConvTranspose2d(64, 64, 4, 2, 1), nn.SiLU(),
                                 nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.SiLU(),
                                 nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid())
        self.zc = zc
    def encode(self, x):
        h = self.head(self.enc(x)); return h[:, :1], h[:, 1:]
    def decode(self, za, zc):
        h = self.dec_in(torch.cat([za, zc], 1)).view(-1, 64, 8, 8); return self.dec(h)
    def forward(self, x):
        za, zc = self.encode(x); return self.decode(za, zc), za, zc


def pava(y):
    b = [[float(v), 1.0] for v in y]; k = 0
    while k < len(b) - 1:
        if b[k][0] <= b[k+1][0] + 1e-9: k += 1
        else:
            v = (b[k][0]*b[k][1]+b[k+1][0]*b[k+1][1])/(b[k][1]+b[k+1][1]); b[k]=[v,b[k][1]+b[k+1][1]]; del b[k+1]; k=max(0,k-1)
    o = []
    for v, w in b: o += [v]*int(round(w))
    return np.array(o[:len(y)])


def train(model, iters=6000):
    opt = torch.optim.Adam(model.parameters(), 2e-3)
    for it in range(iters):
        x, a, pos, bg, width = sample_batch(128, it)
        B = x.shape[0]
        xr, za, zc_ = model(x)
        # SWAP disentanglement: decode(z_a_i, z_c_j) must render attribute_i with nuisance_j
        perm = torch.randperm(B, device=DEV)
        tgt_swap = render(a, pos[perm], bg[perm], width[perm], seed=10_000 + it)
        swap_dec = model.decode(za, zc_[perm])
        loss = (F.mse_loss(xr, x)                              # reconstruction
                + F.mse_loss(swap_dec, tgt_swap)               # attribute<->z_a, nuisance<->z_c
                + 0.5 * F.mse_loss(za.squeeze(1), a))          # z_a interpretable/scaled to a
        opt.zero_grad(); loss.backward(); opt.step()
    return model


def to_pil(t, s=96): return Image.fromarray((t.permute(1,2,0).detach().cpu().numpy()*255).astype("uint8")).resize((s,s))


@torch.no_grad()
def main():
    torch.manual_seed(0)
    model = AE().to(DEV)
    with torch.enable_grad():
        train(model)
    model.eval()
    # held-out recon quality
    xv, av, _, _, _ = sample_batch(256, 99999)
    xr, zav, zcv = model(xv)
    print(f"[recon] held-out MSE={F.mse_loss(xr,xv):.4f}  z_a<->a corr={np.corrcoef(zav.squeeze(1).cpu(), av.cpu())[0,1]:.3f}")
    # DISENTANGLEMENT diagnostic: is decode SENSITIVE to z_a? (attribute must live in z_a, not z_c)
    d_lo = color_proxy(model.decode(torch.zeros_like(zav), zcv)).mean()
    d_hi = color_proxy(model.decode(torch.ones_like(zav), zcv)).mean()
    print(f"[disentangle] color(z_a=0)={d_lo:.3f} -> color(z_a=1)={d_hi:.3f}  (decode must respond to z_a; gap={d_hi-d_lo:.3f})")

    # test sequence: SAME object (fixed nuisance), monotone rust ramp with an INJECTED dip
    T = 10; pos = torch.full((T,), 32.0, device=DEV); bg = torch.full((T,), 0.4, device=DEV)
    width = torch.full((T,), 14.0, device=DEV)
    a_true = torch.linspace(0.05, 0.95, T, device=DEV).clone()
    a_true[6] = 0.15                                    # injected reversal at frame 6 (looks early-stage)
    seq = render(a_true, pos, bg, width, seed=777)
    cp_in = color_proxy(seq).cpu().numpy()
    za, zc = model.encode(seq)
    za = za.squeeze(1).cpu().numpy()
    za_mono = pava(za)                                  # monotone-by-construction on the LATTENT
    # decode: unconstrained (raw z_a, keeps the dip) vs monotone-latent
    dec_raw = model.decode(torch.tensor(za, device=DEV).unsqueeze(1).float(), zc)
    dec_mono = model.decode(torch.tensor(za_mono, device=DEV).unsqueeze(1).float(), zc)
    cp_raw = color_proxy(dec_raw).cpu().numpy(); cp_mono = color_proxy(dec_mono).cpu().numpy()

    def viol(c): return float(np.mean(np.diff(c) < -0.005))
    print(f"\n[injected dip at frame 6]  a_true={np.round(a_true.cpu().numpy(),2)}")
    print(f"  encoded z_a      = {np.round(za,2)}")
    print(f"  z_a monotone     = {np.round(za_mono,2)}")
    print(f"  COLOR raw-decode = {np.round(cp_raw,3)}   viol={viol(cp_raw):.2f}")
    print(f"  COLOR mono-decode= {np.round(cp_mono,3)}   viol={viol(cp_mono):.2f}")
    print(f"  frame6 color: input={cp_in[6]:.3f} raw={cp_raw[6]:.3f} mono={cp_mono[6]:.3f} "
          f"(neighbours {cp_mono[5]:.3f}/{cp_mono[7]:.3f})")
    # nuisance preserved? compare mono frame6 bar position/bg to neighbours via MSE on non-bar region
    id_mse = float(F.mse_loss(dec_mono[6], dec_mono[5]) )  # rough identity continuity
    print(f"  frame6 mono vs frame5 MSE (identity continuity) = {id_mse:.4f}")

    # montages
    strip = Image.new("RGB", (96*T, 96*3))
    for i in range(T):
        strip.paste(to_pil(seq[i]), (i*96, 0))
        strip.paste(to_pil(dec_raw[i]), (i*96, 96))
        strip.paste(to_pil(dec_mono[i]), (i*96, 192))
    strip.save(os.path.join(WORK, "monotone_arch.png"))
    print("  [montage monotone_arch.png: row1 input(with dip) | row2 raw-decode | row3 monotone-decode]")


if __name__ == "__main__":
    main()
