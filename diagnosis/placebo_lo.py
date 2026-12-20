"""(1) empirical null for the slope test from placebo directions orthogonal to the attribute
axis, which carry each clip's own temporal dependence (camera, lighting, texture drift);
(2) Lo et al. (ICCV 2025) Wholistic/Frame-wise Transition Scores on the same clips.
Input: emb/<GROUP>.npz (e_b32, e_l14: (N,16,D) L2-normalized CLIP image embeddings; a_*: target readouts),
axes.npz (text axes). Output: printed tables + placebo_lo.json."""
import os, sys, json, glob, re, numpy as np
from scipy import stats
D = sys.argv[1] if len(sys.argv) > 1 else "emb"
files = sorted(glob.glob(f"{D}/*.npz")); assert files, "no emb files"
AX = np.load("axes.npz"); rng = np.random.default_rng(0)
T8 = slice(0, 16, 2); TC = stats.t.ppf(0.975, 6); RC = TC / np.sqrt(TC**2 + 6)   # |rho| threshold at T=8
K = 64   # placebo directions per clip
NAME = {"Wan22s12": "Wan22"}
def corr_t(A):   # A (..., T) -> rho along last axis
    t = np.arange(A.shape[-1]) - (A.shape[-1] - 1) / 2
    Ac = A - A.mean(-1, keepdims=True)
    return (Ac @ t) / np.sqrt((Ac**2).sum(-1) * (t @ t) + 1e-30)
G = {}
for f in files:
    g = os.path.basename(f)[:-4]; g = NAME.get(g, g); z = np.load(f, allow_pickle=True)
    G[g] = dict(cat=z["cat"], seed=z["seed"], e32=z["e_b32"].astype(np.float32), a32=z["a_b32"], e14=z["e_l14"].astype(np.float32))
assert "REAL" in G
for g in G:   # the saved embeddings and axes must reproduce the stored target readouts
    for c in np.unique(G[g]["cat"])[:3]:
        i = np.where(G[g]["cat"] == c)[0][:5]; ax = AX[f"b32_{c}"]
        err = np.abs(G[g]["e32"][i] @ (ax / np.linalg.norm(ax)) - G[g]["a32"][i]).max()
        assert err < 5e-3, (g, c, err)
# pooled covariance of frame-to-frame embedding changes (all groups, seed 1, T=8 spacing)
def pooled_cov(key):
    dif = np.concatenate([np.diff(G[g][key][G[g]["seed"] == 1][:, T8], axis=1).reshape(-1, G[g][key].shape[-1]) for g in G])
    return np.cov(dif.T)
res = {}
for enc, ekey in [("b32", "e32"), ("l14", "e14")]:
    C = pooled_cov(ekey); w, V = np.linalg.eigh(C); Csq = V * np.sqrt(np.clip(w, 0, None))
    print(f"\n=== {enc}: placebo null of the slope test (T=8, |rho|>{RC:.3f}), K={K} directions per clip ===")
    print(f"{'group':<28}{'target +':>9}{'target -':>9}{'iso +':>7}{'iso -':>7}{'cov +':>7}{'cov -':>7}  {'S* tgt':>7}{'S* cov':>7}")
    for g in ["REAL"] + sorted(x for x in G if x != "REAL"):
        m = G[g]["seed"] == 1; E = G[g][ekey][m][:, T8]; cats = G[g]["cat"][m]; N, T, Dm = E.shape
        out = {"tgt_pos": [], "tgt_neg": [], "iso_pos": [], "iso_neg": [], "cov_pos": [], "cov_neg": []}
        for c in np.unique(cats):
            ax = AX[f"{enc}_{c}"]; ax = ax / np.linalg.norm(ax); Ec = E[cats == c]
            rt = corr_t(Ec @ ax); out["tgt_pos"] += list(rt > RC); out["tgt_neg"] += list(rt < -RC)
            for kind in ["iso", "cov"]:
                Z = rng.normal(size=(Dm, K)); Z = Z if kind == "iso" else Csq @ Z
                Z = Z - np.outer(ax, ax @ Z); Z /= np.linalg.norm(Z, axis=0, keepdims=True)
                rp = corr_t(np.einsum("ntd,dk->nkt", Ec, Z))            # (n, K)
                out[f"{kind}_pos"] += list((rp > RC).mean(1)); out[f"{kind}_neg"] += list((rp < -RC).mean(1))
        r = {k: float(np.mean(v)) for k, v in out.items()}
        r["Sstar_tgt"] = 1 - r["tgt_pos"] - r["tgt_neg"]; r["Sstar_cov"] = 1 - r["cov_pos"] - r["cov_neg"]
        res.setdefault(enc, {})[g] = r
        print(f"{g:<28}{100*r['tgt_pos']:>8.0f}%{100*r['tgt_neg']:>8.0f}%{100*r['iso_pos']:>6.1f}%{100*r['iso_neg']:>6.1f}%"
              f"{100*r['cov_pos']:>6.1f}%{100*r['cov_neg']:>6.1f}%  {100*r['Sstar_tgt']:>6.0f}%{100*r['Sstar_cov']:>6.0f}%")
# pooled 2023-24 generators
old = [g for g in G if g != "REAL" and not g.startswith(("Wan22", "Hunyuan"))]
for enc in res:
    n = {g: int((G[g]["seed"] == 1).sum()) for g in old}; tot = sum(n.values())
    pool = {k: sum(res[enc][g][k] * n[g] for g in old) / tot for k in res[enc][old[0]]}
    res[enc]["pooled_2023_24"] = pool
    print(f"{enc} pooled 2023-24: target +{100*pool['tgt_pos']:.1f}% -{100*pool['tgt_neg']:.1f}%  cov placebo +{100*pool['cov_pos']:.1f}% -{100*pool['cov_neg']:.1f}%  iso +{100*pool['iso_pos']:.1f}% -{100*pool['iso_neg']:.1f}%")
# Lo et al. (ICCV 2025): Wholistic (first->last) and Frame-wise (consecutive) Transition Scores, all 16 frames, b32
print("\n=== Lo et al. transition scores (b32, 16 frames, seed 1) vs protocol ===")
print(f"{'group':<28}{'WTS':>7}{'FTS':>7}{'rho':>7}{'R':>7}  {'WTS|static':>10}{'WTS|dev':>8}")
lo = {}
for g in ["REAL"] + sorted(x for x in G if x != "REAL"):
    m = G[g]["seed"] == 1; E = G[g]["e32"][m]; cats = G[g]["cat"][m]; A8 = G[g]["a32"][m][:, T8]
    wts = np.zeros(len(E)); fts = np.zeros(len(E))
    for c in np.unique(cats):
        ax = AX[f"b32_{c}"]; ax = ax / np.linalg.norm(ax); i = cats == c
        d = E[i, -1] - E[i, 0]; wts[i] = d @ ax / np.linalg.norm(d, axis=1)
        dd = np.diff(E[i], axis=1); fts[i] = ((dd @ ax) / np.linalg.norm(dd, axis=2)).mean(1)
    rho = corr_t(A8); R = A8.max(1) - A8.min(1); static = np.abs(rho) < RC
    lo[g] = dict(wts=wts.tolist(), fts=fts.tolist(), rho=rho.tolist(), R=R.tolist())
    print(f"{g:<28}{wts.mean():>+7.3f}{fts.mean():>+7.3f}{rho.mean():>+7.2f}{R.mean():>7.3f}  {wts[static].mean():>+10.3f}{wts[~static].mean():>+8.3f}")
allw = np.concatenate([lo[g]["wts"] for g in lo]); allr = np.concatenate([lo[g]["rho"] for g in lo]); allR = np.concatenate([lo[g]["R"] for g in lo])
allf = np.concatenate([lo[g]["fts"] for g in lo])
print("clip-level Spearman over all groups: WTS~rho %.2f  FTS~rho %.2f  WTS~R %.2f  rho~R %.2f" % (
    stats.spearmanr(allw, allr)[0], stats.spearmanr(allf, allr)[0], stats.spearmanr(allw, allR)[0], stats.spearmanr(allr, allR)[0]))
json.dump(dict(placebo=res, lo={g: {k: float(np.mean(v)) for k, v in d.items()} for g, d in lo.items()}), open("placebo_lo.json", "w"), indent=1)
np.savez("lo_clip.npz", **{f"{g}__{k}": np.array(v) for g, d in lo.items() for k, v in d.items()})
