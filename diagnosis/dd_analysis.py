"""Sect. 4 'Stasis is not low motion': VBench Dynamic Degree vs attribute progress (seed 1, CLIP B/32, T=8).
Usage: python dd_analysis.py  (needs feats/*.npz and dd/*.json)"""
import glob, json, os, re, numpy as np
from scipy import stats
CATS = ["rusting","ice_melting","melting","fruit_rotting","plant_dying","candle_burning","ripening","water_freezing","building_construction"]
PAT = re.compile(r"(" + "|".join(sorted(CATS, key=len, reverse=True)) + r")_(\d+)(\.\d+)?\.mp4$")
def pid_of(k):
    m = PAT.search(k); assert m, k; return "%s_%02d%s" % (m.group(1), int(m.group(2)), m.group(3) or "")
def clip(A):
    T = A.shape[1]; t = np.arange(T); tc = stats.t.ppf(.975, T-2); tm = t - t.mean()
    b = (A - A.mean(1, keepdims=True)) @ tm / (tm @ tm); r = A - A.mean(1, keepdims=True) - b[:, None]*tm
    se = np.sqrt((r**2).sum(1)/(T-2))/np.sqrt(tm@tm)
    rho = np.array([np.corrcoef(t, a)[0, 1] if a.std() > 0 else 0. for a in A])
    return rho, (np.abs(b) < tc*se), (b > tc*se)
fs = sorted(glob.glob("dd/*.json")); assert fs
rows = []; out = {}
for f in fs:
    g = os.path.basename(f)[:-5]
    if g.startswith("Wan22s") or not os.path.exists(f"feats/{g}.npz"): continue
    dd = json.load(open(f)); z = np.load(f"feats/{g}.npz")
    m = z["seed"] == 1; A = z["a_b32"][m][:, ::2].astype(np.float64); pids = [pid_of(k) for k in z["key"][m]]
    rho, stat, fwd = clip(A)
    keep = [i for i, p in enumerate(pids) if p in dd]; assert len(keep) >= 0.9*len(pids), (g, len(keep), len(pids))
    fl = np.array([dd[pids[i]]["flow"] for i in keep]); dy = np.array([dd[pids[i]]["dynamic"] for i in keep], float)
    rho, stat, fwd = rho[keep], stat[keep], fwd[keep]
    out[g] = dict(n=len(keep), dyn=dy.mean(), flow=float(np.median(fl)), dyn_given_static=float(dy[stat].mean()) if stat.any() else None,
                  r_flow_rho=float(stats.spearmanr(fl, rho)[0]))
    rows.append((g, fl, dy, rho, stat, fwd))
    o = out[g]; print(f"{g:28s} n={o['n']:3d} dynamic {o['dyn']:.2f}  median flow {o['flow']:.2f}  dynamic|no-trend {o['dyn_given_static']:.2f}  spearman(flow,rho) {o['r_flow_rho']:+.2f}")
gen = [r for r in rows if r[0] not in ("REAL",) and not r[0].startswith(("Wan22", "Hunyuan"))]
if gen:
    fl = np.concatenate([r[1] for r in gen]); dy = np.concatenate([r[2] for r in gen]); rho = np.concatenate([r[3] for r in gen]); st = np.concatenate([r[4] for r in gen])
    print(f"\n2023-24 pooled n={len(fl)}: dynamic {dy.mean():.2f}; among no-trend clips dynamic {dy[st].mean():.2f} (n={st.sum()}); spearman(flow,rho) {stats.spearmanr(fl,rho)[0]:+.2f}; spearman(flow,|rho|) {stats.spearmanr(fl,np.abs(rho))[0]:+.2f}")
    out["pooled_2023_24"] = dict(n=int(len(fl)), dyn=float(dy.mean()), dyn_given_static=float(dy[st].mean()), r=float(stats.spearmanr(fl, rho)[0]))
allr = rows
fl = np.concatenate([r[1] for r in allr]); rho = np.concatenate([r[3] for r in allr]); fw = np.concatenate([r[5] for r in allr]); dy = np.concatenate([r[2] for r in allr])
print(f"all clips n={len(fl)}: spearman(flow,rho) {stats.spearmanr(fl,rho)[0]:+.2f}; forward-trend clips judged static by DD {1-dy[fw].mean():.2f} (n={fw.sum()})")
for g, fl1, dy1, rho1, st1, fw1 in rows:
    if g in ("REAL", "Wan22", "HunyuanVideo15"): print(f"  {g}: forward-trend clips judged static by DD {1-dy1[fw1].mean():.2f} (n={fw1.sum()})")
json.dump(out, open("dd_summary.json", "w"), indent=1)
