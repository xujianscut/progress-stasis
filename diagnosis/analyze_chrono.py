"""Progress-stasis protocol on REAL + all generators, from raw per-frame readouts.
Input: feats/<GROUP>.npz (a_b32, a_l14: (N,16) per-frame attribute projections; seed, cat, key).
Output: printed tables + results.json. Protocol uses T=8 frames (every other of the 16 stored).
"""
import os, re, sys, json, glob, numpy as np
from scipy import stats

D = sys.argv[1] if len(sys.argv) > 1 else "feats"
files = sorted(glob.glob(f"{D}/*.npz"))
assert files, f"no npz files in {D}"
CATS = ["rusting", "ice_melting", "melting", "fruit_rotting", "plant_dying", "candle_burning", "ripening",
        "water_freezing", "building_construction"]
PAT = re.compile(r"(" + "|".join(sorted(CATS, key=len, reverse=True)) + r")_(\d+)(\.\d+)?\.mp4$")
TAU, ALPHA = 0.05, 0.05
rng = np.random.default_rng(0)
NEW = ("Wan22", "Hunyuan")   # 2025 generators, excluded from the pooled 2023-24 set
is_new = lambda g: g.startswith(NEW)

def pid_of(key):
    m = PAT.search(key); assert m, key
    return "%s_%02d%s" % (m.group(1), int(m.group(2)), m.group(3) or "")

def clip_stats(A):
    """A: (N,T) readout trajectories -> dict of per-clip statistics."""
    N, T = A.shape; t = np.arange(T); tc = stats.t.ppf(1 - ALPHA / 2, T - 2)
    tm = t - t.mean(); b = (A - A.mean(1, keepdims=True)) @ tm / (tm @ tm)
    resid = A - A.mean(1, keepdims=True) - b[:, None] * tm[None]
    s = np.sqrt((resid ** 2).sum(1) / (T - 2)); se = s / np.sqrt(tm @ tm)
    rho = np.array([np.corrcoef(t, a)[0, 1] if a.std() > 0 else 0.0 for a in A])
    R = A.max(1) - A.min(1); Dl = A[:, -1] - A[:, 0]
    return dict(rho=rho, R=R, D=Dl, Stau=(R < TAU).astype(float), Sstar=((np.abs(b) < tc * se) | ((se == 0) & (b == 0))).astype(float),
                sigma=s, slope=b, sig_pos=(b > tc * se).astype(float), sig_neg=(b < -tc * se).astype(float))

def boot(v, n=4000):
    v = np.asarray(v, float); bs = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

def noise_equalized_stasis(A, sigma_target, reps=50):
    """add iid Gaussian noise so that the group's median residual s.d. matches sigma_target; recompute S_tau."""
    s = clip_stats(A)["sigma"]; sg = np.median(s)
    if sg >= sigma_target: return float((clip_stats(A)["Stau"]).mean()), 0.0
    add = np.sqrt(sigma_target ** 2 - sg ** 2)
    vals = [clip_stats(A + rng.normal(0, add, A.shape))["Stau"].mean() for _ in range(reps)]
    return float(np.mean(vals)), float(add)

G = {}
for f in files:
    g = os.path.basename(f)[:-4]; d = np.load(f)
    keys = d["key"]; pids = np.array([pid_of(k) for k in keys])
    G[g] = dict(seed=d["seed"], cat=d["cat"], pid=pids, b32=d["a_b32"], l14=d["a_l14"])
assert "REAL" in G, "REAL group missing"
order = ["REAL"] + sorted([g for g in G if g != "REAL"])
res = {"groups": {}, "tau": TAU, "alpha": ALPHA}

for enc in ["b32", "l14"]:
    real8 = G["REAL"][enc][:, ::2]; sig_real = float(np.median(clip_stats(real8)["sigma"]))
    print(f"\n=== readout CLIP-{enc}, T=8; real median residual s.d. {sig_real:.4f} ===")
    print(f"{'group':<28}{'n(s1)':>6}{'rho':>16}{'R':>8}{'Delta':>8}{'S_tau':>7}{'S*':>7}{'S_tau|eq':>9}{'sigma':>8}{'sig+':>6}{'sig-':>6}")
    for g in order:
        m = G[g]["seed"] == 1; A = G[g][enc][m][:, ::2]; st = clip_stats(A)
        r_m, r_lo, r_hi = boot(st["rho"]); eq, add = noise_equalized_stasis(A, sig_real)
        row = dict(n=int(m.sum()), rho=r_m, rho_lo=r_lo, rho_hi=r_hi, R=float(st["R"].mean()), D=float(st["D"].mean()),
                   Stau=float(st["Stau"].mean()), Sstar=float(st["Sstar"].mean()), Stau_eq=eq, add_sd=add,
                   sigma=float(np.median(st["sigma"])), ncats=int(len(set(G[g]["cat"][m]))),
                   sig_pos=float(st["sig_pos"].mean()), sig_neg=float(st["sig_neg"].mean()))
        res["groups"].setdefault(g, {})[enc] = row
        print(f"{g:<28}{row['n']:>6}  {r_m:+.2f} [{r_lo:+.2f},{r_hi:+.2f}]{row['R']:>8.3f}{row['D']:>+8.3f}"
              f"{100*row['Stau']:>6.0f}%{100*row['Sstar']:>6.0f}%{100*eq:>8.0f}%{row['sigma']:>8.4f}{100*row['sig_pos']:>5.0f}%{100*row['sig_neg']:>5.0f}%")

# ---- prompt-paired comparison (seed 1, CLIP-b32 and l14): real vs each generator on the same prompt
for enc in ["b32", "l14"]:
    print(f"\n=== prompt-paired real minus generator (seed 1, {enc}) ===")
    R = G["REAL"]; rm = R["seed"] == 1
    rs = clip_stats(R[enc][rm][:, ::2]); rmap = {p: (rs["rho"][i], rs["Sstar"][i], rs["R"][i]) for i, p in enumerate(R["pid"][rm])}
    for g in order[1:]:
        m = G[g]["seed"] == 1; gs = clip_stats(G[g][enc][m][:, ::2])
        pairs = [(rmap[p][0] - gs["rho"][i], rmap[p][2] - gs["R"][i]) for i, p in enumerate(G[g]["pid"][m]) if p in rmap]
        if len(pairs) < 5: print(f"{g:<28} only {len(pairs)} pairs"); continue
        dr = np.array([x[0] for x in pairs]); dR = np.array([x[1] for x in pairs])
        w = stats.wilcoxon(dr); wR = stats.wilcoxon(dR)
        res["groups"][g].setdefault("paired", {})[enc] = dict(npairs=len(pairs), drho=float(dr.mean()), p_rho=float(w.pvalue),
                                                               frac_real_higher=float((dr > 0).mean()), dR=float(dR.mean()), p_R=float(wR.pvalue))
        print(f"{g:<28} pairs={len(pairs):>4}  d_rho={dr.mean():+.2f} (real higher {100*(dr>0).mean():.0f}%, p={w.pvalue:.1e})  d_R={dR.mean():+.3f} (p={wR.pvalue:.1e})")

# ---- category level: real vs generator mean, paired over categories (seed 1, b32)
print("\n=== category level (seed 1, b32): real vs mean over 2023-24 generators ===")
cat_rows = []
gens = order[1:]
for c in CATS:
    def cat_mean(g, key):
        m = (G[g]["seed"] == 1) & (G[g]["cat"] == c)
        if m.sum() == 0: return np.nan
        return float(clip_stats(G[g]["b32"][m][:, ::2])[key].mean())
    rr = cat_mean("REAL", "rho"); rS = cat_mean("REAL", "Sstar")
    gold = [g for g in gens if not is_new(g)]
    gr = np.nanmean([cat_mean(g, "rho") for g in gold]); gS = np.nanmean([cat_mean(g, "Sstar") for g in gold])
    cat_rows.append((c, rr, gr, rS, gS)); print(f"{c:<24} real rho {rr:+.2f} gen {gr:+.2f} | real S* {100*rS:.0f}% gen {100*gS:.0f}%")
cr = np.array([[x[1], x[2], x[3], x[4]] for x in cat_rows])
t1 = stats.ttest_rel(cr[:, 0], cr[:, 1]); t2 = stats.ttest_rel(cr[:, 2], cr[:, 3])
loo = [np.delete(cr[:, 0], i).mean() - np.delete(cr[:, 1], i).mean() for i in range(len(cr))]
print(f"paired over {len(cr)} categories: rho t={t1.statistic:.1f} p={t1.pvalue:.1e}; S* t={t2.statistic:.1f} p={t2.pvalue:.1e}; LOO rho gap [{min(loo):+.2f},{max(loo):+.2f}]")
res["category"] = dict(rows=[list(map(lambda v: v if isinstance(v, str) else float(v), x)) for x in cat_rows],
                       t_rho=float(t1.statistic), p_rho=float(t1.pvalue), t_S=float(t2.statistic), p_S=float(t2.pvalue), loo=[float(min(loo)), float(max(loo))])

# ---- seeds: within-prompt spread vs between-prompt spread of rho (b32)
print("\n=== seed variability (b32): per generator, SD of rho across seeds of the same prompt vs across prompts ===")
for g in gens:
    seeds = sorted(set(G[g]["seed"]))
    if len(seeds) < 2: continue
    st = clip_stats(G[g]["b32"][:, ::2]); by = {}
    for i, p in enumerate(G[g]["pid"]): by.setdefault(p, []).append(st["rho"][i])
    within = np.mean([np.std(v, ddof=1) for v in by.values() if len(v) > 1]); between = np.std([np.mean(v) for v in by.values()], ddof=1)
    smean = {str(s): float(st["rho"][G[g]["seed"] == s].mean()) for s in seeds}; sS = {str(s): float(st["Sstar"][G[g]["seed"] == s].mean()) for s in seeds}
    res["groups"][g]["seeds"] = dict(within=float(within), between=float(between), rho_by_seed=smean, Sstar_by_seed=sS)
    print(f"{g:<28} within-prompt SD {within:.2f}  between-prompt SD {between:.2f}  rho by seed {[round(v,2) for v in smean.values()]}  S* by seed {[round(100*v) for v in sS.values()]}")

# ---- readout agreement: per-clip rho between encoders, seed 1
print("\n=== encoder agreement (seed 1): corr of per-clip rho, b32 vs l14 ===")
for g in order:
    m = G[g]["seed"] == 1
    a = clip_stats(G[g]["b32"][m][:, ::2])["rho"]; b = clip_stats(G[g]["l14"][m][:, ::2])["rho"]
    res["groups"][g]["enc_corr"] = float(np.corrcoef(a, b)[0, 1]); print(f"{g:<28} r={np.corrcoef(a,b)[0,1]:.2f}")

# ---- T=16 robustness of the headline (b32)
print("\n=== T=16 frames (b32, seed 1) ===")
for g in order:
    m = G[g]["seed"] == 1; st = clip_stats(G[g]["b32"][m])
    res["groups"][g]["T16"] = dict(rho=float(st["rho"].mean()), Sstar=float(st["Sstar"].mean()))
    print(f"{g:<28} rho={st['rho'].mean():+.2f}  S*={100*st['Sstar'].mean():.0f}%")

# ---- direction of detectable trends: pooled generators vs real (seed 1, both encoders)
print("\n=== direction of significant trends (seed 1) ===")
res["direction"] = {}
for enc in ["b32", "l14"]:
    def counts(gl):
        P = N = n = 0
        for g in gl:
            m = G[g]["seed"] == 1; st = clip_stats(G[g][enc][m][:, ::2]); P += int(st["sig_pos"].sum()); N += int(st["sig_neg"].sum()); n += int(m.sum())
        return P, N, n
    old = [g for g in gens if not is_new(g)]
    for name, gl in [("REAL", ["REAL"]), ("generators_2023_24", old)] + [(g, [g]) for g in gens if is_new(g)]:
        P, N, n = counts(gl); bt = stats.binomtest(P, P + N, 0.5)
        res["direction"][f"{enc}_{name}"] = dict(pos=P, neg=N, n=n, frac_pos=P / max(P + N, 1), p=float(bt.pvalue))
        print(f"{enc} {name:<11} n={n:5d} sig+ {P:4d} ({100*P/n:.0f}%)  sig- {N:4d} ({100*N/n:.0f}%)  forward share {P/max(P+N,1):.2f}  binom p={bt.pvalue:.2g}")
    allg = np.concatenate([clip_stats(G[g][enc][G[g]["seed"] == 1][:, ::2])["rho"] for g in old])
    allS = np.concatenate([clip_stats(G[g][enc][G[g]["seed"] == 1][:, ::2])["Sstar"] for g in old])
    r_m, r_lo, r_hi = boot(allg)
    res["direction"][f"{enc}_pooled"] = dict(rho=r_m, rho_lo=r_lo, rho_hi=r_hi, Sstar=float(allS.mean()), n=int(len(allg)))
    print(f"{enc} pooled 2023-24 generators rho {r_m:+.3f} [{r_lo:+.3f},{r_hi:+.3f}]  S* {100*allS.mean():.0f}%  n={len(allg)}")

json.dump(res, open(f"{D}/results.json", "w"), indent=1)
print("\nsaved", f"{D}/results.json")
