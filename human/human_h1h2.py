"""Blind human studies H1 (time-lapse clips, 7 sources) and H2 (repaired Stable Diffusion filmstrips, 6 conditions).
Inputs: answers/H1_*.csv, answers/H2_*.csv, key_H1.json, key_H2.json, ../diagnosis/feats/<source>.npz. Output: human_h1h2.json."""
import csv, io, json, glob, os, itertools, numpy as np
from scipy import stats
H = "answers"; rng = np.random.default_rng(0)
def load(f): return list(csv.DictReader(io.StringIO(open(f, encoding="utf-8-sig").read())))
def boot(v, n=10000):
    v = np.asarray(v, float); b = v[rng.integers(0, len(v), (n, len(v)))].mean(1); return v.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)
def kalpha_interval(M):  # M: raters x items, no missing
    M = np.asarray(M, float); m, n = M.shape; Do = sum(((M[:, j][:, None] - M[:, j][None]) ** 2).sum() for j in range(n)) / (m - 1) / (n * m)
    allv = M.ravel(); De = ((allv[:, None] - allv[None]) ** 2).sum() / (len(allv) * (len(allv) - 1)); return 1 - Do / De
def kalpha_nominal(M):
    M = np.asarray(M); m, n = M.shape; cats = sorted(set(M.ravel()))
    o = np.zeros((len(cats),) * 2)
    for j in range(n):
        col = [cats.index(x) for x in M[:, j]]
        for a, b in itertools.permutations(range(m), 2): o[col[a], col[b]] += 1 / (m - 1)
    nc = o.sum(1); N = nc.sum(); Do = (o.sum() - np.trace(o)) / N; De = (N * N - (nc ** 2).sum()) / (N * (N - 1)); return 1 - Do / De

# ---------------- H1 ----------------
K1 = json.load(open("key_H1.json"))
F1 = sorted(glob.glob(f"{H}/H1_*.csv")); assert len(F1) >= 3, F1
R1 = {os.path.basename(f)[3:-4]: {r["item"]: r for r in load(f)} for f in F1}
for a, d in R1.items(): assert set(d) == set(K1), a; assert all(r["advance_0to4"] != "" for r in d.values())
items = sorted(K1); raters = sorted(R1)
src = {i: K1[i].split("|")[0] for i in items}; pid = {i: K1[i].split("|")[1] for i in items}
ADV = np.array([[float(R1[a][i]["advance_0to4"]) for i in items] for a in raters])
CHG = np.array([[R1[a][i]["visible_change"] == "yes" for i in items] for a in raters], float)
BCK = np.array([[R1[a][i]["backwards"] == "yes" for i in items] for a in raters], float)
rho = {}
for s in set(src.values()):
    d = np.load(f"../diagnosis/feats/{s}.npz", allow_pickle=True)
    for i in items:
        if src[i] != s: continue
        m = np.where((d["pid"] == pid[i]) & (d["seed"] == 1))[0]; assert len(m) == 1, (s, pid[i])
        a = d["a_b32"][m[0]][::2]; rho[i] = np.corrcoef(np.arange(len(a)), a)[0, 1]
r = np.array([rho[i] for i in items])
GROUP = lambda s: "REAL" if s == "REAL" else ("Wan22" if s == "Wan22" else "gen2324")
print(f"H1: raters {raters}, {len(items)} clips")
print(f"{'source':14s} n  advance [95% CI]       change  backward  backward|change  rho")
order = ["REAL"] + sorted(s for s in set(src.values()) if s not in ("REAL", "Wan22")) + ["Wan22"]
out = {"H1": {}, "H2": {}}
for s in order + ["gen2324"]:
    idx = [j for j, i in enumerate(items) if (src[i] == s if s != "gen2324" else GROUP(src[i]) == "gen2324")]
    m, lo, hi = boot(ADV[:, idx].mean(0)); ch = CHG[:, idx].mean(); bk = BCK[:, idx].mean()
    bkc = BCK[:, idx][CHG[:, idx] == 1].mean()
    print(f"{s:14s} {len(idx):3d} {m:.2f} [{lo:.2f},{hi:.2f}]   {ch:.2f}    {bk:.2f}     {bkc:.2f}          {r[idx].mean():+.2f}")
    out["H1"][s] = dict(n=len(idx), adv=[m, lo, hi], change=ch, backward=bk, backward_given_change=bkc, rho=float(r[idx].mean()))
print("per rater mean advance: REAL / gen2324 / Wan22")
for k, a in enumerate(raters):
    v = [ADV[k, [j for j, i in enumerate(items) if GROUP(src[i]) == g]].mean() for g in ["REAL", "gen2324", "Wan22"]]
    print(f"  {a:6s} {v[0]:.2f} / {v[1]:.2f} / {v[2]:.2f}   r(rating, rho) {stats.pearsonr(ADV[k], r)[0]:+.2f}")
    out["H1"].setdefault("raters", {})[a] = dict(real=v[0], gen=v[1], wan=v[2], r=float(stats.pearsonr(ADV[k], r)[0]))
mr = ADV.mean(0); pr = stats.pearsonr(mr, r); sr = stats.spearmanr(mr, r)
print(f"clip-level mean rating vs rho: Pearson {pr[0]:+.2f} (p={pr[1]:.1e}), Spearman {sr[0]:+.2f}")
print(f"Krippendorff alpha: advance (interval) {kalpha_interval(ADV):.2f}; change (nominal) {kalpha_nominal(CHG):.2f}; backward (nominal) {kalpha_nominal(BCK):.2f}")
pw = [stats.spearmanr(ADV[a], ADV[b])[0] for a, b in itertools.combinations(range(len(raters)), 2)]; print("pairwise Spearman advance", np.round(pw, 2))
# paired by prompt: real minus each group
for g in ["gen2324", "Wan22"]:
    diffs = []
    for p in sorted(set(pid.values())):
        jr = [j for j, i in enumerate(items) if pid[i] == p and src[i] == "REAL"]; jg = [j for j, i in enumerate(items) if pid[i] == p and GROUP(src[i]) == g]
        diffs.append(ADV[:, jr].mean() - ADV[:, jg].mean())
    m, lo, hi = boot(diffs); w = stats.wilcoxon(diffs) if np.any(np.array(diffs) != 0) else None
    print(f"paired by prompt, REAL minus {g}: {m:+.2f} [{lo:+.2f},{hi:+.2f}]  (18 prompts; Wilcoxon p={w.pvalue:.1e})")
    out["H1"][f"paired_real_minus_{g}"] = [m, lo, hi, float(w.pvalue)]
inc = ((CHG == 0) & (ADV > 0)).mean(); inc2 = ((CHG == 0) & (BCK == 1)).mean(); print(f"inconsistent answers: no change but advance>0 {inc:.2f}; no change but backward {inc2:.2f}")
out["H1"]["alpha_adv"] = kalpha_interval(ADV); out["H1"]["r_clip"] = float(pr[0])

# ---------------- H2 ----------------
K2 = json.load(open("key_H2.json"))
F2 = sorted(glob.glob(f"{H}/H2_*.csv")); assert len(F2) >= 3, F2
R2 = {os.path.basename(f)[3:-4]: {r["item"]: r for r in load(f)} for f in F2}
for a, d in R2.items(): assert set(d) == set(K2), a
it2 = sorted(K2); meth = {i: K2[i].split("|")[2] for i in it2}
ra2 = sorted(R2); out["H2"]["raters"] = ra2
BK2 = np.array([[R2[a][i]["backwards"] == "yes" for i in it2] for a in ra2], float)
PG2 = np.array([[float(R2[a][i]["progress_frame6"]) for i in it2] for a in ra2])
SM2 = np.array([[{"yes": 1.0, "partly": 0.5, "no": 0.0}[R2[a][i]["same_object"]] for i in it2] for a in ra2])
print(f"\nH2: raters {ra2}, {len(it2)} strips")
print(f"{'condition':10s} n  backward [95% CI]     frame-6 progress    same object (yes=1, partly=.5)")
for mth in ["truth", "none", "guidance", "resample", "clamp", "isotonic"]:
    idx = [j for j, i in enumerate(it2) if meth[i] == mth]
    b = boot(BK2[:, idx].mean(0)); p = boot(PG2[:, idx].mean(0)); s = boot(SM2[:, idx].mean(0)); out["H2"].setdefault(mth, {})
    print(f"{mth:10s} {len(idx):2d} {b[0]:.2f} [{b[1]:.2f},{b[2]:.2f}]   {p[0]:.2f} [{p[1]:.2f},{p[2]:.2f}]   {s[0]:.2f} [{s[1]:.2f},{s[2]:.2f}]")
    out["H2"][mth] = dict(backward=b, prog=p, same=s)
print(f"Krippendorff alpha: backward {kalpha_nominal(BK2):.2f}; frame-6 progress (interval) {kalpha_interval(PG2):.2f}; same object (interval) {kalpha_interval(SM2):.2f}")
json.dump(out, open("human_h1h2.json", "w"), indent=1, default=float)

PROBE_BACK = dict(truth=0.19, none=0.88, guidance=0.74, resample=0.34, clamp=0.42, isotonic=0.46)  # Table tab:sd
hb = [out["H2"][m]["backward"][0] for m in PROBE_BACK]; print(f"human vs probe backward over 6 conditions: r={stats.pearsonr(hb, list(PROBE_BACK.values()))[0]:.2f}")
json.dump(out, open("human_h1h2.json", "w"), indent=1, default=float)
