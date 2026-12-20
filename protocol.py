"""The progress-stasis protocol for irreversible processes in video.

A clip is summarized by T readouts a_1..a_T of one attribute (T = 8 uniform frames in the paper), where the readout is
oriented so that the process should increase it, e.g. a CLIP direction "rusty metal" minus "clean metal".

  progress  rho    Pearson correlation between the readout and time
  stasis    S*     no detectable linear trend: |OLS slope| below the two-sided t critical value with T-2 d.o.f.
  trend     sig+/- a detectable trend in the correct / in the reverse direction
  range     R      max_t a_t - min_t a_t, and range stasis S_tau = (R < tau), reported for reference

Report rho, S* and sig+/sig- together, for the generator and for reference footage of the same prompts.

Usage:
  python protocol.py readouts.csv                    # one clip per row, one column per frame
  python protocol.py readouts.npy [--tau 0.05] [--alpha 0.05]
  python protocol.py diagnosis/feats/Wan22.npz --key a_b32 --every 2 --seed 1
"""
import argparse
import numpy as np
from scipy import stats


def clip_stats(a, tau=0.05, alpha=0.05):
    """a: (N, T) readouts -> dict of (N,) arrays."""
    a = np.atleast_2d(np.asarray(a, dtype=float)); T = a.shape[1]
    assert T >= 4, "at least four frames are needed for the slope test"
    t = np.arange(T) - (T - 1) / 2; c = a - a.mean(1, keepdims=True)
    ct = (c * t).sum(1); slope = ct / (t @ t); res = c - slope[:, None] * t
    se = np.sqrt((res ** 2).sum(1) / (T - 2) / (t @ t)); crit = stats.t.ppf(1 - alpha / 2, T - 2) * se
    norm = np.sqrt((c ** 2).sum(1) * (t @ t)); rng = np.ptp(a, axis=1)
    up, down = slope > crit, slope < -crit
    return dict(progress=np.divide(ct, norm, out=np.zeros(len(a)), where=norm > 0), stasis=~(up | down),
                trend_up=up, trend_down=down, range=rng, range_stasis=rng < tau, slope=slope)


def summarize(a, tau=0.05, alpha=0.05, n_boot=4000, seed=0):
    """Group means with bootstrap 95% intervals over clips."""
    rng = np.random.default_rng(seed); out = {}
    for k, v in clip_stats(a, tau, alpha).items():
        v = v.astype(float); b = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
        out[k] = (v.mean(), *np.percentile(b, [2.5, 97.5]))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("readouts"); ap.add_argument("--key", default="a_b32", help="array name inside an .npz file")
    ap.add_argument("--every", type=int, default=1, help="keep every k-th frame")
    ap.add_argument("--seed", type=int, help="for the .npz files of this repository: keep one generation seed")
    ap.add_argument("--tau", type=float, default=0.05); ap.add_argument("--alpha", type=float, default=0.05)
    p = ap.parse_args()
    if p.readouts.endswith(".npz"):
        z = np.load(p.readouts); A = z[p.key]
        if p.seed is not None: A = A[z["seed"] == p.seed]
    else:
        A = np.load(p.readouts) if p.readouts.endswith(".npy") else np.loadtxt(p.readouts, delimiter=",", ndmin=2)
    A = A[:, ::p.every]; print(f"{len(A)} clips, {A.shape[1]} frames")
    for k, (m, lo, hi) in summarize(A, p.tau, p.alpha).items(): print(f"{k:<13} {m:+.3f}  [{lo:+.3f}, {hi:+.3f}]")
