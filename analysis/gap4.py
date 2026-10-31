"""Re-centre the EB prior on the hidden pool. Hidden pair accuracies (entrant reports: median ~0.27, ~15% <= 0.05,
roughly uniform, E[p(1-p)] ~0.16) fit Beta(0.7, 1.3). Pairs of the dev pool are importance-weighted to that shape.
Variants: prediction = (k + M * prior) / (n + M), prior = partner-pooled mean shrunk toward m0:
   prior = (k_o + S * m0) / (n_o + S)   (k_o, n_o = other subjects' labels on the same benchmark in the run)
B0 with no labels anywhere -> m0.  Current EB ~ m0 = 0.5, S = 2, M = 1.4.
  python gap4.py <pool> [n_runs]"""
import math
import pickle
import sys

import numpy as np

sys.path.insert(0, "/srv/swarm/eval")
from swarmlib import BUD, W  # noqa: E402

pool = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 120
runs = pickle.load(open(f"/srv/swarm/data/runs_dev_{pool}.pkl", "rb"))[:N]
A, B = 0.7, 1.3
edges = np.linspace(0, 1, 11)
ps = np.array([p["p"] for r in runs for p in r])
emp = np.histogram(ps, edges)[0] / len(ps)


def beta_mass(a, b, lo, hi, n=200):
    x = np.linspace(lo, hi, n + 1)[1:-1] if lo > 0 else np.linspace(1e-6, hi, n)
    x = np.clip(x, 1e-6, 1 - 1e-6)
    return float(np.mean(x ** (a - 1) * (1 - x) ** (b - 1)) * (hi - lo))


tgt = np.array([beta_mass(A, B, lo, hi) for lo, hi in zip(edges[:-1], edges[1:])])
tgt /= tgt.sum()
wbin = np.where(emp > 0, tgt / np.maximum(emp, 1e-9), 0)
print(f"[{pool}] pair-rate histogram (dev): " + " ".join(f"{x:.2f}" for x in emp))
print(f"[{pool}] Beta({A},{B}) target:      " + " ".join(f"{x:.2f}" for x in tgt))


def wt(p):
    return wbin[min(int(p * 10), 9)]


GRID = [(m0, S, M) for m0 in (0.5, 0.4, 0.35, 0.3) for S in (2.0,) for M in (1.0, 1.4, 2.0)]
tot = {g: {"w": [0.0] * 6, "u": [0.0] * 6} for g in GRID}
den = {"w": 0.0, "u": 0.0}
for run in runs:
    for t, bud in enumerate(BUD):
        own = [(p["bench"], sum(y for _, y in p["acq"][:bud]), len(p["acq"][:bud])) for p in run]
        for i, p in enumerate(run):
            b, k, n = own[i]
            ko = sum(o[1] for j, o in enumerate(own) if j != i and o[0] == b)
            no = sum(o[2] for j, o in enumerate(own) if j != i and o[0] == b)
            ys = [y for _, y in p["eval"]]
            w = wt(p["p"])
            if t == 0:
                den["w"] += w
                den["u"] += 1
            for g in GRID:
                m0, S, M = g
                prior = (ko + S * m0) / (no + S)
                q = min(max((k + M * prior) / (n + M), 0.005), 0.995)
                br = sum((q - y) ** 2 for y in ys) / len(ys)
                tot[g]["w"][t] += w * br
                tot[g]["u"][t] += br


def alc(v, d):
    return sum(wv * x / d for wv, x in zip(W, v))


cur = (0.5, 2.0, 1.4)
print(f"[{pool}] ALC hidden-like (weighted) | unweighted | per-budget Brier (weighted); current EB = m0 .5 M 1.4")
for g in GRID:
    tag = "  <- current" if g == cur else ""
    print(f"  m0={g[0]:.2f} M={g[2]:.1f}  {alc(tot[g]['w'], den['w']):.4f} | {alc(tot[g]['u'], den['u']):.4f} | "
          + " ".join(f"{x / den['w']:.4f}" for x in tot[g]["w"]) + tag)
