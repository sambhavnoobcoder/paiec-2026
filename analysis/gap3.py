"""Realistic lever 1: subject-ability prior on top of the run-level EB (only information available at test time).
For each pair at each budget (scorer protocol: labeled = first b acquisition labels of EVERY pair in the run):
  mu    = cross-subject benchmark mean from OTHER pairs' labels in the run, (k_o + 1) / (n_o + 2)   [as our EB]
  delta = kappa * (a_S - mean a of the other subjects seen on that benchmark), a_S = the model's strength on the
          TRAINING benchmarks (relative logit, by normalized_name, shrunk); with no other subjects: kappa * a_S
  prior = sigmoid(logit(mu) + delta); prediction = (k + M * prior) / (n + M)
kappa = 0 is our EB formula with fixed M; the difference isolates the ability prior.
  python gap3.py <pool> [n_runs]"""
import json
import math
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/srv/swarm/eval")
from swarmlib import BUD, W  # noqa: E402

pool = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 100
runs = pickle.load(open(f"/srv/swarm/data/runs_dev_{pool}.pkl", "rb"))[:N]


def lg(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def sg(z):
    return 1 / (1 + math.exp(-max(-30, min(30, z))))


tp = pd.read_parquet("/srv/swarm/data/train/pairs.parquet")
tp["lr"] = [lg((c + 0.5) / (n + 1)) for c, n in zip(tp.n_correct, tp.n_items)]
tp["rel"] = tp.lr - tp.groupby("benchmark").lr.transform("mean")
ab = tp.groupby("normalized_name").rel.agg(["mean", "count"])
ABIL = {k: float(m * c / (c + 3.0)) for k, (m, c) in ab.iterrows()}
cover = np.mean([p["subject"].get("normalized_name", "") in ABIL for r in runs for p in r])
print(f"[{pool}] {len(runs)} runs; pairs whose model name has a training ability: {cover:.0%}")

GRID = [(k, m) for k in (0.0, 0.25, 0.5, 0.75, 1.0) for m in (1.4, 3.0)]
res = {g: [] for g in GRID}
for run in runs:
    per = {g: [0.0] * len(BUD) for g in GRID}
    for t, bud in enumerate(BUD):
        own = []
        for p in run:
            ly = [y for _, y in p["acq"][:bud]]
            own.append((p["bench"], sum(ly), len(ly)))
        for i, p in enumerate(run):
            b, k, n = own[i]
            ko = sum(o[1] for j, o in enumerate(own) if j != i and o[0] == b)
            no = sum(o[2] for j, o in enumerate(own) if j != i and o[0] == b)
            mu = (ko + 1.0) / (no + 2.0)
            a = ABIL.get(p["subject"].get("normalized_name", ""), 0.0)
            oth = [ABIL.get(q["subject"].get("normalized_name", ""), 0.0) for j, q in enumerate(run)
                   if j != i and q["bench"] == b and own[j][2] > 0]
            rel = a - (sum(oth) / len(oth) if oth else 0.0)
            ys = [y for _, y in p["eval"]]
            for g in GRID:
                kap, M = g
                prior = sg(lg(mu) + kap * rel)
                q = min(max((k + M * prior) / (n + M), 0.005), 0.995)
                per[g][t] += sum((q - y) ** 2 for y in ys) / len(ys) / len(run)
    for g in GRID:
        res[g].append(per[g])


def alc(v):
    return sum(w * x for w, x in zip(W, v))


base = {M: np.array([alc(v) for v in res[(0.0, M)]]) for M in (1.4, 3.0)}
print(f"[{pool}] ALC (lower is better); gain = EB-formula ALC minus this, x1000, with a run-level 95% bootstrap CI")
rng = np.random.default_rng(0)
for g in GRID:
    a = np.array([alc(v) for v in res[g]])
    d = (base[g[1]] - a) * 1000
    bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
    m = np.mean(np.array(res[g]), axis=0)
    print(f"  kappa={g[0]:.2f} M={g[1]:.1f}  ALC {a.mean():.4f}  gain {d.mean():+5.1f} [{np.percentile(bs, 2.5):+5.1f},{np.percentile(bs, 97.5):+5.1f}]"
          "   B: " + " ".join(f"{x:.4f}" for x in m))
