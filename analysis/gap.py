"""Where is our PAIEC loss? Per-budget Brier on the dev pools for:
  EB      our final run-level empirical-Bayes method (/srv/swarm/baseline_eb)
  PAIR    oracle that knows each pair's true success rate (no item information): the floor for item-blind methods
  ITEM_b  item difficulty learned from OTHER subjects' answers (leave-this-pair-out Rasch), subject offset from the
          pair's first b acquisition labels (shrunk): what a perfect item-difficulty predictor could reach
  ITEM_in in-sample Rasch (sees every label, also the evaluation ones): an optimistic ceiling
  python3 gap.py <pool: nat|ext> [n_runs]"""
import json
import math
import pickle
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, "/srv/swarm/eval")
from swarmlib import BUD, W, InProcess, evaluate  # noqa: E402

pool = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 100
runs = pickle.load(open(f"/srv/swarm/data/runs_dev_{pool}.pkl", "rb"))[:N]
pr0 = runs[0][0]
print("pair keys:", sorted(pr0.keys()), "| item keys:", sorted(pr0["eval"][0][0].keys()))


def sk(s):
    return json.dumps(s, sort_keys=True, default=str)


def ik(it):
    return (it.get("item_content") or "")[:400] + "\x00" + str(it.get("item_features") or "")[:200]


# ---- all responses per benchmark, deduplicated per (subject, item)
resp = defaultdict(dict)                        # bench -> {(subj, item): y}
for run in runs:
    for p in run:
        for it, y in p["acq"] + p["eval"]:
            resp[p["bench"]][(sk(p["subject"]), ik(it))] = int(y)
print("benchmarks", len(resp), "responses", sum(len(v) for v in resp.values()),
      "mean subjects per item %.1f" % np.mean([len({s for s, i in v if i == ii}) for v in list(resp.values())[:5]
                                                for ii in list({i for _, i in v})[:50]]))


def rasch(data, iters=60, lam=0.5):
    """data: list of (subj, item, y). Returns theta, b dicts (L2-regularised Rasch by alternating Newton)."""
    S = sorted({d[0] for d in data})
    I = sorted({d[1] for d in data})
    si = {s: k for k, s in enumerate(S)}
    ii = {i: k for k, i in enumerate(I)}
    s_idx = np.array([si[d[0]] for d in data])
    i_idx = np.array([ii[d[1]] for d in data])
    y = np.array([d[2] for d in data], float)
    th = np.zeros(len(S))
    b = np.zeros(len(I))
    for _ in range(iters):
        for which in (0, 1):
            z = th[s_idx] - b[i_idx]
            p = 1 / (1 + np.exp(-z))
            g = y - p
            w = p * (1 - p)
            if which == 0:
                gs = np.bincount(s_idx, g, len(S)) - lam * th
                hs = np.bincount(s_idx, w, len(S)) + lam
                th += gs / hs
            else:
                gi = -np.bincount(i_idx, g, len(I)) - lam * b
                hi = np.bincount(i_idx, w, len(I)) + lam
                b += gi / hi
    return {s: th[si[s]] for s in S}, {i: b[ii[i]] for i in I}


cache_lpo = {}


def item_b_lpo(bench, subj):
    key = (bench, subj)
    if key not in cache_lpo:
        data = [(s, i, y) for (s, i), y in resp[bench].items() if s != subj]
        cache_lpo[key] = rasch(data)[1] if data else {}
    return cache_lpo[key]


cache_in = {}


def item_in(bench):
    if bench not in cache_in:
        cache_in[bench] = rasch([(s, i, y) for (s, i), y in resp[bench].items()])
    return cache_in[bench]


def sg(z):
    return 1 / (1 + math.exp(-max(-30, min(30, z))))


def offset_fit(b_items, labels, prior_mu=0.0, prior_prec=1.0):
    """MAP subject offset theta for one pair given item difficulties and its revealed labels."""
    th = prior_mu
    for _ in range(25):
        g, h = -prior_prec * (th - prior_mu), prior_prec
        for bj, y in zip(b_items, labels):
            p = sg(th - bj)
            g += y - p
            h += p * (1 - p)
        th += g / h
    return th


rows = {k: [] for k in ["EB", "PAIR", "ITEM", "ITEM_in"]}
eb_alc, _ = evaluate(runs, InProcess("/srv/swarm/baseline_eb"))
for run in runs:
    per = {k: [0.0] * len(BUD) for k in ["PAIR", "ITEM", "ITEM_in"]}
    for p in run:
        s = sk(p["subject"])
        ys = [y for _, y in p["eval"]]
        # PAIR oracle
        pp = min(max(p["p"], 0.005), 0.995)
        bp = sum((pp - y) ** 2 for y in ys) / len(ys)
        # ITEM_in
        th_in, b_in = item_in(p["bench"])
        bi = sum((sg(th_in[s] - b_in[ik(it)]) - y) ** 2 for it, y in p["eval"]) / len(ys)
        # ITEM leave-pair-out: difficulties from other subjects; offset from first b own labels (prior = typical subject)
        b_lpo = item_b_lpo(p["bench"], s)
        mu_b = float(np.mean(list(b_lpo.values()))) if b_lpo else 0.0
        for t, bud in enumerate(BUD):
            acq = p["acq"][:bud]
            th = offset_fit([b_lpo.get(ik(it), mu_b) for it, _ in acq], [y for _, y in acq], prior_mu=0.0, prior_prec=0.5)
            br = sum((min(max(sg(th - b_lpo.get(ik(it), mu_b)), 0.005), 0.995) - y) ** 2 for it, y in p["eval"]) / len(ys)
            per["ITEM"][t] += br / len(run)
            per["PAIR"][t] += bp / len(run)
            per["ITEM_in"][t] += bi / len(run)
    for k in per:
        rows[k].append(per[k])


def alc(v):
    return sum(w * x for w, x in zip(W, v))


print(f"\n[{pool}] {len(runs)} runs; Brier per budget {BUD} and ALC")
print(f"  EB      ALC {np.mean(eb_alc):.4f}")
for k in ["PAIR", "ITEM", "ITEM_in"]:
    m = np.mean(np.array(rows[k]), axis=0)
    print(f"  {k:7s} ALC {alc(m):.4f}  per budget " + " ".join(f"{x:.4f}" for x in m))
