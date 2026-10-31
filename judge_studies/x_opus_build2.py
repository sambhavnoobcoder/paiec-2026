"""Inputs for the Opus pipeline dry run: 120 dev pairs x 30 items (15 acquisition + 15 evaluation), blinded.

Server outputs in /root/paiec/x_opus3/: in/pipe_NN.json (5 pairs per chunk), truth.json (pair -> subject, bench, acq/eval
items with labels in stream order; used ONLY by the simulator).
"""
import hashlib
import json
import os
import pickle
import random

import sys
SPLIT, OUT, NPAIRS, PER = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
EXCL = set(json.load(open("/root/paiec/x_opus3/truth.json")).keys()) and {json.dumps(v["subject"], sort_keys=True) + v["bench"] for v in json.load(open("/root/paiec/x_opus3/truth.json")).values()}
os.makedirs(f"{OUT}/in", exist_ok=True)
rng = random.Random(31)
seen, pool = set(), []
for kind in ("nat", "ext", "dense"):
    for run in pickle.load(open(f"/srv/swarm/data/runs_{SPLIT}_{kind}.pkl", "rb")):
        for pr in run:
            key = json.dumps(pr["subject"], sort_keys=True) + pr["bench"]
            if key in seen or key in EXCL or len(pr["acq"]) < 15 or len(pr["eval"]) < 15:
                continue
            seen.add(key)
            pool.append(pr)
byb = {}
for pr in pool:
    byb.setdefault(pr["bench"], []).append(pr)
pick = []
for b in sorted(byb):
    rng.shuffle(byb[b])
    pick += byb[b][:PER]
rng.shuffle(pick)
pick = pick[:NPAIRS]
truth, rows = {}, []
for i, pr in enumerate(pick):
    pid = f"{SPLIT[0]}{i:03d}"
    acq, ev = pr["acq"][:15], pr["eval"][:15]
    items, tl = [], []
    order = [("acq", j, it, y) for j, (it, y) in enumerate(acq)] + [("eval", j, it, y) for j, (it, y) in enumerate(ev)]
    rng.shuffle(order)                                   # the judge must not know which items are acquisition items
    for n, (part, j, it, y) in enumerate(order, 1):
        items.append({"n": n, "features": it["item_features"][:200], "text": it["item_content"][:400]})
        tl.append({"n": n, "part": part, "pos": j, "y": int(y), "item": it})
    rows.append({"pair": pid, "system": {k: v for k, v in pr["subject"].items() if v}, "items": items})
    truth[pid] = {"bench": pr["bench"], "subject": pr["subject"], "p": pr["p"], "items": tl}
for k in range(0, len(rows), 5):
    json.dump(rows[k:k + 5], open(f"{OUT}/in/pipe_{k // 5:02d}.json", "w"), ensure_ascii=False)
json.dump(truth, open(f"{OUT}/truth.json", "w"))
print("pairs", len(rows), "benchmarks", len({t['bench'] for t in truth.values()}), "chunks", len(os.listdir(f"{OUT}/in")))
