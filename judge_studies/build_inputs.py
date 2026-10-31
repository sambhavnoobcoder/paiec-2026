"""Build blinded Opus inputs: (1) the 245 G1 dev pairs (same 6 items Qwen sees), (2) 600 training pairs for a teacher set.

Outputs on the server, /root/paiec/x_opus2/:
  in/dev_NN.json, in/train_NN.json   chunks of 25 pairs: {"pair", "system", "items": [{"n", "features", "text"}]}, no truth
  truth_dev.json, truth_train.json   {"pair": {"rate", "items": [y...], "bench"}} (never given to the agents)
"""
import base64
import json
import lzma
import os
import random

import pandas as pd

OUT = "/root/paiec/x_opus2"
os.makedirs(f"{OUT}/in", exist_ok=True)
rng = random.Random(23)

# 1) dev slice = the G1 payload's dev pairs, items[:6]
P = json.loads(lzma.decompress(base64.b64decode(open("/root/paiec/x_j1/payload.b64").read())))
dev, tdev = [], {}
for p in P["dev"]:
    dev.append({"pair": p["pair"], "system": p["system"], "items": p["items"][:6]})
    tdev[p["pair"]] = {"rate": p["truth_rate"], "items": p["truth_items"][:6], "bench": p["bench"]}

# 2) training pairs from the swarm's train tables (95 training benchmarks), <= 8 per benchmark
pairs = pd.read_parquet("/srv/swarm/data/train/pairs.parquet")
items = pd.read_parquet("/srv/swarm/data/train/items.parquet")
resp = pd.read_parquet("/srv/swarm/data/train/responses.parquet")
pairs = pairs[pairs.n_items >= 30]
cont = {(b, i): (c, f) for b, i, c, f in zip(items.benchmark, items.item_id, items.content, items.item_features)}
SUBJ = ["normalized_name", "provider", "release_date", "access_date", "harness", "harness_version", "reasoning_effort",
        "subject_features_extra"]
train, ttrain = [], {}
for b, g in pairs.groupby("benchmark"):
    g = g.sample(frac=1.0, random_state=rng.randrange(1 << 30)).head(8)
    rb = resp[resp.benchmark == b]
    for row in g.itertuples():
        r = rb[(rb.subject_id == row.subject_id)]
        r = r[[(b, i) in cont for i in r.item_id]]
        if len(r) < 6:
            continue
        r = r.sample(n=6, random_state=rng.randrange(1 << 30))
        pid = f"t{len(train):04d}"
        its = []
        for k, x in enumerate(r.itertuples()):
            c, f = cont[(b, x.item_id)]
            its.append({"n": k + 1, "features": str(f or "")[:200], "text": str(c or "")[:400]})
        train.append({"pair": pid, "system": {k: str(getattr(row, k)) for k in SUBJ if str(getattr(row, k) or "").strip() not in ("", "nan", "None")},
                      "items": its})
        ttrain[pid] = {"rate": float(row.rate), "items": [int(y) for y in r.y], "bench": b}
rng.shuffle(train)
train = train[:600]
ttrain = {p["pair"]: ttrain[p["pair"]] for p in train}

for name, rows in (("dev", dev), ("train", train)):
    for k in range(0, len(rows), 25):
        json.dump(rows[k:k + 25], open(f"{OUT}/in/{name}_{k // 25:02d}.json", "w"), ensure_ascii=False, indent=0)
json.dump(tdev, open(f"{OUT}/truth_dev.json", "w"))
json.dump(ttrain, open(f"{OUT}/truth_train.json", "w"))
print("dev pairs", len(dev), "train pairs", len(train), "train benchmarks", len({v['bench'] for v in ttrain.values()}),
      "chunks", len(os.listdir(f"{OUT}/in")))
