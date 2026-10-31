"""PAIEC levers sized on the leaderboard-like pool, with item difficulty taken from the FULL measurement-db.
  EB        our final method
  PAIR      oracle: true pair success rate, no item info (floor for item-blind methods)
  ITEMF_b   item difficulty from ALL OTHER subjects in measurement-db (leave the target subject out), subject offset
            from the pair's first b labels: what a perfect item-difficulty predictor could reach
  ABIL_b    item-blind, but the subject's offset prior comes from its strength on TRAINING benchmarks (by model name)
  BOTH_b    item difficulty + ability prior
  python gap2.py <pool nat|ext> [n_runs]"""
import json
import math
import pickle
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, "/srv/swarm/eval")
from prep import SUBJ_KEYS, anon, load, s as sval  # noqa: E402
from swarmlib import BUD, W, InProcess, evaluate  # noqa: E402

pool = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 100
runs = pickle.load(open(f"/srv/swarm/data/runs_dev_{pool}.pkl", "rb"))[:N]
elig = pd.read_csv("/root/paiec/eligible.csv")
real = {anon(b): b for b in elig.benchmark_id}
benches = sorted({p["bench"] for r in runs for p in r})
print(f"[{pool}] runs {len(runs)}, benchmarks {len(benches)} (mapped {sum(b in real for b in benches)})", flush=True)


def sk(d):
    return json.dumps({k: d.get(k, "") for k in SUBJ_KEYS}, sort_keys=True)


def ck(text):
    return (text or "")[:600]


def lg(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def sg(z):
    return 1 / (1 + math.exp(-max(-30, min(30, z))))


# ---- subject ability from TRAINING benchmarks, keyed by model name
tp = pd.read_parquet("/srv/swarm/data/train/pairs.parquet")
tp["lr"] = [lg((c + 0.5) / (n + 1)) for c, n in zip(tp.n_correct, tp.n_items)]
tp["rel"] = tp.lr - tp.groupby("benchmark").lr.transform("mean")
abil = tp.groupby("normalized_name").rel.agg(["mean", "count"])
ABIL = {k: float(m * c / (c + 3.0)) for k, (m, c) in abil.iterrows()}        # shrink names seen on few benchmarks
print("ability known for", len(ABIL), "model names", flush=True)

# ---- item difficulty from the full data, leave-target-subject-out (3 columns only, counted in pyarrow)
import gc

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

DIFF = {}            # (bench_anon, subject_key) -> {content_key: logit rate of OTHER subjects}
for bi, ba in enumerate(benches):
    b = real.get(ba)
    if b is None:
        continue
    d = f"/root/paiec/data/{b}"
    subj = pd.read_parquet(f"{d}/subjects.parquet")
    skey = {row.subject_id: sk({k: sval(getattr(row, k, "")) for k in SUBJ_KEYS}) for row in subj.itertuples()}
    targets = {sk(p["subject"]) for run in runs for p in run if p["bench"] == ba}
    tid = {sid: t for sid, t in skey.items() if t in targets}
    cont = {}
    for bt in pq.ParquetFile(f"{d}/items.parquet").iter_batches(batch_size=256, columns=["item_id", "content"]):
        for i, c in zip(bt.column("item_id").to_pylist(),
                        pc.utf8_slice_codeunits(pc.cast(bt.column("content"), "string"), 0, 600).to_pylist()):
            cont[i] = c or ""
    dset = ds.dataset(f"{d}/responses.parquet")
    tmin = pc.min(dset.to_table(columns=["trial"])["trial"]).as_py()
    flt = (ds.field("response").isin([0.0, 1.0]))
    if tmin is not None:
        flt = flt & (ds.field("trial") == tmin)
    t = dset.to_table(columns=["subject_id", "item_id", "response"], filter=flt)
    tot = t.group_by("item_id").aggregate([("response", "sum"), ("response", "count")]).to_pydict()
    totd = {i: (s_, n) for i, s_, n in zip(tot["item_id"], tot["response_sum"], tot["response_count"])}
    own = t.filter(pc.is_in(t["subject_id"], value_set=pa.array(list(tid)))).to_pydict() if tid else {"subject_id": [], "item_id": [], "response": []}
    nsub = pc.count_distinct(t["subject_id"]).as_py()
    del t
    owns = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    for sid, i, y in zip(own["subject_id"], own["item_id"], own["response"]):
        o = owns[tid[sid]][i]
        o[0] += y
        o[1] += 1
    for tk in targets:
        oo = owns.get(tk, {})
        dd = {}
        for i, (s_, n) in totd.items():
            os_, on = oo.get(i, (0.0, 0))
            if n - on > 0:
                dd[cont.get(i, "")[:600]] = lg((s_ - os_ + 0.5) / (n - on + 1))
        DIFF[(ba, tk)] = dd
    del own, owns, totd, tot, cont
    gc.collect()
    print(f"  {bi + 1}/{len(benches)} {b}: {nsub} subjects", flush=True)


def offset(dl, labels, mu, prec):
    th = mu
    for _ in range(25):
        g, h = -prec * (th - mu), prec
        for d, y in zip(dl, labels):
            p = sg(th + d)
            g += y - p
            h += p * (1 - p)
        th += g / h
    return th


KAPPA = 1.0
names = ["PAIR", "ITEMF", "ABIL", "BOTH"]
acc = {k: [] for k in names}
hit = miss = 0
for run in runs:
    per = {k: [0.0] * len(BUD) for k in names}
    for p in run:
        t = sk(p["subject"])
        dd = DIFF.get((p["bench"], t), {})
        bmean = float(np.mean(list(dd.values()))) if dd else 0.0
        a = ABIL.get(p["subject"].get("normalized_name", ""), 0.0)
        ys = [y for _, y in p["eval"]]
        pp = min(max(p["p"], 0.005), 0.995)
        for it, _ in p["eval"]:
            hit += ck(it.get("item_content")) in dd
            miss += ck(it.get("item_content")) not in dd
        for ti, bud in enumerate(BUD):
            acq = p["acq"][:bud]
            ly = [y for _, y in acq]
            # item-blind with ability prior: logit p = bmean + a + delta; delta from own labels
            th_a = offset([bmean] * len(acq), ly, KAPPA * a, 0.5)
            # item difficulty (centered on bmean) with / without ability
            dl = [dd.get(ck(it.get("item_content")), bmean) for it, _ in acq]
            th_i = offset(dl, ly, 0.0, 0.5)
            th_b = offset(dl, ly, KAPPA * a, 0.5)
            res = {"PAIR": [pp] * len(ys),
                   "ABIL": [sg(th_a + bmean)] * len(ys),
                   "ITEMF": [sg(th_i + dd.get(ck(it.get("item_content")), bmean)) for it, _ in p["eval"]],
                   "BOTH": [sg(th_b + dd.get(ck(it.get("item_content")), bmean)) for it, _ in p["eval"]]}
            for k in names:
                q = [min(max(x, 0.005), 0.995) for x in res[k]]
                per[k][ti] += sum((x - y) ** 2 for x, y in zip(q, ys)) / len(ys) / len(run)
    for k in names:
        acc[k].append(per[k])
print(f"eval items with a difficulty from other subjects: {hit}/{hit + miss}")
eb, _ = evaluate(runs, InProcess("/srv/swarm/baseline_eb"))


def alc(v):
    return sum(w * x for w, x in zip(W, v))


print(f"\n[{pool}] ALC (lower is better) and Brier per budget {BUD}")
print(f"  EB     {np.mean(eb):.4f}")
for k in names:
    m = np.mean(np.array(acc[k]), axis=0)
    print(f"  {k:6s} {alc(m):.4f}   " + " ".join(f"{x:.4f}" for x in m))
