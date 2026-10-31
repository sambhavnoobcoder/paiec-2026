"""Build the PAIEC swarm data from /root/paiec/data (the 163 eligible binary, item-level benchmarks).

Benchmarks are split by a salted hash: train 55% (agents see these), dev 30% (the evaluator scores on these),
lock 15% (final confirmation only; nobody tunes on it).
Outputs in /srv/swarm/data:
  train/{pairs,items,responses}.parquet   compact training tables for the agents
  runs_{split}_{nat,ext,dense}.pkl        hidden-like evaluation runs (dev, lock; train for the agents' smoke test)
  meta.json                               split lists (anonymised for dev/lock), gamma of the ext pool, counts
Protocol per pair (from the competition page): items 50/50 into acquisition and evaluation pools; the acquisition
stream is a fixed random order; budgets 0,1,3,7,15,31 are nested prefixes of that stream.
"""
import hashlib
import json
import math
import os
import pickle
import random
import sys

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

DATA = "/root/paiec/data"
OUT = "/srv/swarm/data"
SALT = "swarm-2026-10-12"
SUBJ_KEYS = ["normalized_name", "provider", "release_date", "access_date", "harness", "harness_version",
             "reasoning_effort", "subject_features_extra"]
BUD = [0, 1, 3, 7, 15, 31]
W = [0.1, 0.2, 0.2, 0.2, 0.2, 0.1]
RUN_CAP = 1200        # item_content chars inside evaluation runs
TRAIN_CAP = 2000      # item_content chars in the training tables
EVAL_CAP = 60         # evaluation items per pair inside runs
PAIRS_PER_BENCH = 30  # dev/lock pairs kept per benchmark
TRAIN_ITEMS = 3000
TRAIN_SUBJ = 300


def split_of(b):
    h = int(hashlib.sha256((SALT + b).encode()).hexdigest(), 16) % 100
    return "train" if h < 55 else ("dev" if h < 85 else "lock")


def anon(b):
    return hashlib.sha256(("anon" + SALT + b).encode()).hexdigest()[:12]


def s(v):
    if v is None:
        return ""
    if isinstance(v, float) and math.isnan(v):
        return ""
    return str(v)


def _cut(col, n):
    return pc.utf8_slice_codeunits(pc.cast(col, "string"), 0, n).to_pylist()


def load(b):
    """Streams items and responses in batches and cuts long strings on the way in (mind2web holds whole web pages)."""
    d = f"{DATA}/{b}"
    subj = pd.read_parquet(f"{d}/subjects.parquet")
    parts = []
    for bt in pq.ParquetFile(f"{d}/items.parquet", buffer_size=1 << 20, pre_buffer=False).iter_batches(
            batch_size=64, columns=["item_id", "content", "item_features"], use_threads=False):
        parts.append(pd.DataFrame({"item_id": bt.column("item_id").to_pylist(), "content": _cut(bt.column("content"), TRAIN_CAP),
                                   "item_features": _cut(bt.column("item_features"), 1000)}))
    items = pd.concat(parts, ignore_index=True)
    dset = ds.dataset(f"{d}/responses.parquet")
    tmin = pc.min(dset.to_table(columns=["trial"])["trial"]).as_py()
    flt = (ds.field("trial") == tmin) if tmin is not None else None
    parts = []
    for bt in dset.to_batches(columns=["subject_id", "item_id", "interactors", "response"], filter=flt, batch_size=50000):
        parts.append(pd.DataFrame({"subject_id": bt.column("subject_id").to_pylist(), "item_id": bt.column("item_id").to_pylist(),
                                   "interactors": _cut(bt.column("interactors"), 500), "response": bt.column("response").to_pylist()}))
    r = pd.concat(parts, ignore_index=True)
    r = r[r.response.isin([0.0, 1.0])]
    r = r.drop_duplicates(["subject_id", "item_id"], keep="first")
    return subj, items, r


def mean_alc(acq_y, eval_y):
    ev = np.asarray(eval_y, float)
    tot = 0.0
    for b, w in zip(BUD, W):
        p = 0.5 if b == 0 else float(np.mean(acq_y[:b]))
        tot += w * float(np.mean((p - ev) ** 2))
    return tot


def main():
    os.makedirs(f"{OUT}/train", exist_ok=True)
    elig = pd.read_csv("/root/paiec/eligible.csv")
    benches = [b for b in elig.benchmark_id if os.path.isdir(f"{DATA}/{b}")]
    print(f"{len(benches)} eligible benchmarks on disk", flush=True)
    pairs = {"train": [], "dev": [], "lock": []}
    tp, ti, tr = [], [], []
    for bi, b in enumerate(benches):
        sp = split_of(b)
        try:
            subj, items, r = load(b)
        except Exception as e:
            print(f"  skip {b}: {e!r}", flush=True)
            continue
        cont = dict(zip(items.item_id, items.content))
        feat = dict(zip(items.item_id, items.item_features))
        sdict = {row.subject_id: {k: s(getattr(row, k, "")) for k in SUBJ_KEYS} for row in subj.itertuples()}
        cnt = r.groupby("subject_id").item_id.nunique()
        ok = [sid for sid, n in cnt.items() if n >= 80 and sid in sdict]
        rng = random.Random(f"{SALT}|{b}")
        if sp == "train":
            keep_items = set(items.item_id)
            if len(keep_items) > TRAIN_ITEMS:
                keep_items = set(rng.sample(sorted(keep_items), TRAIN_ITEMS))
            subs = sorted(r.subject_id.unique())
            if len(subs) > TRAIN_SUBJ:
                subs = rng.sample(subs, TRAIN_SUBJ)
            rr = r[r.item_id.isin(keep_items) & r.subject_id.isin(set(subs))]
            for sid, g in r[r.subject_id.isin(set(subs))].groupby("subject_id"):
                if sid not in sdict:
                    continue
                tp.append(dict(benchmark=b, bench_anon=anon(b), subject_id=sid, n_items=len(g),
                               n_correct=int(g.response.sum()), rate=float(g.response.mean()), **sdict[sid]))
            ti.append(pd.DataFrame({"benchmark": b, "item_id": list(keep_items),
                                    "content": [s(cont.get(i))[:TRAIN_CAP] for i in keep_items],
                                    "item_features": [s(feat.get(i)) for i in keep_items]}))
            tr.append(pd.DataFrame({"benchmark": b, "subject_id": rr.subject_id.values, "item_id": rr.item_id.values,
                                    "interactors": [s(x) for x in rr.interactors.values], "y": rr.response.astype(int).values}))
        if len(ok) > PAIRS_PER_BENCH and sp != "train":
            ok = rng.sample(sorted(ok), PAIRS_PER_BENCH)
        elif len(ok) > PAIRS_PER_BENCH:
            ok = rng.sample(sorted(ok), PAIRS_PER_BENCH)
        for sid in ok:
            g = r[r.subject_id == sid].sample(frac=1.0, random_state=rng.randrange(2**31))
            half = len(g) // 2
            acq, ev = g.iloc[:half], g.iloc[half:]
            if len(ev) > EVAL_CAP:
                ev = ev.iloc[:EVAL_CAP]

            def it(row):
                return {"item_content": s(cont.get(row.item_id))[:RUN_CAP], "item_features": s(feat.get(row.item_id)),
                        "interactors": s(row.interactors), "benchmark_id": anon(b)}
            acq31 = acq.iloc[:31]
            pr = {"bench": anon(b), "subject": sdict[sid], "p": float(g.response.mean()),
                  "acq": [(it(x), int(x.response)) for x in acq31.itertuples()],
                  "eval": [(it(x), int(x.response)) for x in ev.itertuples()]}
            pr["alc_mean"] = mean_alc([y for _, y in pr["acq"]], [y for _, y in pr["eval"]])
            pairs[sp].append(pr)
        print(f"  [{bi + 1}/{len(benches)}] {b} {sp}: {len(ok)} pairs", flush=True)
    pd.DataFrame(tp).to_parquet(f"{OUT}/train/pairs.parquet")
    pd.concat(ti).to_parquet(f"{OUT}/train/items.parquet")
    pd.concat(tr).to_parquet(f"{OUT}/train/responses.parquet")
    meta = {"counts": {k: len(v) for k, v in pairs.items()}}

    # ext pool: weight pairs by extremeness so the empirical-mean baseline scores ~0.172 (the hidden runs' value)
    def wmean(ps, g):
        w = np.array([(abs(2 * p["p"] - 1) + 0.05) ** g for p in ps])
        return float((w * np.array([p["alc_mean"] for p in ps])).sum() / w.sum())
    gam = {}
    for sp in ("train", "dev", "lock"):
        lo, hi = 0.0, 12.0
        for _ in range(40):
            mid = (lo + hi) / 2
            if wmean(pairs[sp], mid) > 0.172:
                lo = mid
            else:
                hi = mid
        gam[sp] = (lo + hi) / 2
        meta[f"mean_alc_nat_{sp}"] = wmean(pairs[sp], 0.0)
        meta[f"mean_alc_ext_{sp}"] = wmean(pairs[sp], gam[sp])
    meta["gamma_ext"] = gam

    def make_runs(ps, n, kind, g, seed):
        rng = random.Random(seed)
        byb = {}
        for p in ps:
            byb.setdefault(p["bench"], []).append(p)
        bs = sorted(byb)
        runs = []
        for _ in range(n):
            if kind == "dense":
                cand = [b for b in bs if len(byb[b]) >= 4]
                chosen = rng.sample(cand, min(4, len(cand)))
                run = [p for b in chosen for p in rng.sample(byb[b], 4)]
            else:
                def wt(b):
                    return sum((abs(2 * p["p"] - 1) + 0.05) ** g for p in byb[b]) / len(byb[b])
                chosen = []
                pool = list(bs)
                for _ in range(min(7, len(pool))):
                    ws = [wt(b) for b in pool]
                    b = rng.choices(pool, weights=ws)[0]
                    chosen.append(b)
                    pool.remove(b)
                run = []
                for b in chosen:
                    ws = [(abs(2 * p["p"] - 1) + 0.05) ** g for p in byb[b]]
                    run.append(rng.choices(byb[b], weights=ws)[0])
                multi = [b for b in chosen if len(byb[b]) >= 2]
                if multi:
                    b = rng.choice(multi)
                    rest = [p for p in byb[b] if p not in run]
                    if rest:
                        run.append(rng.choice(rest))
            runs.append(run)
        return runs
    for sp, n in (("dev", 120), ("lock", 120), ("train", 30)):
        for kind in ("nat", "ext", "dense"):
            g = gam[sp] if kind == "ext" else 0.0
            runs = make_runs(pairs[sp], n if kind != "dense" else n // 3, kind, g, f"{SALT}|{sp}|{kind}")
            with open(f"{OUT}/runs_{sp}_{kind}.pkl", "wb") as f:
                pickle.dump(runs, f)
            ma = float(np.mean([np.mean([p["alc_mean"] for p in r]) for r in runs]))
            meta[f"runs_{sp}_{kind}"] = {"n": len(runs), "mean_baseline_alc": ma}
    meta["splits"] = {sp: sorted({p["bench"] for p in pairs[sp]}) for sp in ("dev", "lock")}
    meta["train_benchmarks"] = sorted({p["benchmark"] for p in tp})
    json.dump(meta, open(f"{OUT}/meta.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k not in ("splits", "train_benchmarks")}, indent=1))


if __name__ == "__main__":
    main()
