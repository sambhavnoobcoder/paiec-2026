"""G2 payload: every (system, item) prompt the Qwen judge must score for calibration and the pipeline simulations.

  python3 build_g2.py            (on the server; writes /root/paiec/x_g2/payload_g2.json.xz)
Sets: cal = Opus training slice (600 pairs x 6 items, Platt calibration only); dev = Opus dev slice (245 x 6, ceiling
comparison); r1 / r2 / lock = the pipeline pairs (x_opus3 / x_opus4 / x_opus5, 30 items each).
Item view = exactly the runtime view: features[:200], text[:400]. r1 / r2 / lock also carry a long view (300 / 1500) to
test whether more item text helps the judge. Labels are included so the notebook can print headline metrics.
"""
import glob
import hashlib
import json
import lzma

R = "/root/paiec"
SUB, SID, ITEMS, IID, JOBS = [], {}, [], {}, []


def sid(s):
    s = {k: v for k, v in s.items() if v}
    k = json.dumps(s, sort_keys=True, default=str)
    if k not in SID:
        SID[k] = len(SUB)
        SUB.append(s)
    return SID[k]


def iid(fs, ts, fl=None, tl=None):
    v = [fs, ts, fl if fl is not None else fs, tl if tl is not None else ts]
    k = hashlib.sha1(json.dumps(v).encode()).hexdigest()
    if k not in IID:
        IID[k] = len(ITEMS)
        ITEMS.append(v)
    return IID[k]


for st, tf in (("cal", "truth_train.json"), ("dev", "truth_dev.json")):
    tr = json.load(open(f"{R}/x_opus2/{tf}"))
    for f in sorted(glob.glob(f"{R}/x_opus2/in/{'train' if st == 'cal' else 'dev'}_*.json")):
        for e in json.load(open(f)):
            if e["pair"] not in tr:
                continue
            s = sid(e["system"])
            for it in e["items"]:
                n = it["n"]
                JOBS.append([st, e["pair"], n, s, iid(it["features"], it["text"]), int(tr[e["pair"]]["items"][n - 1])])

for st, d in (("r1", "x_opus3"), ("r2", "x_opus4"), ("lock", "x_opus5")):
    for pid, t in json.load(open(f"{R}/{d}/truth.json")).items():
        s = sid(t["subject"])
        for it in t["items"]:
            raw = it["item"]
            f, c = raw.get("item_features") or "", raw.get("item_content") or ""
            JOBS.append([st, pid, it["n"], s, iid(f[:200], c[:400], f[:300], c[:1500]), int(it["y"])])

blob = json.dumps({"sub": SUB, "it": ITEMS, "jobs": JOBS}, ensure_ascii=False).encode()
xz = lzma.compress(blob, preset=9 | lzma.PRESET_EXTREME)
open(f"{R}/x_g2/payload_g2.json.xz", "wb").write(xz)
by = {}
for j in JOBS:
    by[j[0]] = by.get(j[0], 0) + 1
print("jobs", len(JOBS), by, "subjects", len(SUB), "unique items", len(ITEMS),
      f"raw {len(blob) / 1e6:.1f} MB, xz {len(xz) / 1e6:.2f} MB, sha256 {hashlib.sha256(xz).hexdigest()}")
