"""Pipeline dry run: our final EB vs judge+validator+EB fusion on hidden-like mini-runs built from judged dev pairs.

  python sim_conf.py <truth.json> <answers glob> [label]
EXPLORATORY clean ablation (each variant from the frozen defaults P0); not part of the pre-registration.
Judge answers are in the Opus out/*.json format (rate, items[n].p_correct). Calibration (a, c) is fitted on the Opus
TRAINING answers only (x_opus2), never on these dev pairs. Gains are baseline ALC - method ALC (positive = better), in
1/1000, paired by run, bootstrap 95% intervals.
"""
import glob
import json
import math
import random
import sys

sys.path.insert(0, "/srv/swarm/eval")
sys.path.insert(0, "/root/paiec/x_opus3")
import fusion  # noqa: E402
from swarmlib import InProcess, evaluate, paired  # noqa: E402

T = json.load(open(sys.argv[1]))
ANS = {}
for f in sorted(glob.glob(sys.argv[2])):
    for r in json.load(open(f)):
        ANS[r["pair"]] = r
LABEL = sys.argv[3] if len(sys.argv) > 3 else "opus"


def key(s):
    return json.dumps(s, sort_keys=True, default=str)


# --- judge table
TAB, PAIRP = {}, {}
for pid, t in T.items():
    if pid not in ANS:
        continue
    pc = {it["n"]: float(it["p_correct"]) for it in ANS[pid]["items"]}
    ps = []
    for it in t["items"]:
        if it["n"] in pc:
            TAB[(key(t["subject"]), it["item"]["item_content"])] = pc[it["n"]]
            ps.append(pc[it["n"]])
    PAIRP[(key(t["subject"]), t["items"][0]["item"]["benchmark_id"])] = ps


class Judge:
    def item(self, s, it):
        return TAB.get((key(s), it.get("item_content")))

    def pair_items(self, s, b):
        return PAIRP.get((key(s), b))


# --- calibration on the TRAINING answers (Platt on logit p_correct)
tr = json.load(open("/root/paiec/x_opus2/truth_train.json"))
xs, ys = [], []
for f in glob.glob("/root/paiec/x_opus2/out/train_*.json"):
    for r in json.load(open(f)):
        if r["pair"] in tr:
            for it in r["items"]:
                n = it["n"]
                if 1 <= n <= len(tr[r["pair"]]["items"]):
                    xs.append(fusion._lg(float(it["p_correct"])))
                    ys.append(tr[r["pair"]]["items"][n - 1])
a, c = 1.0, 0.0
for _ in range(50):
    ga = gc = haa = hac = hcc = 0.0
    for x, y in zip(xs, ys):
        p = fusion._sg(a * x + c)
        ga += (y - p) * x
        gc += y - p
        w = p * (1 - p)
        haa -= w * x * x
        hac -= w * x
        hcc -= w
    det = haa * hcc - hac * hac
    a -= (hcc * ga - hac * gc) / det
    c -= (-hac * ga + haa * gc) / det
print(f"[{LABEL}] calibration from {len(ys)} training items: a={a:.3f} c={c:.3f}; judged dev pairs {len(PAIRP)}")

# --- mini-runs
pairs = []
for pid, t in T.items():
    if pid not in ANS:
        continue
    acq = sorted([x for x in t["items"] if x["part"] == "acq"], key=lambda x: x["pos"])
    ev = sorted([x for x in t["items"] if x["part"] == "eval"], key=lambda x: x["pos"])
    pairs.append({"bench": t["bench"], "subject": t["subject"], "p": t["p"],
                  "acq": [(x["item"], x["y"]) for x in acq], "eval": [(x["item"], x["y"]) for x in ev]})
byb = {}
for p in pairs:
    byb.setdefault(p["bench"], []).append(p)


def runs(n, g, seed):
    rng = random.Random(seed)
    bs = sorted(byb)
    out = []
    for _ in range(n):
        w = [sum((abs(2 * p["p"] - 1) + 0.05) ** g for p in byb[b]) / len(byb[b]) for b in bs]
        chosen = []
        pool, ww = list(bs), list(w)
        for _ in range(min(7, len(pool))):
            i = rng.choices(range(len(pool)), weights=ww)[0]
            chosen.append(pool.pop(i))
            ww.pop(i)
        run = [rng.choices(byb[b], weights=[(abs(2 * p["p"] - 1) + 0.05) ** g for p in byb[b]])[0] for b in chosen]
        multi = [b for b in chosen if len(byb[b]) >= 2]
        if multi:
            b = rng.choice(multi)
            rest = [p for p in byb[b] if p not in run]
            if rest:
                run.append(rng.choice(rest))
        out.append(run)
    return out


POOLS = {"nat": runs(200, 0.0, 1), "ext": runs(200, 1.5, 2)}


class Fx:
    def __init__(self, params):
        self.params = params
        self.errors = 0

    def reset(self):
        fusion._CACHE.clear()
        fusion.P.update(self.params)
        fusion.JUDGE = Judge()

    def predict_all(self, labeled, inputs):
        return [fusion.predict(x, labeled) for x in inputs]


base = {k: evaluate(v, InProcess("/srv/swarm/baseline_eb"))[0] for k, v in POOLS.items()}
print(f"[{LABEL}] baseline EB ALC: " + "  ".join(f"{k} {sum(v) / len(v):.4f}" for k, v in base.items()))
P0 = dict(fusion.P)                      # frozen defaults: every variant starts from these (Addendum A)
D = dict(a=a, c=c)
VARIANTS = {
    "full (C1)": dict(D),
    "no validator (offset off, r=1)": dict(D, SIG=1e-3, R0=1.0),
    "offset off only (SIG=1e-3)": dict(D, SIG=1e-3),
    "reliability off only (R0=1)": dict(D, R0=1.0),
    "pair judge only (W=0)": dict(D, W=0.0),
    "item term W=1.0": dict(D, W=1.0),
    "M=2": dict(D, M=2.0),
    "M=8": dict(D, M=8.0),
    "uncalibrated (a=1, c=0)": dict(D, a=1.0, c=0.0),
    "C3 (no validator, W=1, M=2)": dict(D, SIG=1e-3, R0=1.0, W=1.0, M=2.0),
}
print(f"[{LABEL}] judged pairs {len(PAIRP)} of {len(T)}; runs nat {len(POOLS['nat'])} ext {len(POOLS['ext'])}")
for name, prm in VARIANTS.items():
    line = []
    for k, v in POOLS.items():
        al, _ = evaluate(v, Fx({**P0, **prm}))
        g = paired(base[k], al, n_boot=1000)
        line.append(f"{k} {g['mean_diff'] * 1000:+5.1f} [{g['ci95'][0] * 1000:+5.1f},{g['ci95'][1] * 1000:+5.1f}]")
    print(f"[{LABEL}] {name:34s} " + "  ".join(line))
