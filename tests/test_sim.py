"""Run the SHIPPED model.py through the frozen confirmation simulator (x_opus4/sim_conf.py: same pools, seeds, scoring).

  python test_sim.py <build dir> <truth.json> <answers glob> <mode> <label> [n_runs] [port]
mode:
  prewarm      every saved answer is in the judge state before the run (as in the simulation, where all judgments
               exist up front); no request is made. Must reproduce sim_conf C1 exactly.
  progressive  empty judge state per run; items are judged in batches as they arrive, through the mock (replay).
               This is the hosted call pattern; budget 0 sees only the items that have arrived so far.
  off          no key: must equal the baseline EB prediction for prediction (bit-identical).
Also writes params.json (Platt a, c fitted on the TRAINING answers, full precision) into the build dir.
"""
import glob
import importlib.util
import json
import os
import random
import shutil
import sys
import tempfile
import time

sys.path.insert(0, "/srv/swarm/eval")
from swarmlib import BUD, InProcess, inputs_of, labeled_at, paired, score_run  # noqa: E402

BUILD, TRUTH, AGLOB, MODE, LABEL = sys.argv[1:6]
NRUNS = int(sys.argv[6]) if len(sys.argv) > 6 else 200
PORT = int(sys.argv[7]) if len(sys.argv) > 7 else 0
T = json.load(open(TRUTH))
ANS = {}
for f in sorted(glob.glob(AGLOB)):
    for r in json.load(open(f)):
        ANS[r["pair"]] = r


def lg(p):
    import math
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def sg(x):
    import math
    return 1 / (1 + math.exp(-max(-30, min(30, x))))


# Platt on the TRAINING answers: the same code as sim_conf.py
tr = json.load(open("/root/paiec/x_opus2/truth_train.json"))
xs, ys = [], []
for f in glob.glob("/root/paiec/x_opus2/out/train_*.json"):
    for r in json.load(open(f)):
        if r["pair"] in tr:
            for it in r["items"]:
                n = it["n"]
                if 1 <= n <= len(tr[r["pair"]]["items"]):
                    xs.append(lg(float(it["p_correct"])))
                    ys.append(tr[r["pair"]]["items"][n - 1])
a, c = 1.0, 0.0
for _ in range(50):
    ga = gc = haa = hac = hcc = 0.0
    for x, y in zip(xs, ys):
        p = sg(a * x + c)
        ga += (y - p) * x
        gc += y - p
        w = p * (1 - p)
        haa -= w * x * x
        hac -= w * x
        hcc -= w
    det = haa * hcc - hac * hac
    a -= (hcc * ga - hac * gc) / det
    c -= (-hac * ga + haa * gc) / det
json.dump({"a": a, "c": c}, open(os.path.join(BUILD, "params.json"), "w"))
print(f"[{LABEL}] params.json a={a!r} c={c!r}")

# --- the pools of sim_conf.py
pairs = []
for pid, t in T.items():
    if pid not in ANS:
        continue
    acq = sorted([x for x in t["items"] if x["part"] == "acq"], key=lambda x: x["pos"])
    ev = sorted([x for x in t["items"] if x["part"] == "eval"], key=lambda x: x["pos"])
    pairs.append({"bench": t["bench"], "subject": t["subject"], "p": t["p"], "pid": pid,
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


POOLS = {"nat": runs(200, 0.0, 1)[:NRUNS], "ext": runs(200, 1.5, 2)[:NRUNS]}

# --- the judge state
key_file = os.path.join(BUILD, "anthropic_api_key.txt")
if MODE == "off":
    if os.path.exists(key_file):
        os.remove(key_file)
else:
    open(key_file, "w").write("test-key-not-real")
os.environ["PAIEC_API_BASE"] = f"http://127.0.0.1:{PORT or 9}"
ROOT = tempfile.mkdtemp(prefix=f"paiec_{LABEL}_")
spec = importlib.util.spec_from_file_location("m_keys", os.path.join(BUILD, "model.py"))
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def prewarm_dir():
    d = os.path.join(ROOT, "prewarm")
    os.makedirs(d, exist_ok=True)
    rows = []
    for pid, t in T.items():
        if pid not in ANS:
            continue
        pc = {it["n"]: float(it["p_correct"]) for it in ANS[pid]["items"]}
        pk = M._h(M._key(t["subject"])) + "|" + str(t["items"][0]["item"].get("benchmark_id"))
        for it in t["items"]:
            if it["n"] in pc:
                rows.append({"pk": pk, "ik": M._ik(it["item"]), "p": pc[it["n"]]})
    with open(os.path.join(d, "judged.jsonl"), "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))
    return d


class Ours:
    """Loads model.py fresh before every budget (workers are fresh per budget on the real scorer)."""

    def __init__(self, tag):
        self.k, self.errors, self.dir, self.tag = 0, 0, None, tag
        self.pre = prewarm_dir() if MODE == "prewarm" else None

    def reset(self):
        if self.k % len(BUD) == 0:                       # a new run
            self.dir = self.pre or os.path.join(ROOT, f"{self.tag}_run{self.k // len(BUD):04d}")
        self.k += 1
        os.environ["PAIEC_STATE_DIR"] = self.dir
        sp = importlib.util.spec_from_file_location(f"m_{self.k}", os.path.join(BUILD, "model.py"))
        self.mod = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(self.mod)

    def predict_all(self, labeled, inputs):
        return [self.mod.predict(x, labeled) for x in inputs]


def evaluate(rs, ex):
    alcs, per, preds = [], [], []
    for run in rs:
        pb = []
        for b in BUD:
            ex.reset()
            pb.append(ex.predict_all(labeled_at(run, b), inputs_of(run)))
        x, pr = score_run(run, pb)
        alcs.append(x)
        per.append(pr)
        preds.append(pb)
    return alcs, per, preds


for k, rs in POOLS.items():
    bal, bper, bpred = evaluate(rs, InProcess("/srv/swarm/baseline_eb"))
    t0 = time.time()
    oal, oper, opred = evaluate(rs, Ours(k))
    wall = time.time() - t0
    g = paired(bal, oal, n_boot=1000)
    pb = [sum(p[i] for p in bper) / len(bper) - sum(p[i] for p in oper) / len(oper) for i in range(len(BUD))]
    line = f"[{LABEL}] {k}: gain {g['mean_diff'] * 1000:+5.1f} [{g['ci95'][0] * 1000:+5.1f},{g['ci95'][1] * 1000:+5.1f}] per 1000 ALC"
    line += "  per budget " + " ".join(f"B{b}:{x * 1000:+.1f}" for b, x in zip(BUD, pb))
    if True:
        same = sum(x == y for P1, P2 in zip(bpred, opred) for a1, a2 in zip(P1, P2) for x, y in zip(a1, a2))
        tot = sum(len(a1) for P1 in bpred for a1 in P1)
        line += f"  identical predictions {same}/{tot}  wall {wall:.0f} s"
    print(line, flush=True)
calls = sum(1 for f in glob.glob(os.path.join(ROOT, "*", "calls.jsonl")) for _ in open(f))
usd = sum(json.loads(line_).get("usd", 0) for f in glob.glob(os.path.join(ROOT, "*", "calls.jsonl")) for line_ in open(f))
nrun = len(glob.glob(os.path.join(ROOT, "*_run*")))
print(f"[{LABEL}] requests {calls} (per run {calls / max(1, nrun):.1f}), mock-priced usd per run {usd / max(1, nrun):.2f}")
if os.path.exists(key_file):
    os.remove(key_file)
shutil.rmtree(ROOT, ignore_errors=True)
