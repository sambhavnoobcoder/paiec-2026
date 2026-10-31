"""After the Kaggle G2 run: Qwen3.8 judge -> Platt (a, c) on cal -> the pre-registered pipeline check with Qwen as judge.

  python3 finalize_g2.py <dir with g2/g2_items.jsonl> [label]
Writes <dir>/sim/<set>_<view>.json (Opus answer format), runs the frozen sim_conf.py logic (x_opus4 = round 2 dev,
x_opus5 = lock, x_opus3 = round 1) with a, c fixed from the Qwen cal fit, and <dir>/params_qwen.json (only a, c change).
Gains are vs the final EB, 1/1000 ALC; same configs, runs and seeds as PREREG.md.
"""
import json
import math
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

R = Path("/root/paiec")
D = Path(sys.argv[1])
LABEL = sys.argv[2] if len(sys.argv) > 2 else "qwen38"
rows = [json.loads(l) for l in open(D / "g2" / "g2_items.jsonl")]
print(f"[{LABEL}] rows {len(rows)}")
cov = {}
for r in rows:
    cov[(r["set"], r["view"])] = cov.get((r["set"], r["view"]), 0) + 1
print(f"[{LABEL}] coverage", dict(sorted(("/".join(k), v) for k, v in cov.items())))


def lg(p):
    p = max(1e-4, min(1 - 1e-4, p))
    return math.log(p / (1 - p))


def platt(xs, ys):
    """Logistic fit of y on x (Platt). Damped Newton: Qwen P(yes) is mostly saturated, so the curvature is near zero
    and a full Newton step from (1, 0) overshoots (the Kaggle run overflowed exp there). Halve the step until the
    negative log-likelihood drops."""
    def sg(z):
        z = max(-35.0, min(35.0, z))
        return 1 / (1 + math.exp(-z))

    def nll(a, c):
        s = 0.0
        for x, y in zip(xs, ys):
            q = min(max(sg(a * x + c), 1e-12), 1 - 1e-12)
            s -= y * math.log(q) + (1 - y) * math.log(1 - q)
        return s

    a, c = 1.0, 0.0
    f = nll(a, c)
    for _ in range(200):
        ga = gc = haa = hac = hcc = 0.0
        for x, y in zip(xs, ys):
            q = sg(a * x + c)
            ga += (y - q) * x
            gc += y - q
            w = q * (1 - q)
            haa -= w * x * x
            hac -= w * x
            hcc -= w
        det = haa * hcc - hac * hac
        if abs(det) < 1e-12:
            da, dc = 1e-3 * ga, 1e-3 * gc            # flat: small gradient step instead
        else:
            da, dc = -(hcc * ga - hac * gc) / det, -(-hac * ga + haa * gc) / det
        step = 1.0
        while step > 1e-8:
            na, nc = a + step * da, c + step * dc
            nf = nll(na, nc)
            if nf < f:
                break
            step /= 2
        else:
            break
        done = f - nf < 1e-9
        a, c, f = na, nc, nf
        if done:
            break
    return a, c


def auc(ps, ys):
    pos = sorted(p for p, y in zip(ps, ys) if y)
    neg = sorted(p for p, y in zip(ps, ys) if not y)
    if not pos or not neg:
        return float("nan")
    import bisect
    s = sum(bisect.bisect_left(neg, p) + 0.5 * (bisect.bisect_right(neg, p) - bisect.bisect_left(neg, p)) for p in pos)
    return s / (len(pos) * len(neg))


cal = [r for r in rows if r["set"] == "cal" and r["view"] == "V1"]
if len(cal) < 500:
    sys.exit(f"[{LABEL}] only {len(cal)} cal rows: not enough for Platt")
a, c = platt([lg(r["p"]) for r in cal], [r["y"] for r in cal])
print(f"[{LABEL}] Platt on {len(cal)} cal items: a={a:.3f} c={c:.3f}")
for st in ("cal", "dev", "r1", "r2", "lock"):
    for v in ("V1", "V1L"):
        rr = [r for r in rows if r["set"] == st and r["view"] == v]
        if rr:
            ps, ys = [r["p"] for r in rr], [r["y"] for r in rr]
            pc = [1 / (1 + math.exp(-(a * lg(p) + c))) for p in ps]
            print(f"[{LABEL}] {st:4s} {v:3s} n={len(rr):5d} AUC {auc(ps, ys):.3f}  Brier raw {sum((p - y) ** 2 for p, y in zip(ps, ys)) / len(ps):.4f}"
                  f"  platt {sum((p - y) ** 2 for p, y in zip(pc, ys)) / len(ps):.4f}  base {sum(ys) / len(ys):.3f}")

# Opus-format answers per set/view
sim = D / "sim"
sim.mkdir(exist_ok=True)
for (st, v) in cov:
    if st in ("r1", "r2", "lock"):
        by = {}
        for r in rows:
            if r["set"] == st and r["view"] == v:
                by.setdefault(r["pair"], []).append({"n": r["n"], "p_correct": r["p"]})
        (sim / f"{st}_{v}.json").write_text(json.dumps([{"pair": k, "items": it} for k, it in by.items()]))

# the frozen confirmation script with calibration replaced by the Qwen cal fit
src = (R / "x_opus4" / "sim_conf.py").read_text()
i, j = src.index("# --- calibration on the TRAINING answers"), src.index("# --- mini-runs")
patched = src[:i] + ("import os\na, c = float(os.environ['G2_A']), float(os.environ['G2_C'])\n"
                     "print(f\"[{LABEL}] calibration fixed from the G2 cal fit: a={a:.3f} c={c:.3f}; judged pairs {len(PAIRP)}\")\n\n") + src[j:]
(D / "sim_g2.py").write_text(patched)
TRUTH = {"r1": R / "x_opus3/truth.json", "r2": R / "x_opus4/truth.json", "lock": R / "x_opus5/truth.json"}
env = dict(os.environ, G2_A=repr(a), G2_C=repr(c))
jobs = [(st, v) for st in ("r2", "lock", "r1") for v in ("V1", "V1L") if (sim / f"{st}_{v}.json").exists()]


def run(job):
    st, v = job
    p = subprocess.run([sys.executable, str(D / "sim_g2.py"), str(TRUTH[st]), str(sim / f"{st}_{v}.json"), f"{LABEL}:{st}:{v}"],
                       capture_output=True, text=True, env=env)
    return p.stdout + (p.stderr[-800:] if p.returncode else "")


with ThreadPoolExecutor(3) as ex:
    for out in ex.map(run, jobs):
        print(out.strip())
P = json.loads((R / "x_sub/params.json").read_text())
P.update(a=round(a, 4), c=round(c, 4))
P["_note"] = f"a, c = Platt fit of the Qwen3.8 judge on {len(cal)} cal items (G2 run, {LABEL})"
(D / "params_qwen.json").write_text(json.dumps(P))
print(f"[{LABEL}] wrote {D / 'params_qwen.json'}")
