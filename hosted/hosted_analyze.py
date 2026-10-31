"""Pair-matched analysis for HOSTED_PREREG.md. Reads runs.jsonl and results/<id>/scoring_stdout.txt.
  python hosted_analyze.py [judge arm label, default A3 (Addendum B); A = the v2 run, reported separately]"""
import json, random, re, statistics as S, sys
from collections import defaultdict
from pathlib import Path

BUD = [0, 1, 3, 7, 15, 31]

def parse(sid):
    txt = Path(f"/root/paiec/results/{sid}/scoring_stdout.txt").read_text()
    out = defaultdict(dict)
    sec = None
    for line in txt.splitlines():
        if line.startswith("ALC summary"):
            sec = "alc"
        m = re.match(r"Label budget: (\d+)", line)
        if m:
            sec = int(m.group(1))
        m = re.match(r"(subject_\d+)\s+(benchmark_\d+)\s+(\d+)\s+([0-9.]+)\s+([0-9.]+)", line)
        if m and sec is not None:
            out[(m.group(1), m.group(2))][sec] = float(m.group(4))
    return out

runs = [json.loads(l) for l in Path("/root/paiec/hosted/runs.jsonl").read_text().splitlines()]
JA = sys.argv[1] if len(sys.argv) > 1 else "A3"
runs = [dict(r, arm="A" if r["arm"] == JA else r["arm"]) for r in runs if r["arm"] in (JA, "B")]
ok = [r for r in runs if r["status"] == "Finished"]
by = {"A": defaultdict(lambda: defaultdict(list)), "B": defaultdict(lambda: defaultdict(list))}
print("judge arm:", JA, "(shown as A below)")
for r in ok:
    for pair, vals in parse(r["id"]).items():
        for k, v in vals.items():
            by[r["arm"]][pair][k].append(v)
print("runs:", {a: sum(1 for r in ok if r["arm"] == a) for a in "AB"}, "| failed:", [r["id"] for r in runs if r["status"] != "Finished"])
print("run-level ALC mean  A %.4f  B %.4f" % (S.mean([r["alc"] for r in ok if r["arm"] == "A"] or [float("nan")]),
                                              S.mean([r["alc"] for r in ok if r["arm"] == "B"] or [float("nan")])))
common = sorted(set(by["A"]) & set(by["B"]))
print("pairs seen in both arms:", len(common), "| benchmarks:", len({p[1] for p in common}))
if len(common) < 3:
    raise SystemExit("too few matched pairs yet")

def est(key, pairs):
    return [S.mean(by["B"][p][key]) - S.mean(by["A"][p][key]) for p in pairs if by["A"][p].get(key) and by["B"][p].get(key)]

rng = random.Random(0)
for key, name in [("alc", "ALC")] + [(b, "B%d" % b) for b in BUD]:
    d = est(key, common)
    boots = sorted(S.mean(rng.choices(d, k=len(d))) for _ in range(10000))
    print("%-4s gain %+7.2f e-3  95%% CI [%+7.2f, %+7.2f]  (pairs %d)" % (name, 1000 * S.mean(d), 1000 * boots[250], 1000 * boots[9749], len(d)))
benches = sorted({p[1] for p in common})
bb = []
for _ in range(10000):
    pick = rng.choices(benches, k=len(benches))
    d = [x for b in pick for x in est("alc", [p for p in common if p[1] == b])]
    bb.append(S.mean(d))
bb.sort()
print("ALC gain, benchmark-resampled 95%% CI [%+.2f, %+.2f] e-3" % (1000 * bb[250], 1000 * bb[9749]))
