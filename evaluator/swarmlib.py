"""Shared PAIEC protocol emulation for the swarm: build `labeled` snapshots, call a method, score Brier ALC.

A run is a list of pairs. A pair is {"bench", "subject", "p", "acq": [(item, y)], "eval": [(item, y)]}.
At each budget b in 0,1,3,7,15,31 the method sees labeled = the first b acquisition labels of EVERY pair of the run
(as on the real scorer, which carries other pairs' labels), interleaved pair by pair, and predicts every evaluation
item of every pair. Brier per pair per budget; ALC = 0.1 B0 + 0.2 B1 + 0.2 B3 + 0.2 B7 + 0.2 B15 + 0.1 B31; pairs are
averaged equally inside a run; runs are averaged.
Workers are fresh per budget on the real scorer, so the executor reloads the method before each budget.
"""
import importlib.util
import json
import math
import os
import random
import sys

BUD = [0, 1, 3, 7, 15, 31]
W = [0.1, 0.2, 0.2, 0.2, 0.2, 0.1]


def labeled_at(run, b):
    out = []
    for i in range(b):
        for pr in run:
            if i < len(pr["acq"]):
                item, y = pr["acq"][i]
                out.append([[pr["subject"], item], int(y)])
    return out


def inputs_of(run):
    return [[pr["subject"], item] for pr in run for item, _ in pr["eval"]]


def score_run(run, preds_by_budget):
    """preds_by_budget: list (per budget) of flat prediction lists in inputs_of(run) order. Returns ALC and per-budget Brier."""
    per_budget = []
    alc = 0.0
    for t, w in enumerate(W):
        preds = preds_by_budget[t]
        k = 0
        pair_briers = []
        for pr in run:
            n = len(pr["eval"])
            s = 0.0
            for j in range(n):
                p = preds[k + j]
                s += (p - pr["eval"][j][1]) ** 2
            pair_briers.append(s / max(1, n))
            k += n
        bb = sum(pair_briers) / len(pair_briers)
        per_budget.append(bb)
        alc += w * bb
    return alc, per_budget


def clean(p):
    try:
        p = float(p)
    except Exception:
        return 0.5, True
    if not math.isfinite(p) or p < 0.0 or p > 1.0:
        return 0.5, True
    return p, False


class InProcess:
    """Loads model.py from a method dir in this process (smoke tests inside the agent container)."""

    def __init__(self, method_dir):
        self.dir = os.path.abspath(method_dir)
        self.errors = 0
        self.mod = None

    def reset(self):
        if self.dir not in sys.path:
            sys.path.insert(0, self.dir)
        spec = importlib.util.spec_from_file_location(f"m_{random.randrange(1 << 30)}", os.path.join(self.dir, "model.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.mod = mod

    def predict_all(self, labeled, inputs):
        out = []
        for inp in inputs:
            try:
                p = self.mod.predict(inp, labeled)
            except Exception:
                p = None
            p, bad = clean(p)
            self.errors += bad
            out.append(p)
        return out

    def close(self):
        pass


def evaluate(runs, ex, deadline=None):
    import time
    alcs, budgets = [], []
    for run in runs:
        inputs = inputs_of(run)
        pb = []
        for b in BUD:
            ex.reset()
            pb.append(ex.predict_all(labeled_at(run, b), inputs))
            if deadline and time.time() > deadline:
                raise TimeoutError("evaluation deadline")
        a, per = score_run(run, pb)
        alcs.append(a)
        budgets.append(per)
    return alcs, budgets


def paired(a, base, n_boot=2000, seed=0):
    d = [x - y for x, y in zip(a, base)]
    m = sum(d) / len(d)
    rng = random.Random(seed)
    bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n_boot))
    return {"mean_diff": m, "ci95": [bs[int(0.025 * n_boot)], bs[int(0.975 * n_boot)]]}
