"""Hosted-pattern test of a judge build. At every budget, W fresh worker processes (spawned) share one state dir, take
the distinct targets from one queue (order "pair": grouped by pair as listed; "shuffle": random), and are killed when
the budget is in (requests still in flight die with them), as on the Codabench scorer (streaming_alc_v1, up to 16
workers, workers recreated per checkpoint, files in the submission folder kept). The mock judge replays the saved
Opus answers after a real latency (x_api/fmt batch calls). Every timing constant is scaled by TS (model:
PAIEC_TIME_SCALE; mock: MOCK_LAT_SCALE, set by the caller); reported call times are divided back by TS.

  python test_hosted.py <build> <truth.json> <answers glob> <label> <n_runs> <port> <order> [W=16] [TS=0.25] [pools=nat,ext]
"""
import glob
import json
import multiprocessing as mp
import os
import random
import shutil
import sys
import tempfile
import time

sys.path.insert(0, "/srv/swarm/eval")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from swarmlib import BUD, InProcess, inputs_of, labeled_at, paired, score_run  # noqa: E402
import hosted_worker  # noqa: E402


def build_pools(truth, aglob, nruns):
    T = json.load(open(truth))
    ANS = {}
    for f in sorted(glob.glob(aglob)):
        for r in json.load(open(f)):
            ANS[r["pair"]] = r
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

    def runs(n, g, seed):                                # the pools of sim_conf.py / test_sim.py, unchanged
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
    return {"nat": runs(200, 0.0, 1)[:nruns], "ext": runs(200, 1.5, 2)[:nruns]}


def run_budget(ctx, build, env, labeled, inputs, order, rng, W):
    q_in, q_out = ctx.Queue(), ctx.Queue()
    procs = [ctx.Process(target=hosted_worker.main, args=(build, labeled, q_in, q_out, env), daemon=True)
             for _ in range(min(W, len(inputs)))]
    for p in procs:
        p.start()
    for _ in procs:
        q_out.get()
    idx = list(range(len(inputs)))
    if order == "shuffle":
        rng.shuffle(idx)
    for i in idx:
        q_in.put((i, inputs[i]))
    for _ in procs:
        q_in.put(None)
    out, secs = [None] * len(inputs), []
    for _ in idx:
        i, p, s = q_out.get()
        out[i] = 0.5 if p is None else p
        secs.append(s)
    for p in procs:
        p.terminate()
    for p in procs:
        p.join()
    return out, secs


def main():
    build, truth, aglob, label = sys.argv[1:5]
    nruns, port, order = int(sys.argv[5]), int(sys.argv[6]), sys.argv[7]
    W = int(sys.argv[8]) if len(sys.argv) > 8 else 16
    TS = float(sys.argv[9]) if len(sys.argv) > 9 else 0.25
    which = (sys.argv[10] if len(sys.argv) > 10 else "nat,ext").split(",")
    pools = build_pools(truth, aglob, nruns)
    key_file = os.path.join(build, "anthropic_api_key.txt")
    open(key_file, "w").write("test-key-not-real")
    root = tempfile.mkdtemp(prefix=f"paiec_hosted_{label}_")
    ctx = mp.get_context("spawn")
    rng = random.Random(7)
    for k in which:
        rs = pools[k]
        bal, bper = [], []
        base = InProcess("/srv/swarm/baseline_eb")
        bpreds = []
        for run in rs:
            pb = []
            for b in BUD:
                base.reset()
                pb.append(base.predict_all(labeled_at(run, b), inputs_of(run)))
            a, per = score_run(run, pb)
            bal.append(a)
            bper.append(per)
            bpreds.append(pb)
        oal, oper, allsecs, reqs, items, same0, tot0 = [], [], [], 0, 0, 0, 0
        t0 = time.time()
        for r, run in enumerate(rs):
            state = os.path.join(root, f"{k}_run{r:03d}")
            os.makedirs(state)
            env = {"PAIEC_STATE_DIR": state, "PAIEC_API_BASE": f"http://127.0.0.1:{port}", "PAIEC_TIME_SCALE": str(TS)}
            pb = []
            for bi, b in enumerate(BUD):
                preds, secs = run_budget(ctx, build, env, labeled_at(run, b), inputs_of(run), order, rng, W)
                pb.append(preds)
                allsecs += [s / TS for s in secs]
                if b == 0:
                    same0 += sum(x == y for x, y in zip(preds, bpreds[r][0]))
                    tot0 += len(preds)
            a, per = score_run(run, pb)
            oal.append(a)
            oper.append(per)
            cf = os.path.join(state, "calls.jsonl")
            if os.path.exists(cf):
                rows = [json.loads(x) for x in open(cf)]
                reqs += len(rows)
                items += sum(x["n"] for x in rows)
        wall = time.time() - t0
        g = paired(bal, oal, n_boot=1000)
        pbud = [sum(p[i] for p in bper) / len(bper) - sum(p[i] for p in oper) / len(oper) for i in range(len(BUD))]
        ss = sorted(allsecs)
        nev = sum(len(inputs_of(run)) for run in rs)
        print(f"[{label} {order} W{W}] {k}: gain {g["mean_diff"] * 1000:+5.1f} [{g["ci95"][0] * 1000:+5.1f},{g["ci95"][1] * 1000:+5.1f}] per 1000 ALC"
              + "  per budget " + " ".join(f"B{b}:{x * 1000:+.1f}" for b, x in zip(BUD, pbud))
              + f"  | B0 = pooling {same0}/{tot0}  | call s p50 {ss[len(ss) // 2]:.1f} p99 {ss[int(.99 * len(ss))]:.1f} max {ss[-1]:.1f}"
              + f"  | requests/run {reqs / len(rs):.1f} items sent/eval item {items / max(1, nev):.2f}  | wall {wall:.0f}s", flush=True)
    os.remove(key_file)
    shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
