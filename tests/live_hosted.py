"""Live check of a keyed judge build under the hosted call pattern: 16 fresh worker processes per budget sharing one
state dir, real Anthropic API, real time. Same dev run as live_check.py (runs_dev_ext.pkl[0]), against judge-off.
  python live_hosted.py <keyed build dir> [order=pair] [W=16]"""
import json
import multiprocessing as mp
import os
import pickle
import random
import sys
import tempfile
import time

sys.path.insert(0, "/srv/swarm/eval")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from swarmlib import BUD, InProcess, evaluate, inputs_of, labeled_at, score_run  # noqa: E402
from test_hosted import run_budget  # noqa: E402


def main():
    build = os.path.abspath(sys.argv[1])
    order = sys.argv[2] if len(sys.argv) > 2 else "pair"
    W = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    run = pickle.load(open("/srv/swarm/data/runs_dev_ext.pkl", "rb"))[0]
    state = tempfile.mkdtemp(prefix="judge_state_h_")
    print("state", state, flush=True)
    env = {"PAIEC_STATE_DIR": state}
    ctx = mp.get_context("spawn")
    rng = random.Random(7)
    pb, secs = [], []
    t0 = time.time()
    for b in BUD:
        tb = time.time()
        preds, s = run_budget(ctx, build, env, labeled_at(run, b), inputs_of(run), order, rng, W)
        pb.append(preds)
        secs += s
        print(f"  budget {b}: {time.time() - tb:.0f} s, max call {max(s):.1f} s", flush=True)
    on, per_on = score_run(run, pb)
    off, per_off = evaluate([run], InProcess("/root/paiec/x_api/build_off"))
    rows = [json.loads(x) for x in open(os.path.join(state, "calls.jsonl"))] if os.path.exists(os.path.join(state, "calls.jsonl")) else []
    usd = sum(r.get("usd", 0) for r in rows)
    n_eval = len(inputs_of(run))
    ss = sorted(secs)
    print(f"wall {time.time() - t0:.0f} s | requests {len(rows)} | items sent {sum(r["n"] for r in rows)} | est USD {usd:.3f} "
          f"| USD per eval item {usd / n_eval:.5f} | call s p50 {ss[len(ss) // 2]:.1f} p99 {ss[int(.99 * len(ss))]:.1f} max {ss[-1]:.1f}")
    print("stop reasons:", {k: sum(1 for r in rows if r.get("stop") == k) for k in {r.get("stop") for r in rows}})
    print("per budget on :", " ".join(f"{x:.4f}" for x in per_on))
    print("per budget off:", " ".join(f"{x:.4f}" for x in per_off[0]))
    print(f"ALC judge-on {on:.4f}  judge-off {off[0]:.4f}  gain {1000 * (off[0] - on):+.1f} e-3 (one run: a smoke test, not evidence)")
    for f in ("stopped", "pause_until"):
        if os.path.exists(os.path.join(state, f)):
            print("FLAG", f)


if __name__ == "__main__":
    main()
