"""Score one method dir on the DEV runs (or LOCK, only by Claude) inside a no-network container; print JSON.

  python evaluate.py <method_dir> [quick|full] [dev|lock] [--baseline]
Gain = baseline ALC - method ALC (positive = better), paired by run, with a bootstrap 95% interval.
"""
import json
import os
import pickle
import select
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from swarmlib import BUD, evaluate, paired  # noqa: E402

DATA = "/srv/swarm/data"
IMAGE = "paiec-swarm:1"
SIZES = {"quick": {"nat": 60, "ext": 60, "dense": 20}, "full": {"nat": 120, "ext": 120, "dense": 40}}


class Bridge:
    def __init__(self, method_dir, mem="1500m"):
        self.p = subprocess.Popen(
            ["docker", "run", "-i", "--rm", "--network", "none", "--memory", mem, "--cpus", "1", "--pids-limit", "128",
             "--read-only", "--tmpfs", "/tmp:size=256m", "-v", f"{os.path.abspath(method_dir)}:/m:ro", IMAGE,
             "python", "-u", "/opt/bridge.py"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.errors = 0

    def _rpc(self, msg, timeout=240):
        self.p.stdin.write(json.dumps(msg) + "\n")
        self.p.stdin.flush()
        r, _, _ = select.select([self.p.stdout], [], [], timeout)
        if not r:
            raise TimeoutError("method too slow")
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError("method container died")
        out = json.loads(line)
        if not out.get("ok"):
            raise RuntimeError(out.get("error", "unknown"))
        return out

    def reset(self):
        self._rpc({"cmd": "reset"})

    def predict_all(self, labeled, inputs):
        out = self._rpc({"cmd": "predict", "labeled": labeled, "inputs": inputs})
        self.errors += out["errors"]
        return out["preds"]

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=20)
        except Exception:
            self.p.kill()


def main():
    a = sys.argv[1:]
    method = a[0]
    mode = a[1] if len(a) > 1 else "quick"
    split = a[2] if len(a) > 2 else "dev"
    t0 = time.time()
    res = {"method": method, "mode": mode, "split": split, "alc": {}, "gain": {}, "per_budget": {}}
    base_path = f"/srv/swarm/eval/baseline_{split}_{mode}.json"
    base = json.load(open(base_path)) if os.path.exists(base_path) and "--baseline" not in a else None
    ex = Bridge(method)
    try:
        for kind, n in SIZES[mode].items():
            runs = pickle.load(open(f"{DATA}/runs_{split}_{kind}.pkl", "rb"))[:n]
            alcs, budgets = evaluate(runs, ex, deadline=t0 + 45 * 60)
            res["alc"][kind] = sum(alcs) / len(alcs)
            res["per_budget"][kind] = [sum(b[i] for b in budgets) / len(budgets) for i in range(len(BUD))]
            res.setdefault("runs", {})[kind] = alcs
            if base:
                res["gain"][kind] = paired(base["runs"][kind], alcs)
        res["errors"] = ex.errors
        res["ok"] = True
    except Exception as e:
        res["ok"] = False
        res["error"] = repr(e)[:500]
    finally:
        ex.close()
    res["seconds"] = round(time.time() - t0, 1)
    if "--baseline" in a and res["ok"]:
        json.dump(res, open(base_path, "w"))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
