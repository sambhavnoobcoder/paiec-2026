"""Pre-registered hosted confirmation (with Addendum A budget stop) (judge_studies/HOSTED_PREREG.md): alternate arm A (judge on) and arm B
(judge off) on Codabench, one at a time; wait for each score; archive per-pair tables; log to runs.jsonl.
  python hosted_run.py <zip_A> <zip_B> <max_per_arm> <usd_per_item> [budget=80] [label_A=A]
Addendum B: the judge arm is labelled A3 (v3 scheduler); the budget stop counts every judge-arm run (A and A3).
Balance and the per-arm limit count finished runs only (failed or timed-out runs are excluded from the estimates).
RESUME=<arm>:<id> picks up a submission that is already in flight instead of submitting a new one."""
import os
import datetime, json, re, subprocess, sys, time
from pathlib import Path

ZA, ZB = sys.argv[1], sys.argv[2]
NMAX = int(sys.argv[3])
USD_ITEM = float(sys.argv[4])
BUDGET = float(sys.argv[5]) if len(sys.argv) > 5 else 80.0
LA = sys.argv[6] if len(sys.argv) > 6 else "A"
STOP = datetime.datetime(2026, 11, 5, 23, 59, tzinfo=datetime.timezone.utc)
LOG = Path("/root/paiec/hosted/runs.jsonl")
PY, BASE = "/root/paiec/.venv/bin/python", "/root/paiec/paiec_baseline"

def items_in(sid):
    t = Path(f"/root/paiec/results/{sid}/scoring_stdout.txt").read_text().split("Label budget")[0]
    return sum(int(m.group(1)) for m in re.finditer(r"subject_\d+\s+benchmark_\d+\s+(\d+)", t))

def spent():
    if not LOG.exists():
        return 0.0
    return sum(json.loads(l).get("est_usd", 0.0) for l in LOG.read_text().splitlines())

def done(arm):
    if not LOG.exists():
        return 0
    return sum(1 for l in LOG.read_text().splitlines() if json.loads(l)["arm"] == arm and json.loads(l)["status"] == "Finished")

def submit(zp):
    out = subprocess.run([PY, "submit_api.py", zp], cwd=BASE, capture_output=True, text=True, timeout=600).stdout
    m = re.search(r"Submission created: (\d+)", out)
    if not m:
        raise RuntimeError("submit failed: " + out[-400:])
    return m.group(1)

def wait(sid, limit_s=5400):
    t0 = time.time()
    while time.time() - t0 < limit_s:
        out = subprocess.run([PY, "submit_api.py", "--status", sid], cwd=BASE, capture_output=True, text=True, timeout=120).stdout
        st = re.search(r"Status: (\w+)", out)
        st = st.group(1) if st else "?"
        if st in ("Finished", "Failed", "Cancelled"):
            sc = re.search(r"'score': '([0-9.]+)', 'column_key': 'brier'", out)
            return st, float(sc.group(1)) if sc else None
        time.sleep(45)
    return "Timeout", None

while True:
    if datetime.datetime.now(datetime.timezone.utc) > STOP:
        print("stop: date limit"); break
    if spent() >= BUDGET:
        print("stop: budget (Addendum A), estimated", round(spent(), 2)); break
    a, b = done(LA), done("B")
    if a >= NMAX and b >= NMAX:
        print("stop: run limit"); break
    arm = LA if a <= b else "B"
    resume = os.environ.pop("RESUME", "")
    if resume:
        arm, sid = resume.split(":")
    else:
        sid = submit(ZA if arm == LA else ZB)
    st, alc = wait(sid)
    subprocess.run([PY, "/root/paiec/fetch_details.py", sid], capture_output=True, timeout=300)
    est = 0.0
    if arm == LA:
        try:
            est = items_in(sid) * USD_ITEM * 1.2
        except Exception:
            est = 10.0          # unknown size: charge the per-run cap
    rec = {"arm": arm, "id": sid, "status": st, "alc": alc, "est_usd": round(est, 2), "spent": round(spent() + est, 2),
           "t": datetime.datetime.now(datetime.timezone.utc).isoformat()}
    with LOG.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)
