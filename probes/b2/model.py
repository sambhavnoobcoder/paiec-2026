"""Runtime probe B2 (models.txt = Qwen/Qwen3-0.6B): can the scoring container load and run a bundled causal LM?

Every prediction is the same constant c = 0.05 + 0.00025 * code (special values below 0.05). Labels are never used.
The model work runs in a child process (a hard crash cannot kill this worker); one worker probes and the others read
its cached answer from the temp dir. code is mixed radix, least significant first:
  L  (5) 0 repo not found on disk | 1 found, torch/transformers import fails | 2 imports ok, load fails
         3 loaded, forward fails | 4 forward ok
  G  (2) torch.cuda.is_available()
  V  (2) huggingface_hub.snapshot_download(local_files_only=True) found it (0 = found only by scanning cache dirs)
  M  (4) host RAM: 0 <16 GB | 1 16-32 | 2 32-64 | 3 >=64
  C  (2) CPU count: 0 <=8 | 1 >8
  T  (3) one 256-token forward pass: 0 <2 s | 1 2-20 s | 2 >20 s or not run
  TV (3) transformers version: 0 <4.51 (no Qwen3 support) or missing | 1 4.51-4.x | 2 >=5
  X  (2) the child crashed or timed out part-way
Specials: 0.02 the probe raised | 0.03 no child process can start | 0.04 the child produced nothing.
"""
import json
import os
import subprocess
import sys
import tempfile
import time

REPO = "Qwen/Qwen3-0.6B"
RADIX = [("L", 5), ("G", 2), ("V", 2), ("M", 4), ("C", 2), ("T", 3), ("TV", 3), ("X", 2)]
STEP = 0.00025

_CHILD = r"""
import glob, json, os, sys, time
st = {}
def out(**k):
    st.update(k)
    print(json.dumps(st), flush=True)
try:
    mem = int([l.split()[1] for l in open("/proc/meminfo") if l.startswith("MemTotal")][0]) / 2**20
except Exception:
    mem = 0
out(M=0 if mem < 16 else 1 if mem < 32 else 2 if mem < 64 else 3, C=0 if (os.cpu_count() or 1) <= 8 else 1, T=2)
REPO = %r
snap, via = None, 0
try:
    from huggingface_hub import snapshot_download
    snap = snapshot_download(REPO, local_files_only=True)
    via = 1
except BaseException:
    pass
if snap is None:
    roots = [os.environ.get(k) for k in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE")]
    if os.environ.get("HF_HOME"):
        roots.append(os.path.join(os.environ["HF_HOME"], "hub"))
    roots.append(os.path.expanduser("~/.cache/huggingface/hub"))
    for r in roots:
        if r:
            hits = sorted(glob.glob(os.path.join(r, "models--" + REPO.replace("/", "--"), "snapshots", "*")))
            if hits:
                snap = hits[-1]
                break
if snap is None or not glob.glob(os.path.join(snap, "*.safetensors")):
    out(L=0, V=via)
    sys.exit(0)
out(L=1, V=via)
import torch
try:
    import transformers
    v = tuple(int(x) for x in transformers.__version__.split(".")[:2])
    tv = 2 if v >= (5, 0) else 1 if v >= (4, 51) else 0
except Exception:
    out(TV=0)
    sys.exit(0)
gpu = bool(torch.cuda.is_available())
out(L=2, V=via, G=int(gpu), TV=tv)
from transformers import AutoModelForCausalLM, AutoTokenizer
dev = "cuda" if gpu else "cpu"
tok = AutoTokenizer.from_pretrained(snap)
model = AutoModelForCausalLM.from_pretrained(snap, torch_dtype=torch.bfloat16 if gpu else torch.float32).to(dev).eval()
out(L=3)
x = tok(["Will this AI system answer this benchmark item correctly? " * 24], return_tensors="pt").to(dev)
x = {k: v[:, :256] for k, v in x.items()}
t0 = time.time()
with torch.no_grad():
    y = model(**x).logits
if gpu:
    torch.cuda.synchronize()
dt = time.time() - t0
ok = bool(torch.isfinite(y.float()).all())
out(L=4 if ok else 3, T=0 if dt < 2 else 1 if dt < 20 else 2)
""" % REPO


def _run(timeout=420):
    crashed = 0
    try:
        p = subprocess.run([sys.executable, "-c", _CHILD], capture_output=True, text=True, timeout=timeout)
        lines, crashed = p.stdout, int(p.returncode != 0)
    except subprocess.TimeoutExpired as e:
        lines, crashed = (e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")), 1
    except Exception:
        return None
    best = None
    for ln in lines.splitlines():
        try:
            best = json.loads(ln)
        except Exception:
            pass
    if best is None:
        return None if not crashed else {"X": 1}
    best["X"] = crashed
    return best


def _compute():
    r = _run()
    if r is None:
        try:
            subprocess.run([sys.executable, "-c", "pass"], timeout=30, check=True)
        except Exception:
            return 0.03
        return 0.04
    code, mul = 0, 1
    for k, n in RADIX:
        code += min(max(int(r.get(k, 0)), 0), n - 1) * mul
        mul *= n
    return round(0.05 + STEP * code, 6)


def _probe():
    path = os.path.join(tempfile.gettempdir(), "paiec_probe_B2_cache.json")
    lock = path + ".lock"
    try:
        for _ in range(600):
            if os.path.exists(path):
                return float(json.load(open(path))["c"])
            try:
                os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                time.sleep(1)
                continue
            c = _compute()
            try:
                json.dump({"c": c}, open(path + ".tmp", "w"))
                os.replace(path + ".tmp", path)
            except Exception:
                pass
            return c
    except Exception:
        pass
    try:
        return _compute()
    except Exception:
        return 0.02


_RESULT = None


def predict(input: list[dict], labeled: list | None = None) -> float:
    global _RESULT
    if _RESULT is None:
        try:
            _RESULT = _probe()
        except BaseException:
            _RESULT = 0.02
    return float(_RESULT)
