"""G2: Qwen3.8-27B (official FP8 weights, dequantized to bf16 by qload.py) as an item judge, offline on one GPU.

  python g2_judge.py <model_dir> <payload.json.xz> <out_dir> <minutes>
Views (one forward each; the answer is read from the next-token logits, no generation):
  V1  runtime view (features 200 / text 400) -> P(yes)   every set
  V1L long view (features 300 / text 1500)   -> P(yes)   r1, r2, lock
Checks before the main pass, written to out_dir/g2_checks.json:
  - batched vs one-by-one scores (left padding must not change the answer);
  - fla kernels vs the torch reference path (speed and score difference: the competition machine may lack fla).
Rows go to out_dir/g2_items.jsonl as they are scored (set, pair, n, view, p, mass), so a cut-off run keeps its work.
"""
import json
import lzma
import math
import os
import sys
import time

import torch
import transformers
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jcore  # noqa: E402
import qload  # noqa: E402

MODEL, PAYLOAD, OUT, MINUTES = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
DEV = os.environ.get("G2_DEVICE", "cuda")          # cpu for the local test
LIMIT = int(os.environ.get("G2_LIMIT", "0"))       # jobs per set, 0 = all (local test only)
T0 = time.time()
DEADLINE = T0 + MINUTES * 60
os.makedirs(OUT, exist_ok=True)
CHECKS = {}


def log(*a):
    print(time.strftime("%H:%M:%S"), f"[{(time.time() - T0) / 60:5.1f} min]", *a, flush=True)


def save_checks():
    json.dump(CHECKS, open(os.path.join(OUT, "g2_checks.json"), "w"), indent=1)


def kernels(mod, model):
    """Which linear-attention / conv implementations the model will call."""
    out = {}
    for name in ("torch_chunk_gated_delta_rule", "causal_conv1d_fn", "torch_recurrent_gated_delta_rule"):
        f = getattr(mod, name, None)
        if f is not None:
            impl = getattr(f, "__wrapped__", None)
            out[name] = "torch reference" if impl is None else "wrapped"
    for m in model.modules():                                 # what the first linear-attention layer will call
        f = getattr(m, "chunk_gated_delta_rule", None)
        if f is not None:
            out["layer_kernel"] = f"{getattr(f, '__module__', '?')}.{getattr(f, '__name__', '?')}"
            break
    try:
        import fla  # noqa: F401
        out["fla_import"] = f"ok {getattr(fla, '__version__', '?')}"
    except Exception as e:  # noqa: BLE001
        out["fla_import"] = f"no: {e!r}"[:200]
    return out


def force_torch(mod, model, on):
    """Swap the module-level kernels for their torch reference functions (on) or back (off)."""
    if not hasattr(force_torch, "saved"):
        force_torch.saved = {}
    for name in ("torch_chunk_gated_delta_rule", "causal_conv1d_fn", "torch_recurrent_gated_delta_rule", "causal_conv1d_update"):
        f = getattr(mod, name, None)
        if f is None:
            continue
        if on:
            force_torch.saved.setdefault(name, f)
            setattr(mod, name, getattr(force_torch.saved[name], "__wrapped__", force_torch.saved[name]))
        elif name in force_torch.saved:
            setattr(mod, name, force_torch.saved[name])
    for m in model.modules():                                 # older versions keep the kernel on the layer
        if hasattr(m, "chunk_gated_delta_rule") and hasattr(mod, "torch_chunk_gated_delta_rule"):
            if on:
                m._g2_saved = getattr(m, "_g2_saved", m.chunk_gated_delta_rule)
                m.chunk_gated_delta_rule = getattr(mod, "torch_chunk_gated_delta_rule")
            elif hasattr(m, "_g2_saved"):
                m.chunk_gated_delta_rule = m._g2_saved


# ---- environment and model
CHECKS["env"] = {"torch": torch.__version__, "transformers": transformers.__version__, "cuda": torch.version.cuda,
                 "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                 "gpu_mem_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1) if torch.cuda.is_available() else None}
try:
    import triton
    CHECKS["env"]["triton"] = triton.__version__
except Exception as e:  # noqa: BLE001
    CHECKS["env"]["triton"] = f"no: {e!r}"[:120]
log("env", CHECKS["env"])
t = time.time()
model, how = qload.load(MODEL, device=DEV)
tok = AutoTokenizer.from_pretrained(MODEL)
CHECKS["load"] = {"how": how, "seconds": round(time.time() - t),
                  "gpu_alloc_gib": round(torch.cuda.memory_allocated() / 2**30, 1) if torch.cuda.is_available() else None}
log("loaded", CHECKS["load"])
MOD = sys.modules[type(model).__module__]
CHECKS["kernels"] = kernels(MOD, model)
log("kernels", CHECKS["kernels"])
J = jcore.Judge(tok, model, device=DEV)
CHECKS["yes_no_ids"] = [len(J.yes), len(J.no)]
save_checks()

# ---- payload
P = json.loads(lzma.decompress(open(PAYLOAD, "rb").read()))
SUB, IT, JOBS = P["sub"], P["it"], P["jobs"]
if LIMIT:
    JOBS = [j for k in ("cal", "dev", "r1", "r2", "lock") for j in [x for x in JOBS if x[0] == k][:LIMIT]]
log(f"payload: {len(JOBS)} jobs, {len(SUB)} systems, {len(IT)} items")


def view(i, long):
    f, t, fl, tl = IT[i]
    return {"features": fl, "text": tl} if long else {"features": f, "text": t}


def prompts(jobs, long):
    return [J.prompt(SUB[j[3]], view(j[4], long)) for j in jobs]


# ---- checks: left padding, and fla vs torch reference
FORCED = False
probe = [j for j in JOBS if j[0] == "r2"][:48]
pp = prompts(probe, False)
t = time.time()
try:
    batched = J.p_yes(pp)
except Exception as e:  # noqa: BLE001 - a broken fast kernel (e.g. triton mismatch): use the torch path for the run
    CHECKS["default_kernel_error"] = repr(e)[:400]
    log("default kernels failed, switching to the torch reference path:", CHECKS["default_kernel_error"])
    force_torch(MOD, model, True)
    FORCED = True
    t = time.time()
    batched = J.p_yes(pp)
tb = time.time() - t
single = [J.p_yes([p], max_bs=1)[0] for p in pp[:16]]
d = [abs(a[0] - b[0]) for a, b in zip(batched[:16], single) if a and b]
ntok = sum(len(tok(p, add_special_tokens=False).input_ids) for p in pp)
CHECKS["padding"] = {"max_abs_dp_batched_vs_single": max(d) if d else None, "n": len(d)}
CHECKS["speed_default"] = {"prompts": len(pp), "tokens": ntok, "seconds": round(tb, 2), "prompts_per_s": round(len(pp) / tb, 2)}
log("padding check", CHECKS["padding"], "speed", CHECKS["speed_default"])
try:
    force_torch(MOD, model, True)
    t = time.time()
    ref = J.p_yes(pp)
    tr = time.time() - t
    if not FORCED:
        force_torch(MOD, model, False)
    d = [abs(a[0] - b[0]) for a, b in zip(batched, ref) if a and b]
    CHECKS["torch_reference"] = {"seconds": round(tr, 2), "prompts_per_s": round(len(pp) / tr, 2),
                                 "max_abs_dp_vs_default": max(d) if d else None}
except Exception as e:  # noqa: BLE001
    if not FORCED:
        force_torch(MOD, model, False)
    CHECKS["torch_reference"] = {"error": repr(e)[:300]}
log("torch reference path", CHECKS["torch_reference"])
save_checks()

# ---- main pass: V1 for every set (calibration first), then V1L
outf = open(os.path.join(OUT, "g2_items.jsonl"), "a")
order = [("cal", False), ("r2", False), ("lock", False), ("r1", False), ("dev", False),
         ("r2", True), ("lock", True), ("r1", True)]
done_sets = []
for st, long in order:
    if time.time() > DEADLINE:
        log("deadline: stopping before", st, "long" if long else "")
        break
    jobs = [j for j in JOBS if j[0] == st]
    t = time.time()
    res = J.p_yes(prompts(jobs, long), deadline=DEADLINE)
    vname = "V1L" if long else "V1"
    n = 0
    for j, r in zip(jobs, res):
        if r:
            outf.write(json.dumps({"set": st, "pair": j[1], "n": j[2], "view": vname, "p": r[0], "mass": r[1], "y": j[5]}) + "\n")
            n += 1
    outf.flush()
    done_sets.append(f"{st}/{vname}")
    log(f"{st} {vname}: {n}/{len(jobs)} scored in {time.time() - t:.0f} s")
CHECKS["done"] = done_sets
save_checks()
outf.close()


# ---- headline metrics
def auc(ps, ys):
    pos = [p for p, y in zip(ps, ys) if y]
    neg = [p for p, y in zip(ps, ys) if not y]
    if not pos or not neg:
        return float("nan")
    s = sorted([(p, 1) for p in pos] + [(p, 0) for p in neg])
    r, i, rs = 0.0, 0, 0.0
    while i < len(s):
        k = i
        while k < len(s) and s[k][0] == s[i][0]:
            k += 1
        rank = (i + k + 1) / 2
        rs += rank * sum(1 for x in s[i:k] if x[1])
        i = k
    return (rs - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


rows = [json.loads(l) for l in open(os.path.join(OUT, "g2_items.jsonl"))]
cal = [r for r in rows if r["set"] == "cal" and r["view"] == "V1"]
a, c = 1.0, 0.0
if cal:
    xs = [math.log(max(1e-4, min(1 - 1e-4, r["p"])) / (1 - max(1e-4, min(1 - 1e-4, r["p"])))) for r in cal]
    ys = [r["y"] for r in cal]
    for _ in range(50):
        ga = gc = haa = hac = hcc = 0.0
        for x, y in zip(xs, ys):
            p = 1 / (1 + math.exp(-(a * x + c)))
            ga += (y - p) * x
            gc += y - p
            w = p * (1 - p)
            haa -= w * x * x
            hac -= w * x
            hcc -= w
        det = haa * hcc - hac * hac
        a -= (hcc * ga - hac * gc) / det
        c -= (-hac * ga + haa * gc) / det
CHECKS["platt_cal"] = {"a": a, "c": c, "n": len(cal)}
summ = {}
for key in sorted({(r["set"], r["view"]) for r in rows}):
    rr = [r for r in rows if (r["set"], r["view"]) == key]
    ps, ys = [r["p"] for r in rr], [r["y"] for r in rr]
    pc = [1 / (1 + math.exp(-(a * math.log(max(1e-4, min(1 - 1e-4, p)) / (1 - max(1e-4, min(1 - 1e-4, p)))) + c))) for p in ps]
    summ["/".join(key)] = {"n": len(rr), "auc": round(auc(ps, ys), 4), "mean_p": round(sum(ps) / len(ps), 4),
                           "base_rate": round(sum(ys) / len(ys), 4), "brier_raw": round(sum((p - y) ** 2 for p, y in zip(ps, ys)) / len(ps), 4),
                           "brier_platt": round(sum((p - y) ** 2 for p, y in zip(pc, ys)) / len(ps), 4),
                           "mean_mass": round(sum(r["mass"] for r in rr) / len(rr), 3)}
    log("/".join(key), summ["/".join(key)])
CHECKS["summary"] = summ
save_checks()
log("done")
