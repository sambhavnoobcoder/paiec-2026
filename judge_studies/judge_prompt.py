"""PAIEC J1 judge: one open LLM, answers read from next-token logits in ONE forward pass (no generation).

  python judge.py <model_id> <payload.json> <out.jsonl> <deadline_epoch>
Pair prompt: AI system + up to 15 items of one hidden benchmark -> a letter A..J (0-10% ... 90-100%) -> expected rate.
Item prompt: AI system + one item -> Yes/No -> P(yes).
"""
import json
import math
import os
import sys
import time

import torch
import transformers
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

MODEL, PAYLOAD, OUT, DEADLINE = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
CACHE = os.environ.get("J1_CACHE", "/tmp/hf")
DEV = os.environ.get("J1_DEVICE", "cuda")
QUANT = os.environ.get("J1_QUANT", "")
NITEMS = int(os.environ.get("J1_ITEMS", "10"))
NITEMS_SET = {"pipe": 30}
BS_PAIR = int(os.environ.get("J1_BS_PAIR", "4"))
BS_ITEM = int(os.environ.get("J1_BS_ITEM", "16"))
P = json.load(open(PAYLOAD))
LETTERS = "ABCDEFGHIJ"
CENTERS = [0.05 + 0.1 * i for i in range(10)]

PAIR = ("You are an expert on AI models and AI benchmarks.\n\nAI system:\n{sysdesc}\n\n"
        "Here are {k} items from ONE benchmark (the benchmark's name is hidden). The AI system was evaluated on this "
        "benchmark with the benchmark's own grading.\n\n{items}\n\n"
        "What fraction of this benchmark's items does this AI system answer correctly? Think about what kind of "
        "benchmark this is, how hard it is, and how strong this AI system is.\nReply with a single letter:\n"
        "A = 0-10%  B = 10-20%  C = 20-30%  D = 30-40%  E = 40-50%\n"
        "F = 50-60%  G = 60-70%  H = 70-80%  I = 80-90%  J = 90-100%")
ITEM = ("You are an expert on AI models and AI benchmarks.\n\nAI system:\n{sysdesc}\n\n"
        "One item from a benchmark (graded by the benchmark's own rules):\n{item}\n\n"
        "Does this AI system answer this item correctly? Reply with Yes or No.")


DIFF = ("You are an expert on AI models and AI benchmarks.\n\nOne item from a benchmark (graded by the benchmark's own rules):\n"
        "{item}\n\nHow hard is this item for a typical current AI system? Reply with one digit:\n"
        "1 = very easy (almost every system answers it correctly)\n2 = easy\n3 = medium\n4 = hard\n"
        "5 = very hard (almost no system answers it correctly)")
COMP = ("You are an expert on AI models and AI benchmarks.\n\nHere are {k} items from ONE benchmark (the benchmark's name "
        "is hidden):\n\n{items}\n\nSystem A:\n{a}\n\nSystem B:\n{b}\n\nWhich system answers MORE of this benchmark's "
        "items correctly? Reply with a single letter: A or B.")
NCOMP = int(os.environ.get("J1_NCOMP", "8"))


def log(*a):
    print(time.strftime("%H:%M:%S"), MODEL, *a, flush=True)


def sysdesc(s):
    names = {"normalized_name": "name", "provider": "provider", "release_date": "release date", "harness": "harness",
             "reasoning_effort": "reasoning effort", "harness_version": "harness version",
             "subject_features_extra": "details"}
    out = []
    for k, lab in names.items():
        v = str(s.get(k) or "").strip()
        if v and v.lower() != "nan":
            out.append(f"- {lab}: {v[:400]}")
    return "\n".join(out) or "- (no details)"


def itemtxt(it):
    f = (it.get("features") or "").strip()
    return (f"[features: {f}]\n" if f else "") + (it.get("text") or "").strip()


t0 = time.time()
path = snapshot_download(MODEL, cache_dir=CACHE, allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja",
                                                                   "tokenizer*", "*.tiktoken"])
log(f"downloaded in {time.time() - t0:.0f} s")
tok = AutoTokenizer.from_pretrained(path)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
proc = None
model = None
for cls in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
    try:
        kw = {"dtype": torch.bfloat16} if DEV != "cpu" else {"dtype": torch.float32}
        if DEV != "cpu":
            kw["device_map"] = DEV
        if QUANT == "4bit":
            kw = {"dtype": torch.float16, "device_map": "auto",
                  "max_memory": {i: "13GiB" for i in range(torch.cuda.device_count())} | {"cpu": "24GiB"},
                  "quantization_config": transformers.BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                      bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)}
        model = getattr(transformers, cls).from_pretrained(path, **kw)
        log("loaded with", cls, f"in {time.time() - t0:.0f} s; GPU mem {(torch.cuda.memory_allocated() / 2**30) if torch.cuda.is_available() else 0:.1f} GiB")
        break
    except Exception as e:
        log("load", cls, "failed:", repr(e)[:300])
if model is None:
    sys.exit(3)
model.eval()


def render(text):
    msgs = [{"role": "user", "content": text}]
    for tmpl in (tok, None):
        try:
            src = tok if tmpl is not None else transformers.AutoProcessor.from_pretrained(path)
            try:
                return src.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
            except Exception:
                return src.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": text}]}],
                                               add_generation_prompt=True, tokenize=False, enable_thinking=False)
        except Exception:
            continue
    return text + "\n"


def ids_for(words):
    ids = set()
    for w in words:
        e = tok.encode(w, add_special_tokens=False)
        if len(e) == 1:
            ids.add(e[0])
    return sorted(ids)


CLS_LET = [ids_for([L, " " + L]) for L in LETTERS]
CLS_YN = [ids_for(["Yes", " Yes", "yes", " yes", "YES"]), ids_for(["No", " No", "no", " no", "NO"])]
CLS_DIG = [ids_for([str(d), " " + str(d)]) for d in range(1, 6)]
CLS_AB = [ids_for(["A", " A"]), ids_for(["B", " B"])]
log("letter ids", [len(x) for x in CLS_LET], "yes/no ids", [len(x) for x in CLS_YN])


NAN = [0]


def score(texts, classes, bs):
    out = []
    i = 0
    while i < len(texts):
        chunk = texts[i:i + bs]
        try:
            enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device if DEV != "cpu" else "cpu")
            with torch.no_grad():
                try:
                    lg = model(**enc, logits_to_keep=1).logits[:, -1, :].float()
                except TypeError:
                    lg = model(**enc).logits[:, -1, :].float()
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs == 1:
                out += [None] * len(chunk)
                i += len(chunk)
                continue
            bs = max(1, bs // 2)
            log("OOM, batch ->", bs)
            continue
        if not torch.isfinite(lg).all():
            NAN[0] += int((~torch.isfinite(lg).all(-1)).sum())
            lg = torch.nan_to_num(lg, nan=0.0, posinf=0.0, neginf=0.0)
        lp = torch.log_softmax(lg, -1)
        for r in range(lp.shape[0]):
            cl = [torch.logsumexp(lp[r, c], 0).item() if c else -1e9 for c in classes]
            m = max(cl)
            ex = [math.exp(x - m) for x in cl]
            z = sum(ex)
            out.append({"probs": [x / z for x in ex], "mass": sum(math.exp(x) for x in cl)})
        i += len(chunk)
        if time.time() > DEADLINE:
            log("deadline reached inside scoring")
            break
    return out


import hashlib
import random
ITEMHASH = {}
rows = []
pair_jobs, item_jobs = [], []
for st in ("dev", "j66", "pipe"):
    for p in P.get(st, []):
        items = p["items"][:15]
        sd = sysdesc(p["system"])
        txt = "\n\n".join(f"[{j + 1}] {itemtxt(it)}" for j, it in enumerate(items))
        pair_jobs.append((st, p["pair"], render(PAIR.format(sysdesc=sd, k=len(items), items=txt))))
        for it in p["items"][:NITEMS_SET.get(st, NITEMS)]:
            item_jobs.append((st, p["pair"], it.get("n"), render(ITEM.format(sysdesc=sd, item=itemtxt(it)))))
            ITEMHASH[(st, p["pair"], it.get("n"))] = hashlib.sha1(itemtxt(it).encode()).hexdigest()[:16]
diff_jobs, seen_items = [], set()
for st in ("dev", "j66", "pipe"):
    for p in P.get(st, []):
        for it in p["items"][:NITEMS_SET.get(st, NITEMS)]:
            h = hashlib.sha1(itemtxt(it).encode()).hexdigest()[:16]
            if h not in seen_items:
                seen_items.add(h)
                diff_jobs.append((st, h, render(DIFF.format(item=itemtxt(it)))))
comp_jobs = []
rng = random.Random(11)
byb = {}
for p in P["dev"]:
    byb.setdefault(p["bench"], []).append(p)
for b, ps in sorted(byb.items()):
    combos = [(i, j) for i in range(len(ps)) for j in range(i + 1, len(ps))]
    rng.shuffle(combos)
    shown = ps[0]["items"][:6]
    items = "\n\n".join(f"[{j + 1}] {itemtxt(it)}" for j, it in enumerate(shown))
    for i, j in combos[:NCOMP]:
        A, Bp = ps[i], ps[j]
        for order, (x, y) in (("ab", (A, Bp)), ("ba", (Bp, A))):
            comp_jobs.append((b, A["pair"], Bp["pair"], order,
                              render(COMP.format(k=len(shown), items=items, a=sysdesc(x["system"]), b=sysdesc(y["system"])))))
log(f"{len(diff_jobs)} difficulty prompts, {len(comp_jobs)} comparison prompts")
log(f"{len(pair_jobs)} pair prompts, {len(item_jobs)} item prompts; example pair prompt tokens "
    f"{len(tok(pair_jobs[0][2], add_special_tokens=False).input_ids)}")
t1 = time.time()
res = score([j[2] for j in pair_jobs], CLS_LET, BS_PAIR)
for (st, pid, _), r in zip(pair_jobs, res):
    if r:
        rows.append({"model": MODEL, "kind": "pair", "set": st, "pair": pid, "probs": r["probs"], "mass": r["mass"],
                     "exp": sum(p * c for p, c in zip(r["probs"], CENTERS))})
log(f"pairs scored in {time.time() - t1:.0f} s")
t1 = time.time()
res = score([j[3] for j in item_jobs], CLS_YN, BS_ITEM)
for (st, pid, n, _), r in zip(item_jobs, res):
    if r:
        rows.append({"model": MODEL, "kind": "item", "set": st, "pair": pid, "n": n, "item": ITEMHASH.get((st, pid, n)),
                     "p_yes": r["probs"][0], "mass": r["mass"]})
log(f"items scored in {time.time() - t1:.0f} s")
t1 = time.time()
res = score([j[2] for j in diff_jobs], CLS_DIG, BS_ITEM)
for (st, h, _), r in zip(diff_jobs, res):
    if r:
        rows.append({"model": MODEL, "kind": "diff", "set": st, "item": h, "probs": r["probs"], "mass": r["mass"],
                     "exp": sum(pr * (d + 1) for d, pr in enumerate(r["probs"]))})
log(f"difficulty scored in {time.time() - t1:.0f} s")
t1 = time.time()
res = score([j[4] for j in comp_jobs], CLS_AB, BS_PAIR)
for (b, pa, pb, order, _), r in zip(comp_jobs, res):
    if r:
        pA = r["probs"][0] if order == "ab" else r["probs"][1]
        rows.append({"model": MODEL, "kind": "comp", "set": "dev", "bench": b, "a": pa, "b": pb, "order": order,
                     "p_a_better": pA, "mass": r["mass"]})
log(f"comparisons scored in {time.time() - t1:.0f} s")
with open(OUT, "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")

# headline on the dev pairs (truth is in the payload for these only)
def pearson(a, b):
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    va = sum((x - ma) ** 2 for x in a) ** 0.5
    vb = sum((y - mb) ** 2 for y in b) ** 0.5
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (va * vb) if va and vb else float("nan")


truth = {p["pair"]: p for p in P["dev"]}
pr = [r for r in rows if r["kind"] == "pair" and r["set"] == "dev"]
if pr:
    a = [r["exp"] for r in pr]
    b = [truth[r["pair"]]["truth_rate"] for r in pr]
    brier = sum((x - y) ** 2 for x, y in zip(a, b)) / len(a)
    log(f"DEV pair r {pearson(a, b):.3f} on {len(a)} pairs; mean pred {sum(a) / len(a):.3f} vs true {sum(b) / len(b):.3f}; "
        f"rate MSE {brier:.4f} (0.5-constant {sum((0.5 - y) ** 2 for y in b) / len(b):.4f}); mean letter mass {sum(r['mass'] for r in pr) / len(pr):.2f}")
ir = [r for r in rows if r["kind"] == "item" and r["set"] == "dev"]
if ir:
    within = []
    by = {}
    for r in ir:
        by.setdefault(r["pair"], []).append((r["p_yes"], truth[r["pair"]]["truth_items"][r["n"] - 1]))
    for v in by.values():
        if len(set(y for _, y in v)) > 1:
            within.append(pearson([x for x, _ in v], [y for _, y in v]))
    within = [w for w in within if w == w]
    log(f"DEV item: pooled r {pearson([r['p_yes'] for r in ir], [truth[r['pair']]['truth_items'][r['n'] - 1] for r in ir]):.3f}; "
        f"mean within-pair r {sum(within) / max(1, len(within)):.3f} over {len(within)} pairs; mean yes/no mass {sum(r['mass'] for r in ir) / len(ir):.2f}")
dr = {r["item"]: r["exp"] for r in rows if r["kind"] == "diff"}
pairs_d = [(dr[r["item"]], truth[r["pair"]]["truth_items"][r["n"] - 1]) for r in ir if r.get("item") in dr] if ir else []
if pairs_d:
    log(f"DEV difficulty: r(difficulty, correct) {pearson([a for a, _ in pairs_d], [b for _, b in pairs_d]):.3f} (negative = right direction)")
cr = [r for r in rows if r["kind"] == "comp"]
if cr:
    agg = {}
    for r in cr:
        agg.setdefault((r["a"], r["b"]), []).append(r["p_a_better"])
    ok = n = 0
    for (a, b), v in agg.items():
        ta, tb = truth[a]["truth_rate"], truth[b]["truth_rate"]
        if abs(ta - tb) < 0.02:
            continue
        n += 1
        ok += (sum(v) / len(v) > 0.5) == (ta > tb)
    log(f"DEV comparisons: right on {ok}/{n} = {ok / max(1, n):.3f} (both orders averaged; near-ties skipped)")
log(f"non-finite logit rows: {NAN[0]}")
log(f"done in {time.time() - t0:.0f} s")
