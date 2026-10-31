"""PAIEC submission: run-level EB pooling + Claude Opus item judge over the Anthropic Messages API, fused by the
pre-registered rule C1 (x_opus3/fusion.py, frozen defaults + Platt a, c). Never worse than the EB when the API is
missing, slow or broken: every judge path falls back to the pooling prediction, never raises, never hangs.

predict(input, labeled) for subject S on benchmark B (a "pair"):
  1. pooling (always computed; the fallback): run-level empirical-Bayes cross-pair Beta posterior, identical to
     /srv/swarm/baseline_eb/model.py. With no key, or the judge switched off, every prediction is this one.
  2. judge: Opus sees a pair's items TOGETHER, as in the pre-registration (up to 30 per request, view features[:200] /
     text[:400], no labels). The platform shows one item per call, in up to 16 worker processes at once, so items are
     recorded as they arrive and judged in batches (v3 scheduler, hosted run 1023571 showed v2's in-process waiting
     left budget 0 at the pooling prediction): a worker whose target (or a revealed item of its pair) is neither
     judged nor in a request claims the pair, gathers the items its sibling workers record for gather_min s (up to
     gather_max s while fewer than `first` items are known and nothing is judged), and sends them, judged items filling
     the rest of the 30 as context, as in v2. Every worker whose target is in a request, in any process, waits for
     it; no prediction waits longer than call_wait s after it starts.
  3. fusion: fusion.py C1 (judge pair level + offset validator + LOO reliability + gated item term + EB mix). A target
     not judged yet gets the pair level only (no item term); a pair with no judgment gets the pooling prediction.
Shared state (judge_state/ next to this file, else the temp dir; every worker process and budget reads it):
  seen.jsonl items per pair; judged.jsonl judgments; calls.jsonl one line per request (call and cost caps);
  claim.<pair> one worker forming a request for the pair; fl.<pair>.<id> one file per request in flight (pid + new
  items; dead pid or stale = gone); pause_until (rate limit backoff); stopped (key refused: no new requests).
The key is read from anthropic_api_key.txt next to this file (private zip copy only); it is never logged or echoed.
"""
import fcntl
import glob
import hashlib
import itertools
import json
import math
import os
import sys
import tempfile
import threading
import time
import types
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SMOKE_ENV = "PREDICTIVE_EVAL_LOCAL_SMOKE_TEST"
T_IMPORT = time.time()

# ---------------------------------------------------------------- parameters: loaded ONCE, read-only afterwards
_DEFAULTS = {"a": 0.854, "c": 0.039, "M": 4.0, "W": 0.6, "SIG": 0.8, "R0": 0.9, "RT": 4.0, "GATE": 0.15, "CP": 6.0,
             "SP": 2.0, "MEB": 1.4, "LO": 0.005, "HI": 0.995, "M0": 0.5}
_JDEFAULTS = {"model": "claude-opus-5-5", "effort": "medium", "base_url": "https://api.anthropic.com",
              "anthropic_version": "2026-10-21", "fallbacks": "default", "fallback_beta": "server-side-fallback-2026-07-01",
              "key_file": "anthropic_api_key.txt", "batch": 30, "first": 4, "max_tokens": 16000, "call_wait": 25.0,
              "socket_timeout": 120.0, "max_calls": 600, "max_usd": 30.0, "usd_in": 4.0, "usd_out": 20.0,
              "stale_s": 150.0, "global_s": 23400.0, "max_pause": 60.0, "max_fail": 8,
              "gather_min": 1.0, "gather_max": 3.0, "poll": 0.2, "claim_stale": 10.0}


def _read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return {}


def _load(defaults, path):
    d = dict(defaults)
    for k, v in _read_json(path).items():
        if k in defaults:
            try:
                d[k] = type(defaults[k])(v)
            except (TypeError, ValueError):
                pass
    return d


P = types.MappingProxyType(_load(_DEFAULTS, os.path.join(HERE, "params.json")))
_jc = _load(_JDEFAULTS, os.path.join(HERE, "judge.json"))
for _env, _name in (("PAIEC_API_BASE", "base_url"), ("PAIEC_CALL_WAIT", "call_wait"), ("PAIEC_EFFORT", "effort"),
                    ("PAIEC_MAX_CALLS", "max_calls"), ("PAIEC_FALLBACKS", "fallbacks")):
    if os.environ.get(_env) is not None:
        try:
            _jc[_name] = type(_JDEFAULTS[_name])(os.environ[_env])
        except ValueError:
            pass
try:                                                     # tests only: run every timing constant faster (default 1)
    _ts = float(os.environ.get("PAIEC_TIME_SCALE") or 1.0)
except ValueError:
    _ts = 1.0
if _ts != 1.0 and 0.0 < _ts < 1.0:
    for _name in ("call_wait", "gather_min", "gather_max", "poll", "claim_stale", "stale_s"):
        _jc[_name] *= _ts
JC = types.MappingProxyType(_jc)

# ---------------------------------------------------------------- pooling: /srv/swarm/baseline_eb/model.py
SD = 1.0
LO, HI, NG = 0.1, 20.0, 40
GRID = [math.exp(math.log(LO) + i * (math.log(HI) - math.log(LO)) / (NG - 1)) for i in range(NG)]
LOGPRIOR = [-0.5 * ((math.log(m) - math.log(P["MEB"])) / SD) ** 2 for m in GRID]
_lgam = math.lgamma
_EB = {}


def _key(x):
    return json.dumps(x, sort_keys=True, default=str)


def _fingerprint(labeled):
    n = len(labeled)
    s = 0
    for _, y in labeled:
        s += int(y)
    return (n, s, _key(labeled[0][0]), _key(labeled[n // 2][0]), _key(labeled[-1][0]), int(labeled[n // 2][1]))


def _build(labeled):
    sp = P["SP"]
    allp, own = {}, {}
    for (subj, item), y in labeled:
        pk = (_key(subj), item.get("benchmark_id"))
        c = allp.setdefault(pk, [0, 0])
        c[0] += int(y)
        c[1] += 1
        own.setdefault(pk, []).append((subj, item, int(y)))
    tot = {}
    for (sk, b), (k, n) in allp.items():
        t = tot.setdefault(b, [0, 0])
        t[0] += k
        t[1] += n
    mus = {}
    for (sk, b), (k, n) in allp.items():
        ko, no = tot[b][0] - k, tot[b][1] - n
        mus[(sk, b)] = (ko + sp * P["M0"]) / (no + sp)
    ll = [0.0] * NG
    for pk, (k, n) in allp.items():
        if n < 2:
            continue
        mu = mus[pk]
        for g, m in enumerate(GRID):
            a = mu * m
            b = (1.0 - mu) * m
            ll[g] += (_lgam(k + a) + _lgam(n - k + b) - _lgam(n + a + b)) - (_lgam(a) + _lgam(b) - _lgam(a + b))
    best, bg = None, 0
    for g in range(NG):
        v = ll[g] + LOGPRIOR[g]
        if best is None or v > best:
            best, bg = v, g
    return {"allp": allp, "mus": mus, "M": GRID[bg], "own": own, "tot": tot}


def _index(labeled):
    if not labeled:
        return None
    fp = _fingerprint(labeled)
    ent = _EB.get(fp)
    if ent is None:
        if len(_EB) > 8:
            _EB.clear()
        ent = _build(labeled)
        ent["fp"] = fp
        _EB[fp] = ent
    return ent


def _pool(ent, pk):
    if ent is None:
        return P["M0"]
    own = ent["allp"].get(pk)
    if not own:
        return P["M0"]
    k, n = own
    m = ent["M"]
    p = (k + m * ent["mus"][pk]) / (n + m)
    return float(min(P["HI"], max(P["LO"], p)))



# ---------------------------------------------------------------- fusion: /root/paiec/x_opus3/fusion.py (C1)
def _lg(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def _sg(x):
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


def _cal(p):
    return _sg(P["a"] * _lg(p) + P["c"])


def _offset(qs, ys, sig):
    """MAP d for y ~ Bernoulli(sigmoid(logit q + d)), d ~ N(0, sig^2); a few Newton steps."""
    d = 0.0
    for _ in range(8):
        g, h = -d / sig ** 2, -1.0 / sig ** 2
        for q, y in zip(qs, ys):
            p = _sg(_lg(q) + d)
            g += y - p
            h -= p * (1 - p)
        d -= g / h
    return d


_FC = {}


def _fuse(jt, pair, oj, k, n, ko, no, ck):
    """fusion.predict on explicit inputs. jt: raw judgment of the target (None = not judged yet: pair level only);
    pair: raw judgments of every judged item of the pair; oj: [(raw judgment, label)] of the pair's revealed items;
    k, n: the pair's revealed correct / total; ko, no: the same for the benchmark's other pairs in the run."""
    mu_p = (ko + P["SP"] * P["M0"]) / (no + P["SP"])
    eb = (k + P["MEB"] * mu_p) / (n + P["MEB"]) if n else (mu_p if no else P["M0"])
    hit = _FC.get(ck)
    if hit is None:
        qp = [_cal(x) for x in pair]
        qo = [_cal(q) for q, _ in oj]
        yo = [y for _, y in oj]
        d = _offset(qo, yo, P["SIG"]) if qo else 0.0
        mlq = sum(_lg(q) for q in qp) / len(qp)
        mu_j = _sg(mlq + d)
        wp = no / (no + P["CP"])                                  # partners count more as their labels accumulate
        mu0 = _sg((1 - wp) * _lg(mu_j) + wp * _lg(mu_p)) if no else mu_j
        post = (k + P["M"] * mu0) / (n + P["M"])
        # reliability: leave-one-out log-likelihood of the revealed labels, judge-informed vs pooling-only
        r = P["R0"]
        if len(yo) >= 2:
            llj = lle = 0.0
            for i, (q, y) in enumerate(zip(qo, yo)):
                rest_q, rest_y = qo[:i] + qo[i + 1:], yo[:i] + yo[i + 1:]
                di = _offset(rest_q, rest_y, P["SIG"])
                kj = sum(rest_y)
                pj_i = (kj + P["M"] * _sg(_lg(q) + di)) / (len(rest_y) + P["M"])
                pe_i = (kj + P["MEB"] * mu_p) / (len(rest_y) + P["MEB"])
                for pp, acc in ((pj_i, "j"), (pe_i, "e")):
                    pp = min(max(pp, 1e-3), 1 - 1e-3)
                    v = math.log(pp if y else 1 - pp)
                    if acc == "j":
                        llj += v
                    else:
                        lle += v
            z = max(-30.0, min(30.0, (llj - lle) * P["RT"] / len(yo)))
            r = P["R0"] * _sg(z) / (_sg(z) * P["R0"] + (1 - _sg(z)) * (1 - P["R0"])) if 0 < P["R0"] < 1 else P["R0"]
        if len(_FC) > 5000:
            _FC.clear()
        hit = _FC[ck] = (post, mlq, d, r)
    post, mlq, d, r = hit
    qt = _cal(jt) if jt is not None else _sg(mlq)
    return _final(post, mlq, d, r, qt, eb)


def _final(post, mlq, d, r, qt, eb):
    lp = _lg(post)
    if P["GATE"] < post < 1 - P["GATE"]:
        lp += P["W"] * (_lg(qt) - mlq)
    out = r * _sg(lp) + (1 - r) * eb
    return min(max(out, P["LO"]), P["HI"])


# ---------------------------------------------------------------- the request: the pre-registered elicitation, one pair
SYSTEM = """You are an expert on AI models and AI benchmarks, producing blinded judgments for a research study.

The user message is one JSON entry: "system" (an AI system: name, provider, release date, harness, details) and "items": \
one or more items sampled from ONE benchmark this system was evaluated on (the benchmark's name is hidden; items are \
graded by the benchmark's own rules; texts may be truncated).

Give:
- "rate": your estimate (0-1) of the fraction of this benchmark's items that this system answers correctly.
- for each item n: "p_correct" (0-1), the probability that THIS system answers THIS item correctly, and "difficulty" \
(integer 1-5) for a typical current AI system (1 = almost every system gets it right, 5 = almost none do).
Reason about what kind of benchmark it is (task type, answer format, grading strictness), how strong this system is \
(family, size, release date, reasoning settings, harness), and what makes each item harder or easier than the \
benchmark's typical item. Be calibrated: use the full range, but avoid exact 0 or 1 unless you are certain.

Use only your own knowledge. Reply with only the JSON object: \
{"rate": 0.xx, "items": [{"n": 1, "p_correct": 0.xx, "difficulty": 3}, ... one per item]}"""

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["rate", "items"],
          "properties": {"rate": {"type": "number"},
                         "items": {"type": "array", "items": {
                             "type": "object", "additionalProperties": False, "required": ["n", "p_correct", "difficulty"],
                             "properties": {"n": {"type": "integer"}, "p_correct": {"type": "number"},
                                            "difficulty": {"type": "integer"}}}}}}


def _sysview(subj):
    out = {}
    for k, v in (subj or {}).items():
        if isinstance(v, float) and not math.isfinite(v):
            continue
        if v:
            out[k] = v
    return out


def _itemview(item):
    return {"features": str(item.get("item_features") or "")[:200], "text": str(item.get("item_content") or "")[:400]}


def request_body(subj, views, fallbacks):
    """The Messages API body for one pair: views = item views in request order (n = 1..)."""
    entry = {"system": _sysview(subj), "items": [dict({"n": i + 1}, **v) for i, v in enumerate(views)]}
    body = {"model": JC["model"], "max_tokens": int(JC["max_tokens"]), "system": SYSTEM,
            "messages": [{"role": "user", "content": json.dumps(entry, ensure_ascii=False, default=str)}],
            "output_config": {"effort": JC["effort"], "format": {"type": "json_schema", "schema": SCHEMA}}}
    if fallbacks:
        body["fallbacks"] = JC["fallbacks"]
    return body


def parse_reply(reply, n):
    """{n: p_correct} for n in 1..n from a Messages API reply (dict); raises ValueError when unusable."""
    if reply.get("stop_reason") == "refusal":
        raise ValueError("refusal")
    text = "".join(b.get("text", "") for b in reply.get("content") or [] if isinstance(b, dict) and b.get("type") == "text")
    try:
        obj = json.loads(text)
    except ValueError:
        i, j = text.find("{"), text.rfind("}")
        if i < 0 or j <= i:
            raise ValueError("no json") from None
        obj = json.loads(text[i:j + 1])
    out = {}
    for it in obj.get("items") or []:
        try:
            m, p = int(it["n"]), float(it["p_correct"])
        except (KeyError, TypeError, ValueError):
            continue
        if 1 <= m <= n and math.isfinite(p) and 0.0 <= p <= 1.0:
            out[m] = p
    if not out:
        raise ValueError("no items")
    return out


# ---------------------------------------------------------------- shared state
def _h(s):
    return hashlib.sha1(s.encode("utf-8", "replace")).hexdigest()[:20]


def _state_dir():
    for d in (os.environ.get("PAIEC_STATE_DIR"), os.path.join(HERE, "judge_state"),
              os.path.join(tempfile.gettempdir(), "paiec_judge_" + _h(HERE))):
        if not d:
            continue
        try:
            os.makedirs(d, exist_ok=True)
            probe = os.path.join(d, f".w{os.getpid()}")
            with open(probe, "w") as f:
                f.write("1")
            os.remove(probe)
            return d
        except OSError:
            continue
    return None


def _log(msg):
    print(f"[judge] {msg}", file=sys.stderr, flush=True)


def _append(path, rows):
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
            f.flush()
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


class _Tail:
    """Reads the complete lines appended to a JSONL file since the last read."""

    def __init__(self, path):
        self.path, self.pos, self.buf = path, 0, b""

    def new(self):
        try:
            with open(self.path, "rb") as f:
                f.seek(self.pos)
                data = f.read()
        except OSError:
            return []
        self.pos += len(data)
        data = self.buf + data
        lines = data.split(b"\n")
        self.buf = lines.pop()
        out = []
        for line in lines:
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
        return out


class APIFailure(Exception):
    def __init__(self, kind, status=None, retry_after=None):
        super().__init__(kind + (f" HTTP {status}" if status else ""))
        self.kind, self.status, self.retry_after = kind, status, retry_after


def _post(key, body):
    """One Messages API request (standard library; urllib uses the platform's proxy settings). Returns the reply."""
    headers = {"x-api-key": key, "anthropic-version": JC["anthropic_version"], "content-type": "application/json"}
    if "fallbacks" in body:
        headers["anthropic-beta"] = JC["fallback_beta"]
    req = urllib.request.Request(JC["base_url"].rstrip("/") + "/v1/messages", method="POST", headers=headers,
                                 data=json.dumps(body, ensure_ascii=False).encode("utf-8"))
    try:
        with urllib.request.urlopen(req, timeout=JC["socket_timeout"]) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        ra = None
        try:
            ra = float(e.headers.get("retry-after") or "")
        except (TypeError, ValueError):
            pass
        code = e.code
        kind = ("busy" if code in (429, 529) else "refused" if code in (401, 402, 403) else
                "bad_request" if code == 400 else "transient" if code >= 500 or code == 408 else "unratable")
        raise APIFailure(kind, code, ra) from None
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise APIFailure("transport", None) from None


class _Judge:
    def __init__(self):
        self.on, self.why = False, ""
        self.lock = threading.RLock()
        self.seen, self.judged, self.pairs = {}, {}, {}
        self.ids = itertools.count(1)
        self.ifail, self.pfail = {}, {}                  # failed answers per item / unusable replies per pair
        self.fallbacks = bool(JC["fallbacks"])
        self.fails = 0
        if os.environ.get(SMOKE_ENV):
            self.why = "smoke test"
            return
        try:
            with open(os.path.join(HERE, JC["key_file"])) as f:
                self.key = f.read().strip()
        except OSError:
            self.key = ""
        if not self.key or self.key.startswith("PLACEHOLDER"):
            self.why = "no key"
            return
        self.dir = _state_dir()
        if not self.dir:
            self.why = "no writable state dir"
            return
        self.f_seen, self.f_judged, self.f_calls = (os.path.join(self.dir, n) for n in ("seen.jsonl", "judged.jsonl", "calls.jsonl"))
        self.t_seen, self.t_judged = _Tail(self.f_seen), _Tail(self.f_judged)
        start = os.path.join(self.dir, "started")
        try:
            fd = os.open(start, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(time.time()).encode())
            os.close(fd)
        except FileExistsError:
            pass
        try:
            self.t0 = float(open(start).read().strip() or T_IMPORT)
        except (OSError, ValueError):
            self.t0 = T_IMPORT
        self.on = True

    # -- state
    def refresh(self):
        for r in self.t_seen.new():
            self.seen.setdefault(r["pk"], {}).setdefault(r["ik"], (r["v"], r.get("s")))
        for r in self.t_judged.new():
            if "p" in r:
                self.judged[(r["pk"], r["ik"])] = r["p"]
                self.pairs.setdefault(r["pk"], set()).add(r["ik"])
            elif "ik" in r:
                self.ifail[(r["pk"], r["ik"])] = self.ifail.get((r["pk"], r["ik"]), 0) + 1
            else:
                self.pfail[r["pk"]] = self.pfail.get(r["pk"], 0) + 1

    def note(self, pk, subj, items):
        """Record items of a pair as seen (once per item per process)."""
        rows = []
        known = self.seen.setdefault(pk, {})
        sv = _sysview(subj)
        for ik, item in items:
            if ik not in known:
                v = _itemview(item)
                known[ik] = (v, sv)
                rows.append({"pk": pk, "ik": ik, "v": v, "s": sv})
        if rows:
            _append(self.f_seen, rows)

    def flag(self, name):
        return os.path.exists(os.path.join(self.dir, name))

    def blocked(self):
        if self.flag("stopped") or time.time() - self.t0 > JC["global_s"]:
            return True
        try:
            if time.time() < float(open(os.path.join(self.dir, "pause_until")).read().strip()):
                return True
        except (OSError, ValueError):
            pass
        try:
            with open(self.f_calls) as f:
                rows = [json.loads(line) for line in f if line.strip()]
        except (OSError, ValueError):
            rows = []
        usd = sum(r.get("usd", 0.0) for r in rows)
        return len(rows) >= JC["max_calls"] or usd >= JC["max_usd"]

    # -- requests (v3: requests and waiting shared across worker processes through the state dir)
    @staticmethod
    def _alive(pid):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except OSError:                                  # exists, owned by someone else
            return True
        return True

    def flights_of(self, pk):
        """New items of the pair's requests in flight, in any process. A request whose worker has died (workers are
        recreated at every budget) or older than stale_s is gone: its file is removed and its items can be asked again."""
        out = set()
        now = time.time()
        for f in glob.glob(os.path.join(self.dir, "fl." + _h(pk) + ".*")):
            try:
                with open(f) as fh:
                    r = json.load(fh)
                if now - float(r["t"]) > JC["stale_s"] or not self._alive(int(r["pid"])):
                    os.remove(f)
                    continue
                out.update(r["items"])
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return out

    def _claim(self, pk):
        """The pair's claim file (one worker forms a request at a time), or None when another live worker holds it."""
        f = os.path.join(self.dir, "claim." + _h(pk))
        try:
            fd = os.open(f, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                with open(f) as fh:
                    pid = int(fh.read().strip() or 0)
                if time.time() - os.path.getmtime(f) > JC["claim_stale"] or (pid and not self._alive(pid)):
                    os.remove(f)
            except (OSError, ValueError):
                pass
            return None
        except OSError:
            return None
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        return f

    def _flight(self, pk, items):
        name = f"fl.{_h(pk)}.{os.getpid()}.{next(self.ids)}"
        tmp = os.path.join(self.dir, ".tmp." + name)
        try:
            with open(tmp, "w") as f:
                json.dump({"pid": os.getpid(), "t": time.time(), "items": items}, f)
            os.replace(tmp, os.path.join(self.dir, name))
        except OSError:
            return None
        return os.path.join(self.dir, name)

    def lead(self, pk, subj, tik, revealed):
        """Claim the pair, gather the items sibling workers record, and send one request for the items neither judged
        nor in flight (revealed first, then the target), judged items filling the rest of the batch as context.
        Returns True when a request was sent."""
        if self.pfail.get(pk, 0) >= 2 or self.blocked():
            return False
        cf = self._claim(pk)
        if cf is None:
            return False
        try:
            t0 = time.time()
            while True:
                with self.lock:
                    self.refresh()
                infl = self.flights_of(pk)
                known = self.seen.get(pk, {})
                judged = self.pairs.get(pk, set())
                todo = [ik for ik in known if ik not in judged and ik not in infl and self.ifail.get((pk, ik), 0) < 2]
                if not todo:
                    return False
                el = time.time() - t0
                enough = len(todo) >= JC["first"] or bool(judged) or any(ik in revealed for ik in todo)
                if (el >= JC["gather_min"] and enough) or el >= JC["gather_max"]:
                    break
                time.sleep(JC["poll"])
            order = ([ik for ik in todo if ik in revealed] + [ik for ik in todo if ik == tik and ik not in revealed]
                     + [ik for ik in todo if ik != tik and ik not in revealed])
            new = order[:JC["batch"]]
            batch = new + [ik for ik in known if ik in judged][:JC["batch"] - len(new)]
            views = [known[ik][0] for ik in batch]
            fl = self._flight(pk, new)
            if fl is None:
                return False
            threading.Thread(target=self._run, args=(pk, subj, batch, views, fl), daemon=True).start()
            return True
        finally:
            try:
                os.remove(cf)
            except OSError:
                pass

    def settle(self, pk, subj, tik, revealed, deadline):
        """Wait, to the deadline, until the target and the pair's revealed items are judged or cannot be; start a
        request when one of them is neither judged nor in flight."""
        while True:
            with self.lock:
                self.refresh()
            judged = self.pairs.get(pk, set())
            need = [ik for ik in [tik] + sorted(revealed) if ik not in judged and self.ifail.get((pk, ik), 0) < 2]
            if not need or self.pfail.get(pk, 0) >= 2 or time.time() >= deadline:
                return
            infl = self.flights_of(pk)
            if not all(ik in infl for ik in need) and not self.lead(pk, subj, tik, revealed):
                if not any(ik in infl for ik in need) and (self.blocked() or self.pfail.get(pk, 0) >= 2):
                    return                               # nothing coming and no request allowed: waiting cannot help
            time.sleep(max(0.0, min(JC["poll"], deadline - time.time())))

    def _run(self, pk, subj, batch, views, fl):
        try:
            for attempt in range(2):
                try:
                    reply = _post(self.key, request_body(subj, views, self.fallbacks))
                    u = reply.get("usage") or {}
                    usd = (u.get("input_tokens", 0) + u.get("cache_creation_input_tokens", 0)) * JC["usd_in"] / 1e6 \
                        + u.get("cache_read_input_tokens", 0) * JC["usd_in"] * 0.05 / 1e6 + u.get("output_tokens", 0) * JC["usd_out"] / 1e6
                    _append(self.f_calls, [{"t": time.time(), "n": len(batch), "usd": usd, "stop": reply.get("stop_reason")}])
                    got = parse_reply(reply, len(batch))
                    _append(self.f_judged, [{"pk": pk, "ik": batch[m - 1], "p": p} for m, p in got.items()]
                            + [{"pk": pk, "ik": ik, "fail": "missing"} for m, ik in enumerate(batch, 1) if m not in got])
                    self.fails = 0
                    return
                except ValueError as e:
                    _log(f"unusable reply ({e}); pooling for these items")
                    _append(self.f_judged, [{"pk": pk, "ik": ik, "fail": str(e)} for ik in batch] + [{"pk": pk, "pair_fail": str(e)}])
                    return
                except APIFailure as e:
                    _log(f"request failed: {e}")
                    if e.kind == "refused":
                        open(os.path.join(self.dir, "stopped"), "w").close()
                        return
                    if e.kind == "bad_request" and self.fallbacks:
                        self.fallbacks = False                    # retry once without the fallback parameter
                        continue
                    if e.kind == "busy":
                        pause = min(JC["max_pause"], e.retry_after or 10.0)
                        with open(os.path.join(self.dir, "pause_until"), "w") as f:
                            f.write(str(time.time() + pause))
                        return
                    if e.kind in ("transient", "transport"):
                        self.fails += 1
                        if self.fails >= JC["max_fail"]:
                            open(os.path.join(self.dir, "stopped"), "w").close()
                            return
                        time.sleep(2.0)
                        continue
                    return
        finally:
            try:
                os.remove(fl)
            except OSError:
                pass


JUDGE = _Judge()
_log(("on: " + JC["model"] + ", effort " + JC["effort"]) if JUDGE.on else ("off (" + JUDGE.why + "): pooling only"))


def _ik(item):
    return _h(_key(item))


def predict(input, labeled):
    """P(correct) for input = [subject, item] given the revealed labels of the run."""
    deadline = time.time() + JC["call_wait"]
    subj, item = input[0], input[1]
    sk, b = _key(subj), item.get("benchmark_id")
    pk_eb = (sk, b)
    try:
        ent = _index(labeled or [])
    except Exception:  # noqa: BLE001
        ent = None
    eb_pool = _pool(ent, pk_eb)
    if not JUDGE.on:
        return eb_pool
    try:
        pk = _h(sk) + "|" + str(b)
        own = [(it, y) for _, it, y in ent["own"].get(pk_eb, ())] if ent is not None else []
        tik = _ik(item)
        own_k = [(_ik(it), it, y) for it, y in own]
        with JUDGE.lock:
            JUDGE.refresh()
            JUDGE.note(pk, subj, [(tik, item)] + [(k_, it) for k_, it, _ in own_k])
        JUDGE.settle(pk, subj, tik, {k_ for k_, _, _ in own_k}, deadline)
        with JUDGE.lock:
            JUDGE.refresh()
        pair = [JUDGE.judged[(pk, ik)] for ik in JUDGE.pairs.get(pk, ())]
        if not pair:
            return eb_pool
        jt = JUDGE.judged.get((pk, tik))
        oj = [(JUDGE.judged[(pk, k_)], y) for k_, _, y in own_k if (pk, k_) in JUDGE.judged]
        if ent is not None:
            k, n = ent["allp"].get(pk_eb, (0, 0))
            tk, tn = ent["tot"].get(b, (0, 0))
        else:
            k = n = tk = tn = 0
        ck = (ent["fp"] if ent is not None else (0,), pk, len(pair), len(oj), sum(pair))
        return _fuse(jt, pair, oj, k, n, tk - k, tn - n, ck)
    except Exception as e:  # noqa: BLE001
        _log(f"judge path failed ({type(e).__name__}); pooling")
        return eb_pool
