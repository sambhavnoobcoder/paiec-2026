"""Judge + pooling fusion: the predict() logic we ship, with the judge behind an interface.

predict(input, labeled) for subject S on benchmark B:
  1. pooling evidence: own labels (k, n) and partner labels (ko, no) of other subjects on the same benchmark_id;
  2. judge evidence: calibrated item probabilities q_i = sigmoid(a * logit(judge_i) + c) for every item of the pair the
     judge has seen (cache), and for the target item;
  3. VALIDATOR: from the pair's revealed labels, a MAP logit offset d (Gaussian prior, sd SIG) corrects a judge that is
     systematically high or low for this pair; a reliability weight r in [0, 1] compares how well the judge and plain
     pooling predicted the revealed labels (leave-one-out), so a judge that fails on this benchmark is switched off;
  4. pair prior mean mu0 = blend of the judge's pair rate and the partners' rate (more partner labels -> more partner);
     beta posterior (k + M * mu0) / (n + M);
  5. item term: logit p = logit(pair posterior) + W * (logit q_target - mean logit q_pair), gated to mid-range pairs;
  6. final = r * judge-informed + (1 - r) * pooling-only (the EB baseline), clamped.
The judge object must provide item(subject, item) -> p or None, and pair_items(subject, benchmark_id) -> list of p.
"""
import json
import math

P = {"a": 1.0, "c": 0.0, "M": 4.0, "SIG": 0.8, "W": 0.6, "GATE": 0.15, "CP": 6.0, "R0": 0.9, "RT": 4.0,
     "SP": 2.0, "MEB": 1.4, "LO": 0.005, "HI": 0.995}
JUDGE = None


def _lg(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def _sg(x):
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


def _key(s):
    return json.dumps(s, sort_keys=True, default=str)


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


def predict(input, labeled):
    subj, item = input
    b = item.get("benchmark_id")
    sk = _key(subj)
    own, k, n, ko, no = [], 0, 0, 0, 0
    for (s, it), y in labeled or []:
        if it.get("benchmark_id") != b:
            continue
        if _key(s) == sk:
            own.append((it, int(y)))
            k += int(y)
            n += 1
        else:
            ko += int(y)
            no += 1
    mu_p = (ko + P["SP"] * 0.5) / (no + P["SP"])
    eb = (k + P["MEB"] * mu_p) / (n + P["MEB"]) if n else (mu_p if no else 0.5)
    jt = JUDGE.item(subj, item) if JUDGE else None
    if jt is None:
        return min(max(eb, P["LO"]), P["HI"])
    qt = _cal(jt)
    ck = (_fp(labeled), sk, b)
    hit = _CACHE.get(ck)
    if hit is not None:
        post, mlq, d, r = hit
        return _final(post, mlq, d, r, qt, eb)
    qp = [_cal(x) for x in (JUDGE.pair_items(subj, b) or [jt])]
    qo = [_cal(JUDGE.item(subj, it)) for it, _ in own if JUDGE.item(subj, it) is not None]
    yo = [y for it, y in own if JUDGE.item(subj, it) is not None]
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
    if len(_CACHE) > 5000:
        _CACHE.clear()
    _CACHE[ck] = (post, mlq, d, r)
    return _final(post, mlq, d, r, qt, eb)


def _final(post, mlq, d, r, qt, eb):
    lp = _lg(post)
    if P["GATE"] < post < 1 - P["GATE"]:
        lp += P["W"] * (_lg(qt) - mlq)
    out = r * _sg(lp) + (1 - r) * eb
    return min(max(out, P["LO"]), P["HI"])


_CACHE = {}


def _fp(labeled):
    n = len(labeled or [])
    if not n:
        return (0,)
    return (n, sum(int(y) for _, y in labeled), _key(labeled[0][0]), _key(labeled[-1][0]), labeled[n // 2][0][1].get("item_content", "")[:40])
