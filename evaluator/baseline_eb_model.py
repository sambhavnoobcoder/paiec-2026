"""Run-level empirical-Bayes cross-pair Beta posterior (standard library only, stateless apart from a tiny cache).

For the target pair (subject S, benchmark B) with k successes in n own labels:
  mu = (k_o + 2*0.5) / (n_o + 2), where k_o, n_o are the labels of OTHER subjects on the same benchmark_id.
  prediction = (k + M*mu) / (n + M), clamped to [0.005, 0.995]; 0.5 when the pair has no label.
The prior concentration M is chosen once per `labeled` snapshot by maximising the run-wide beta-binomial marginal
likelihood of ALL (subject, benchmark) pairs present in `labeled` (each with its own cross-pair mu) over a
40-point log grid 0.1..20, plus a log-normal hyperprior on M (median 1.4, sd 1.0 in log space).
With few or uninformative labels the likelihood is flat and M falls back to the hyperprior median (grid point ~1.4).
"""
import json
import math

M0 = 1.4
SD = 1.0
SP = 2.0
LO, HI, NG = 0.1, 20.0, 40
GRID = [math.exp(math.log(LO) + i * (math.log(HI) - math.log(LO)) / (NG - 1)) for i in range(NG)]
LOGPRIOR = [-0.5 * ((math.log(m) - math.log(M0)) / SD) ** 2 for m in GRID]
LO_B, HI_B = 0.005, 0.995
_lg = math.lgamma
_cache = {}


def _key(x):
    return json.dumps(x, sort_keys=True, default=str)


def _fingerprint(labeled):
    n = len(labeled)
    s = 0
    for _, y in labeled:
        s += int(y)
    return (n, s, _key(labeled[0][0]), _key(labeled[n // 2][0]), _key(labeled[-1][0]), int(labeled[n // 2][1]))


def _build(labeled):
    allp = {}
    for (subj, item), y in labeled:
        c = allp.setdefault((_key(subj), item.get("benchmark_id")), [0, 0])
        c[0] += int(y)
        c[1] += 1
    tot = {}
    for (sk, b), (k, n) in allp.items():
        t = tot.setdefault(b, [0, 0])
        t[0] += k
        t[1] += n
    mus = {}
    for (sk, b), (k, n) in allp.items():
        ko, no = tot[b][0] - k, tot[b][1] - n
        mus[(sk, b)] = (ko + SP * 0.5) / (no + SP)
    # marginal likelihood over the grid (pairs with n==1 carry no information about M)
    ll = [0.0] * NG
    for pk, (k, n) in allp.items():
        if n < 2:
            continue
        mu = mus[pk]
        for g, m in enumerate(GRID):
            a = mu * m
            b = (1.0 - mu) * m
            ll[g] += (_lg(k + a) + _lg(n - k + b) - _lg(n + a + b)) - (_lg(a) + _lg(b) - _lg(a + b))
    best, bg = None, 0
    for g in range(NG):
        v = ll[g] + LOGPRIOR[g]
        if best is None or v > best:
            best, bg = v, g
    return allp, mus, GRID[bg]


def predict(input: list[dict], labeled: list | None = None) -> float:
    subject, item = input
    if not labeled:
        return 0.5
    fp = _fingerprint(labeled)
    ent = _cache.get(fp)
    if ent is None:
        if len(_cache) > 8:
            _cache.clear()
        ent = _cache[fp] = _build(labeled)
    allp, mus, M = ent
    pk = (_key(subject), item.get("benchmark_id"))
    own = allp.get(pk)
    if not own:
        return 0.5
    k, n = own
    p = (k + M * mus[pk]) / (n + M)
    return float(min(HI_B, max(LO_B, p)))
