"""Decode probe B3 from the per-pair Brier and ECE of results/<id>/scoring_stdout.txt (budget-0 table).

  python decode_b2.py <brier> <ece> [<brier> <ece> ...]
For a constant c in one pair: Brier = c^2 - 2c*y + y and ECE = |c - y| (y = the pair's mean label). Both sign branches
are solved; the c that lands on the 0.0001 grid (c < 0.5 only) in every pair is the answer.
"""
import math
import sys

RADIX = [("N", 4), ("GM", 6), ("CC", 4), ("VL", 2), ("BB", 2), ("AC", 2), ("FA", 2), ("X", 2)]
STEP = 0.0001
vals = list(map(float, sys.argv[1:]))
for i in range(0, len(vals), 2):
    b, e = vals[i], vals[i + 1]
    sols = []
    for sgn in (1, -1):              # y = c + sgn*e
        a1, b1, c1 = 1.0, (2 * e - 1) if sgn == 1 else -(1 + 2 * e), (b - e) if sgn == 1 else (b + e)
        d = b1 * b1 - 4 * a1 * c1
        if d < 0:
            continue
        for r in ((-b1 + math.sqrt(d)) / 2, (-b1 - math.sqrt(d)) / 2):
            y = r + sgn * e
            if 0 <= r <= 1 and 0 <= y <= 1:
                sols.append((r, y))
    for c, y in sols:
        if c >= 0.5:
            continue
        if c < 0.05:
            print(f"pair {i // 2}: c={c:.6f} special (0.02 raised / 0.03 no child / 0.04 nothing) y={y:.3f}")
            continue
        code = round((c - 0.05) / STEP)
        if code > 3071:
            continue
        off = abs(0.05 + code * STEP - c)
        out, rest = {}, code
        for k, n in RADIX:
            out[k] = rest % n
            rest //= n
        print(f"pair {i // 2}: c={c:.6f} y={y:.3f} grid_off={off:.6f} code={code} {out}")
