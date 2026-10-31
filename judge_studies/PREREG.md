# Pre-registered confirmation (written 2026-10-23T14:31:39Z, before any round-2 or lock answers exist)
Configs (fusion.py), frozen from round 1 (x_opus3, 120 dev pairs):
  C1 "full default": a, c fitted on Opus TRAINING answers; M=4, W=0.6, SIG=0.8, R0=0.9, RT=4, GATE=0.15, CP=6.
  C2 "M=2": as C1 with M=2 (best ext in round 1: nat +31.7, ext +22.2).
Test sets: round 2 = 120 NEW dev pairs (x_opus4, zero overlap with round 1); lock = 100 pairs of the 24 LOCK benchmarks (x_opus5).
Success: for C2, gain over the final EB > 0 with 95% CI above 0 on BOTH nat and ext, on round 2 AND on lock.
No parameter is changed after seeing these answers; any later tuning is labelled exploratory.

## Addendum A (2026-10-23T14:39:31Z), written before any round-2 or lock result was computed
Bug found: in round 1 (x_opus3/sim_pipe.py) each ablation variant was built as {**fusion.P, **prm} AFTER the previous
variant had mutated fusion.P, so every row after "no validator" inherited SIG=1e-3, R0=1.0 (and later W, M) from the rows
above. The logged "M=2: nat +31.7, ext +22.2" was really "no validator + W=1.0 + M=2". Re-running C2 exactly as defined
above on round 1 gives nat +24.1 [+22.2,+25.9], ext +20.8 [+18.9,+22.9]; C1 reproduces exactly (+27.9 / +21.4).
Amendment (configs fixed now, still before seeing round-2/lock results):
  PRIMARY = C1 (full default). Success: C1 gain > 0 with 95% CI above 0 on BOTH nat and ext, on round 2 AND lock.
  Secondary, reported in full: C2 (as defined above) and C3 = "the config that produced +31.7/+22.2": SIG=1e-3, R0=1.0,
  W=1.0, M=2 (judge offset off, reliability off, strong item term).
Every variant is now built from the frozen defaults ({**P0, **prm}), never from a mutated P.

## Results (2026-10-23T15:04:04Z), sim_conf.py, no change after seeing answers
Gains vs final EB, 1/1000 ALC, 200 runs per pool, run-level bootstrap 95% CI (too narrow: runs reuse the same pairs).
round 2 (120 pairs, 24 dev benchmarks; EB nat 0.2001 ext 0.1526):
  C1 nat +15.6 [+13.8,+17.5] ext  +8.5 [+6.2,+11.0]   C2 +12.9 / +9.4   C3 +15.8 / +6.0
lock (98 of 100 pairs judged, 24 lock benchmarks; 2 pairs blocked by the Opus safety filter; EB nat 0.1887 ext 0.1423):
  C1 nat +19.9 [+18.7,+20.9] ext +15.1 [+14.1,+16.1]   C2 +17.4 / +15.3   C3 +23.9 / +17.1
PRIMARY (C1, Addendum A): PASSED on both sets. Gains are about 55-70% of round 1 (+27.9 / +21.4): round 1 overstated.
