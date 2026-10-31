# Hosted confirmation on the PAIEC scorer: pre-registration

Written 2026-10-31, before any run counted below was submitted. Committed to this public repository so that
the timestamp is verifiable. Codabench phase end: 2026-11-07 11:59 UTC.

## Question
Does the label-audited judge fusion (configuration C1, frozen; `submission/judge_on/model.py` with a live API key)
lower ALC on the hidden scorer relative to the identical file without a key (`submission/judge_off/`, which is
exactly cross-pair empirical Bayes pooling)?

## Arms
- **A, judge on**: the shipped file, `claude-opus-5-5`, medium effort, caps as in `judge.json`.
- **B, judge off**: the identical file with no key.
Nothing else differs. No parameter changes during the study.

## Data
Every formative run of arm A or B submitted after this file's commit and before 2026-11-05 23:59 UTC
(or until 12 runs per arm, whichever comes first). Runs are submitted in alternating order A, B, A, B, ...
Failed runs are reported and excluded from the estimates. Run 1023145 (arm B, submitted before this file)
is reported separately and not counted.

## Primary estimate (pair-matched)
Pair ids (`subject_*`, `benchmark_*`) recur across formative runs. For each pair observed in at least one run of
each arm: d = mean ALC in arm B - mean ALC in arm A (positive = judge helps). Estimate = mean of d over pairs,
95% CI from 10,000 bootstrap resamples of pairs. Secondary: the same with resampling by benchmark; per-budget
Brier differences; unpaired run-level means.

## Prediction (from the offline pre-registered confirmation)
A positive gain, roughly +7 to +15 x 1e-3 in the leaderboard-like regime, concentrated at budget 0.

## Decision rule for the final selected entry
Select arm A unless its primary estimate is negative with the 95% CI entirely below 0; then select arm B.
The report states the result whatever it is.

## Addendum A (2026-10-31, before any counted run was submitted)
Budget: the API budget for this study is USD 100. Two changes, both fixed before any data:
1. The per-run cost cap in `judge.json` (`max_usd`) is lowered from 30 to 10. The cap binds only if one run would
   cost more than that; then the judge stops making requests and the remaining predictions fall back to pooling.
2. Budget stop: the study ends early once the estimated cumulative cost of arm-A runs reaches USD 80, whatever the
   results. Cost per run is estimated as (evaluation items in the run) x (cost per judged item measured in one local
   live check with the real API) x 1.2, and checked against the provider's usage page after the first runs.
Everything else is unchanged.

## Addendum B (2026-10-31, after one arm-A run and one arm-B run, before any further run)
**Deviation, stated before any further data.** The first arm-A run (Codabench 1023571) scored budget-0 Brier
0.2455 to 0.2510 on all 8 pairs, close to the 0.25 of the constant 0.5 that pooling predicts at budget 0.
Diagnosis: the scorer predicts in up to 16 worker processes at once and recreates them at every budget
(`streaming_alc_v1`). The shipped file (v2) waited only for a judge request started in its own process. So at
budget 0 almost every item was predicted before any judgment of its pair existed. A local emulator of this call
pattern reproduces the symptom: with the v2 file, 1,120 of 1,200 budget-0 predictions equal the pooling prediction, and the budget-0 gain is +2.8 x 1e-3 (10 emulated runs, leaderboard-like pool). So arm A, as shipped, did not test the method at budget 0, where the
offline gain is concentrated. We stopped the study after that run and the arm-B run already in the queue (1023585).

**Change: request scheduling only.** Fusion C1 and its parameters, the prompt, the model, the effort, the batch
size (30, with judged items as context), the item view and the caps do not change. In v3, every item is recorded in
the shared state folder. A worker whose target, or a revealed item of its pair, is neither judged nor in a request
claims the pair. It waits 1 to 3 s for the items that sibling workers record, then sends one request. Every worker
whose target is in a request in flight, in any process, waits for that request. No prediction waits longer than
35 s (v2: 25 s; see the per-call limit below).

**Check before any hosted v3 run.** Emulator: 16 fresh worker processes per budget share one folder, and a mock
judge replays the saved pre-registration answers with measured latencies. With v3, 39 of 1,800 budget-0 predictions are pooling only. The gain is +16.1 [+8.1, +23.7] x 1e-3 in the
leaderboard-like pool (v2 in the same emulator: +6.4 [-1.3, +13.0]; the sequential pre-registered simulation:
+14.0) and +4.1 [-2.8, +11.5] in the extreme pool (15 runs each, dev2 pairs, calls in pair order, 25 s cap).
Emulator runs with shuffled call order and on the lock pairs are still running. The report gives their results,
whatever they are. Live check with the real API
(one dev run, 16 workers): ALC 0.1471 against 0.1774 with the judge off (+30.3 x 1e-3; one run, a smoke test), budget 0 0.1405
against 0.2500; 83 requests, all completed; slowest prediction 24.7 s; estimated cost USD 3.59 per run, USD
0.0075 per evaluation item. Per-call time limit: a constant-prediction probe without API use (Codabench
1023626) sleeps 45 s in the first budget-0 call of every worker. It completed its prediction phase. So
the scorer allows more than 45 s per call, and the wait cap was raised from 25 s to 35 s before any v3 hosted run.

**Protocol from here.** Arm A3 is the v3 file with the key. Arm B does not change. Data: runs submitted after this
addendum's commit, with the arms kept balanced (the arm with fewer counted runs goes next, A3 on a tie), up to 12 per arm, until 2026-11-05 23:59 UTC or the budget stop.
Run 1023585 was submitted under the original protocol, and arm B is unchanged, so it counts toward arm B. Run
1023571 (v2) is reported separately as "v2, scheduling flaw" and is not pooled with A3. The primary estimate, the
decision rule (A3 replaces A) and the budget stop do not change. The budget stop counts every arm-A run, 1023571
included. The cost estimate per run is now (evaluation items) x 0.0075 USD (from the v3 live check) x 1.2.
The v3 file is `submission/judge_on_v3/model.py` (SHA-256 b785037d35090eda8542e2026678796b5f84b9d193cf47af68237701d87de416),
committed with this addendum; `judge.json` there differs from arm A only in `call_wait` (35) and `max_usd` (10, Addendum A).
The emulator and live-check scripts are in `tests/` (`test_hosted.py`, `hosted_worker.py`, `live_hosted.py`).

## Addendum C (2026-11-01, the study is stopped)
The study stopped on 2026-10-31 at 18:12 UTC. At that time, six A3 runs and four B runs had finished. Two more B runs
stalled in the platform queue: 1023848 timed out after 90 min, and 1024038 was still preparing when the runner
stopped. As pre-registered for failed runs, both are reported and excluded from the estimates.

**Reason: cost.** The real API bill was about twice the per-run estimate of Addendum B: about $7 per A3 run instead
of about $4.4. The shared API budget was low. We decided to stop after we had seen the interim estimate. This was
not a stop for efficacy under a rule declared in advance, and we report it as such. The decision rule of the original
protocol and Addendum B applies, unchanged, to the data collected before the stop.

**Runner corrections before the stop.** (1) The balance between arms and the per-arm limit now count finished runs
only, as Addendum B states. The first runner version also counted the timed-out run. (2) The runner can resume a
submission that is already in flight. Neither change affects which runs count or how they are analysed.
