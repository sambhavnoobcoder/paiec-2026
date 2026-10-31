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
