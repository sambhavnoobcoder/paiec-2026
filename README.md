# Labels Audit the Judge: PAIEC 2026 code

Code, pre-registration and logs for the PAIEC (NeurIPS 2026 Competition Track) technical report
"Labels Audit the Judge: Self-Correcting Fusion of LLM Judgment and Cross-Pair Empirical Bayes for Few-Label AI Performance Prediction".

| Folder | What it holds |
|---|---|
| `submission/judge_on/` | Deployed `model.py`: cross-pair EB pooling + Claude Opus judge (Messages API, standard library), fusion C1, call/cost caps, pooling fallback. Add your own `anthropic_api_key.txt` next to it in a private zip copy. `judge.json` = model and caps. |
| `submission/judge_off/` | The same file without a key: pure cross-pair EB pooling (the fallback entry). |
| `fusion/fusion.py` | Judge-pooling fusion (Section 4.2 of the report), frozen defaults C1. |
| `evaluator/` | Fixed salted-hash splits (`prep.py`), protocol emulator (`swarmlib.py`), sandboxed evaluator (`evaluate.py`), EB baseline. |
| `judge_studies/` | `PREREG.md` (pre-registration + Addendum A), confirmation (`sim_conf.py`, logs), round-1 ablations (`sim_abl.py`), the judge prompt, input builders. `sim_pipe_BUGGY_*` is kept only to document the disclosed carry-over bug. |
| `open_judge/` | Qwen3.8-27B transfer study: FP8->bf16 loader, judge core, payload builder, `finalize_g2.py` (calibration + pre-registered rerun), run log and checks. |
| `analysis/` | Loss decomposition and oracle ceilings (`gap2.py`), ability-prior sweep (`gap3.py`), prior re-centring (`gap4.py`), logs. |
| `probes/` | Constant-prediction runtime probes and decoders (Section 7). |
| `tests/` | Mock-API replay of the deployed path and failure-mode tests (401, 429, 5xx, refusal, garbage, slow). |

Data: accept the terms of `aims-foundations/measurement-db` on Hugging Face. This repository contains no
measurement-db item text or labels; the scripts rebuild every input from the dataset.

AI assistance: code and analysis were written with AI coding assistants (Claude models); the author reviewed them.
