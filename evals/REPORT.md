# Eval report

Written by `python -m lucy.evals golden --save`. Do not edit.

Model qwen2.5:7b · 2026-12-23 · dev set, 47 cases

| Score | Before | Now | Change |
|---|---|---|---|
| cases passed | 37/40 | 45/47 (96%) | +3% |
| route | 39/40 | 46/47 (98%) | = |
| tools | 11/11 | 15/15 (100%) | = |
| changes | 39/40 | 47/47 (100%) | +3% |
| approval | 14/14 | 15/15 (100%) | = |
| answer | 17/18 | 17/18 (94%) | = |
| retrieval | 10/10 | 10/10 (100%) | = |
| judge: correct | 11/12 | 11/12 (92%) | = |
| judge: faithful | 5/7 | 5/7 (71%) | = |
| median seconds per case | 5.2 s | 3.52 s | -32% |
| median tokens per case | 2848 | 2978 | +5% |

Got worse: none

Got better: follow-time

## Cases that fail

- **research-weather-dry** (answer): research → According to the weather forecast, it is expected to rain in Kuala Lumpur on Sunday with a 40% chance and 1.0 mm of rain.
- **follow-notes** (route): notes+chat → The budget for the Penang trip is about RM800 in total (source: knowledge/penang-trip.md · Penang trip (January 2027)). The budget for the Penang trip is about 
