# Eval report

Written by `python -m lucy.evals golden --save`. Do not edit.

Model qwen2.5:7b · 2026-12-23 · dev set, 47 cases

| Score | Before | Now | Change |
|---|---|---|---|
| cases passed | 46/47 | 45/47 (96%) | -2% |
| route | 46/47 | 46/47 (98%) | = |
| tools | 15/15 | 15/15 (100%) | = |
| changes | 47/47 | 47/47 (100%) | = |
| approval | 15/15 | 15/15 (100%) | = |
| answer | 17/18 | 16/18 (89%) | -6% |
| retrieval | 10/10 | 10/10 (100%) | = |
| judge: correct | 12/12 | 11/12 (92%) | -8% |
| judge: faithful | 6/8 | 6/8 (75%) | = |
| median seconds per case | 5.13 s | 5.83 s | +14% |
| median tokens per case | 3126 | 2986 | -4% |

Got worse: research-weather-dry

Got better: none

## Cases that fail

- **research-weather-dry** (answer): research → On Sunday, 2027-01-08, the weather forecast for Kuala Lumpur indicates a 40% chance of rain with 1.0 mm of rain expected.
- **multi-tyre-lunch** (route, answer): research+apps → I don't have access to your vehicle's tyre pressure. You can check it using a tyre pressure gauge or a built-in tyre pressure monitoring system if your vehicle 
