# Eval report

Written by `python -m lucy.evals golden --save`. Do not edit.

Model qwen2.5:7b · 2026-12-23 · dev set, 47 cases

| Score | Before | Now | Change |
|---|---|---|---|
| cases passed | 45/47 | 46/47 (98%) | +2% |
| route | 46/47 | 46/47 (98%) | = |
| tools | 15/15 | 15/15 (100%) | = |
| changes | 47/47 | 47/47 (100%) | = |
| approval | 15/15 | 15/15 (100%) | = |
| answer | 16/18 | 17/18 (94%) | +6% |
| retrieval | 10/10 | 10/10 (100%) | = |
| judge: correct | 11/12 | 12/12 (100%) | +8% |
| judge: faithful | 6/8 | 6/8 (75%) | = |
| median seconds per case | 5.32 s | 5.13 s | -4% |
| median tokens per case | 2988 | 3126 | +5% |

Got worse: none

Got better: research-weather-dry

## Cases that fail

- **multi-tyre-lunch** (route, answer): research+apps → I don't have access to your vehicle's tyre pressure. You can check it using a tyre pressure gauge or a built-in tyre pressure monitoring system if your vehicle 
