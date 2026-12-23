# Evals

Test sets for things a unit test cannot check: what the model decides.

| File | Use |
|---|---|
| `golden_dev.jsonl` | 47 whole requests. Tune against this one. |
| `golden_test.jsonl` | 20 whole requests. **Held out:** score it, never tune on it. |
| `judge_labels.jsonl` | Answers that a person marked good or bad, to measure the judge. |
| `routing_dev.jsonl`, `routing_test.jsonl` | Phase 7: only the supervisor's choice. |
| `baseline.json`, `REPORT.md` | The last saved scores. Written by `golden --save`. |

```powershell
uv run python -m lucy.evals golden                    # dev set against the baseline
uv run python -m lucy.evals golden --only notes,multi # cases whose name starts like this
uv run python -m lucy.evals golden --save             # new baseline and report
uv run python -m lucy.evals golden --test             # held-out set
uv run python -m lucy.evals judge                     # how good is the judge?
uv run python -m lucy.evals routing                   # routing only (--test, --router)
uv run python -m lucy.evals add TRACE_ID              # a real request as a draft case
```

Details of the last run are in `data/evals/last.json`.

## A golden case

| Field | Meaning |
|---|---|
| `turns` | the user's messages; the last answer is scored |
| `agents` | acceptable sequences of specialists |
| `changes` | exactly what must change (`add`, `remove`, `change` a `task`, `event` or `fact`). Missing = nothing may change. |
| `approve` | `false` = the user says no (default: yes) |
| `tools`, `answer` | tools that must be called; patterns that the answer must contain |
| `source`, `reference` | the note with the answer; the right answer, for the judge |

If you change a prompt because of a test-set failure, the test score no longer measures
anything: move that case to the dev set and write a fresh one. The routing test set was scored
more than once in Phase 7, so do not read much into it.
