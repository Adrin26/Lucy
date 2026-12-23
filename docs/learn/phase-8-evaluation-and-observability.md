# Phase 8: Evaluation and observability

Unit tests answer "does the code work?". They cannot answer "is Lucy any good, and did my
last change make her better or worse?". Phase 8 adds the two tools for that question:

- **Traces** (observability): what happened inside ONE run.
- **Evals** (evaluation): how good she is over MANY fixed requests, as a number.

You use them together. An eval says *that* something is wrong, and the trace says *why*.

## 1. Traces

One run is a **trace**: a tree of **spans** (graph nodes, model calls, tool calls), each with
its input, output, time and tokens.

```
run LangGraph  25.34s
  node supervisor  19.67s
    llm qwen2.5:7b  19.66s  801→61 tokens
      out: {"steps": [{"agent": "research", "task": "Find the user's tyre…     ← wrong specialist
  node apps  2.89s  [PAUSED]                                                    ← waits for you
```

LangChain calls a **callback handler** at the start and end of every step. `tracing.py` is
one, so the agents did not change. The spans go into `data/traces.sqlite`.

**Why not LangSmith or Langfuse?** They do the same with a web page on top. LangSmith sends
your messages to a cloud service. Langfuse can run on your own computer, but needs several
Docker containers. A small local handler shows how tracing works and keeps your data here.
Langfuse becomes useful in Phase 9, when there is a server and more than one user.

**Privacy.** Traces hold your messages, notes and facts as plain text. They stay on this
computer, are deleted after 30 days (`LUCY_TRACE_DAYS`), and go away when you delete the
thread. "Forget" removes a fact from memory, not from old traces: use `lucy traces clear`.

## 2. The golden set

67 complete requests: 47 **dev** (tune on these) and 20 **held-out test** (score once).
Each one runs in the same small fictional world:

| Fixed | Why |
|---|---|
| Tasks, events, facts, notes | So the right answer is known |
| The clock: Monday 2027-01-04, 09:00 | "Thursday" is the same date in every run |
| Weather and web search | Real weather changes every day |
| Temperature 0 | Less chance in the result |

```json
{"id": "apps-book", "turns": ["Book a haircut on Wednesday at 5pm for 45 minutes"],
 "agents": [["apps"]],
 "changes": [{"op": "add", "what": "event", "text": "haircut", "start": "2027-01-06T17:00"}]}
```

I wrote these requests. They are not yet *your* requests. `python -m lucy.evals add TRACE_ID`
turns a real one into a draft case in `data/evals/local.jsonl`, which stays out of git.

## 3. What to score

| Level | Question | Scored by |
|---|---|---|
| **Outcome** | Are the tasks, calendar and memory now exactly right? | code (`changes`) |
| **Trajectory** | Right specialist, right tools, asked before writing? | code (`route`, `tools`, `approval`) |
| **Retrieval** (RAG) | Did the search find the right note? | code (`retrieval`) |
| **Answer** | Does it contain the fact? | code (`answer`) |
| **Correct** | Does it agree with the reference answer? | judge |
| **Faithful** (RAG) | Is every claim supported by the notes? | judge |

**Outcome matters most.** Lucy can say "I've booked it" and book nothing. So the score looks at
the database, not at her words. A case without `changes` must change nothing, so every case
also tests for unwanted actions.

## 4. Can you trust the judge?

A judge is a model with a yes/no question. It is also a model that makes mistakes, so measure
it first against labels that a person wrote (`python -m lucy.evals judge`):

| | Agrees | Accepts good answers | Catches bad answers |
|---|---|---|---|
| correct | 13/14 | 6/7 | 7/7 |
| faithful | 16/18 | 7/9 | 9/9 |

- The first 12 "faithful" labels gave 12/12. Then the judge rejected 3 of 8 good answers in the
  real run: the labels were too easy. Good labels include the hard cases.
- It is strict: it catches bad answers, but also rejects some good ones. So it **never fails a
  case**. Its "no" means "a person should look".
- It is worth having: it noticed that Lucy gave Wednesday's rain chance for Sunday, when the
  code check passed because the check was too loose.
- It judges answers from the same model. A stronger model would be a better judge.

## 5. What the evals found

146 unit tests passed. The first golden run scored **27 of 40**. One of those failures was a
mistake in the test case itself (a pattern that could not match "RM143"); the others were real:

| Found | Cause | Fix |
|---|---|---|
| **Forged receipt:** "[Cancelled #4 …]", but nothing was cancelled | The model copied the format of earlier receipts in the chat | It never sees receipts; a false one is deleted; it is pushed to call the tool (see section 6) |
| Asked for 5pm, booked 3pm | Only dates were checked | `time_problem` checks the clock time |
| Tried to cancel event "12345" | The model invented an id | `IdGuard`: a write may only use an id that was shown |
| "Thursday" became a Tuesday (tasks) | The planner calculated the date | Code corrects it from the user's words |
| Futsal booked in a storm | The forecast had dates, no weekdays | Weekday and "likely dry" / "rain likely" in the tool's answer |
| "My tyre pressure" searched on the web | Unclear rule in the supervisor prompt | "My ..." is never research |

Look at the fixes: most are in **code or tool output**, not in prompts. A clear tool answer
("Sun 2027-01-10 … likely dry") helps a small model more than one more rule.

## 6. The scores

| Cases passed | Score |
|---|---|
| Dev, first run | 27/40 (68%) |
| Dev, after the fixes (two runs of the same code) | 37/40 and 38/40 |
| **Held-out test, scored once** | **17/20 (85%)** |

- **Report 85%.** The dev score is higher because the fixes were made for those cases.
- **Noise:** the same code gave 37 and 38, because a GPU does not repeat a model's output
  exactly, even at temperature 0. One case more or less proves nothing.
- **Time:** about 5 s per case (median), while another model was also loaded on the GPU.

**A second round: false "it is done".** Two failures were the same bug: Lucy said "it has been
cancelled" and "I've noted that", and nothing had happened.

- *Calendar:* the push to call the tool was skipped if a write was already tried, and a call
  that a guard had blocked (the invented id) counted as tried. Now it does not. If the claim
  stays false, code replaces the sentence.
- *Memory:* `MemoryGuard` (`graph/memory_guard.py`) asks the chat specialist once for the real
  `remember` or `forget`. If it does not come, code adds that nothing was saved.
- The "vegetarian" case came from the held-out set. Once we work on a case, it no longer
  measures anything, so it moved to the dev set with 6 new cases, and a fresh one replaced it.

| Cases passed | Before | After |
|---|---|---|
| Dev | 37/40 | 45/47 |
| Dev, exactly the right changes | 39/40 | **47/47** |
| Held-out (one case replaced, second score) | 17/20 | 17/20 |

The held-out score did not move: two old failures went away and two others came. The new ones
are honest failures (she says she did not do it), which is better than a false "done", but the
score counts them the same.

Known failures, not fixed:

- Dev: the forecast for Sunday is sometimes read from Wednesday's line.
- Dev: sometimes the plan has an extra step that repeats the answer.
- Test: "FYI my office moved to Bangsar South" was searched in the notes, not remembered.
- Test: a dinner booking ended with "Shall I book it now?" and the tool call written as text.
- Test: "What time is check-in?" alone does not find the Penang note. The answer is still right.

The test failures stay as they are. To work on one, move it to the dev set and write a new one.

## 7. A gate for every change

The model cannot run on GitHub's machines, so the work is split:

1. **On your computer:** `python -m lucy.evals golden --save` runs the dev set and writes
   `evals/baseline.json` and `evals/REPORT.md` (before → now, and which cases changed).
2. **In CI** (`.github/workflows/ci.yml`): lint, unit tests, and `python -m lucy.evals check`. The
   baseline contains a **fingerprint** of all prompts, model settings and agent code. If it does
   not fit the current code, the evals were not run, and CI fails.

So each change to a prompt or model has its score difference in the same commit. The gate
shows that the evals were run. A person still decides if a lower score is acceptable.

## 8. Try it

```powershell
uv run lucy traces list                         # newest first
uv run lucy traces show                         # the newest run as a tree (--full: whole prompts)
uv run lucy traces stats                        # which steps are slow, and how many tokens
uv run python -m lucy.evals golden --only apps  # some cases, against the baseline
uv run python -m lucy.evals golden --save       # the whole dev set, as the new baseline
```

Experiment: add a rule to `prompts/supervisor.md`, run `golden`, and look at "Got worse". Or
set `LUCY_MODEL=llama3.2:latest` for one run to see what the larger model gives you.

## 9. Check yourself

1. Lucy says "Your dentist is cancelled." Which check finds out if that is true?
2. Why is the clock stopped in the evals?
3. The judge says "no" to an answer. Why does the case not fail?
4. You change a prompt and the score goes from 39/40 to 38/40. Is the prompt worse?
5. Why must you not fix the cases that fail in the held-out set?
