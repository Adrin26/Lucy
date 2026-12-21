# Phase 7: Multi-agent: a supervisor and specialists

Until Phase 6, a **router** picked one worker per message. That breaks in two ways:

- One message can need two workers: "check the weather and, if it's dry, book futsal".
  A router can choose only one.
- Each worker carries more and more tools and rules. A bigger prompt makes a small model
  worse at all of them.

Phase 7 splits Lucy into **specialists**, each with its own prompt and tools. A
**supervisor** decides which of them run, and in what order.

## 1. The flow

```
"Check the weather in KL on Sunday and if it's dry book a jog at 7am"
  supervisor ─► plan: [research: "Will it rain in KL on Sunday?",
                       apps:     "Book a jog at 7am on Sunday if it will not rain."]
  research   ─► get_weather_forecast ─► "99% rain"
  condition  ─► one yes/no call: "dry?" ─► no ─► apps does not start
  finish     ─► both answers, joined by code
```

| Specialist | Tools | Prompt parts |
|---|---|---|
| `chat` | remember, forget, list_tasks, clock | chat + memory |
| `research` | weather, web search, calculator, clock | research |
| `notes` | knowledge-base search (and retrieval before each call) | knowledge |
| `tasks` | the Phase 5 workflow (plan, check, approve, execute) | planner |
| `apps` | MCP tools, approval and the Phase 6 guards | apps |

| File | What it does |
|---|---|
| `graph/supervisor.py` | `Plan` schema, merge rule, context isolation, condition check |
| `graph/specialists.py` | Builds the five specialists |
| `graph/tasks_flow.py` | The Phase 5 task workflow, now its own graph |
| `graph/build.py` | supervisor → one specialist at a time → finish |
| `evals.py`, `evals/` | Routing test sets and the scorer |

## 2. Patterns, and which one Lucy uses

| Pattern | How it works | Good for |
|---|---|---|
| **Router** (Phase 5–6) | One call picks one worker | One message, one job |
| **Supervisor, plan first** (Phase 7) | One call writes all the steps; code runs them | Small models; steps known up front |
| **Supervisor as an agent** | The supervisor is an agent and the specialists are its tools; it decides after each one | Strong models; open-ended work |
| **Handoff** | A specialist gives control to another one directly | Long conversations that change topic |

Lucy plans first, because qwen2.5:7b is a small model. One structured call is something it
can do well. Deciding again after every step is many chances to go wrong. **Code** runs the
loop, so the step limit, the order and the approvals do not depend on the model.

## 3. Context isolation

Each specialist sees only what it needs:

- **One step:** the last few plain turns of the conversation, so "11am please" still works.
- **Several steps:** only its own task and the earlier answers. In a test run where the
  apps specialist saw the whole message, it also tried to do the research step.
- **Saved to the thread:** only your message and the final reply. Tool calls stay inside
  the specialist. The conversation stays small, and the next supervisor call is quick.

The final reply records which specialist wrote it (`AIMessage.name`). For a follow-up, the
supervisor sees "Lucy's previous reply, from apps" and sends "11am please" back there.

## 4. What measuring taught (qwen2.5:7b)

The test sets were written **before** the supervisor was built: 32 dev cases (to tune on)
and 40 held-out test cases (to score once).

| | Dev | Test (held out) | Median time per decision |
|---|---|---|---|
| Phase 6 router | 88% (multi-step 0%) | 70% (multi-step 0%) | 0.2 s |
| Supervisor | 100% | **88%** first score (single 88%, multi 88%) | 0.5 s |

- **Dev 100% and test 88%** is overfitting in a small form: prompt rules fix the cases you
  look at. Only the held-out set shows the real number.
- The test set was scored a second time after the condition change below (not made for any
  test case): 90%. A second score is no longer a clean measure: the honest number is 88%.
- Still wrong: "Do I have anything on Christmas Eve?" (to tasks), "11am please" and "next
  Saturday" after a question, and "Remember that I prefer morning meetings, then book a
  call with Ben" (chat was replaced by tasks).
- **"Book a jog if it's dry"** after a forecast of 99% rain: the apps specialist proposed
  the booking in 2 of 3 runs. A small model cannot hold a condition in mind while it uses
  tools. Two fixes in code:
  - a separate yes/no call checks the condition before the step: 3 of 3 correct;
  - the "act instead of asking" nudge from Phase 6 is skipped when the request has a
    condition.
- After a "no", the model sometimes proposed the same booking again or searched until the
  step limit. `StopAfterNo` now ends the turn.
- The supervisor almost never fills the `condition` field. It writes "if it will not rain"
  inside the task. So code also looks for "if" or "unless" in the task of a later step.

## 5. When multi-agent is NOT worth it

It costs something on every message:

- **Time:** +0.3 s per message for the supervisor, and one model call per step. A
  two-step request took 10–13 s, against about 3 s for a simple one-step question.
- **Complexity:** five prompts to keep correct, not one. A wrong plan fails in new ways:
  the wrong specialist, a step split in two, a detail added that you did not say.
- **Accuracy:** single-step routing went from 88% (router) to 88% (supervisor) on the test
  set. It did not get better. All the gain is in multi-step messages.

Use one agent, or a router, when most messages need one job and the tools fit in one
prompt. Use a supervisor when real requests mix jobs, or a single prompt has grown so large
that the model gets worse. Measure first: Lucy's 70% → 88% comes almost all from 8 test
cases that a router can never get right.

## 6. Interrupts inside a specialist

A specialist runs **inside** a node of the main graph (`specialist.invoke(...)`). When it
pauses for approval, LangGraph saves both graphs. On resume, the node runs again and the
specialist continues from its own checkpoint. Earlier steps do not run again (there is a
test for this). Two things a subgraph does not inherit, so the node passes them:

- the step limit (`recursion_limit`), set to 25 for each specialist;
- for the path in `-v`, the main stream uses `subgraphs=True` to show `tasks/plan`, etc.

## 7. Try it

```powershell
uv run lucy assistant -v "Check the weather in KL on Sunday and if it's dry book a jog at 7am"
uv run lucy assistant -v "When is my road tax due in my notes? Add a reminder a week before"
uv run lucy assistant --only research "What is 15% of RM800?"   # one specialist alone
uv run lucy graph --xray 1                                      # also the inside of each
uv run python -m lucy.evals routing            # dev set; --router for the Phase 6 router
uv run python -m lucy.evals routing --test     # held-out set: score it, do not tune on it
```

## 8. Check yourself

1. Why does Lucy's supervisor plan all steps at once instead of deciding after each one?
2. What does the apps specialist see in a two-step plan, and why not the whole message?
3. Why is the condition checked by a separate call, and not by the apps specialist?
4. The dev score is 100% and the test score is 88%. Which one do you report, and why?
5. Name one assistant where a router is the better choice.
