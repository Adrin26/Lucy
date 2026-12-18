# Phase 5: LangGraph: from an agent to an agentic system

In Phases 2–4 Lucy was **one agent loop**. The model decided everything: which tool to call,
when to stop, what to say. That works for reading things (weather, notes). It is not enough
when Lucy starts **changing things**, because then "the model decided" is not good enough.

Phase 5 makes Lucy a **graph**. You decide the structure. The model fills in the parts
where language understanding is needed.

```
START → router ─┬─► general (agent: tools, memory, list_tasks) ──────────► END
                ├─► notes   (agent: knowledge base only) ────────────────► END
                └─► plan → check ─┬─► approve ─┬─► execute → respond ────► END
                      ▲           │  (pause)   ├─ revise ─► plan
                      └─ retry ───┘            └─ reject ─► respond
```

Print the real one any time: `uv run lucy graph` (Mermaid: paste into mermaid.live).

## 1. The building blocks

| Concept | In Lucy | File |
|---|---|---|
| **State**: a typed dict that flows through the graph | `LucyState`: messages, route, plan, plan_id, feedback, attempts, decision, results | `graph/state.py` |
| **Reducer**: how a key is updated | `messages` uses `add_messages` (append); other keys are overwritten | `graph/state.py` |
| **Node**: a function `state → partial update` | `router`, `plan`, `check`, `approve`, `execute`, `respond` | `graph/build.py` |
| **Subgraph node**: a whole graph used as one node | the `general` and `notes` agents (`create_agent` returns a graph) | `graph/build.py` |
| **Edge / conditional edge**: what runs next | `after_check`, `after_approve` return the next node's name | `graph/build.py` |
| **Checkpointer**: saves the state after every step | the same SQLite saver as Phase 3 | `memory/storage.py` |
| **interrupt**: pause and wait for a human | `approve` node | `graph/build.py` |
| **Command(resume=…)**: continue a paused run | `resume()` | `graph/run.py` |
| **RetryPolicy**: rerun a node that raised | router, plan, execute | `graph/build.py` |

## 2. Router: cheap decisions first

The router is one structured call (`Route{route}`) with few-shot examples
(`prompts/router.md`). It runs at temperature 0. It picks a path, and each path gets
**fewer, more focused tools**. The notes agent has only `search_knowledge`, so it cannot
wander off to web search.

Safety rule: if the router fails, it falls back to `general`. A wrong `general` gives a weaker
answer. A wrong `action` would ask you to approve something you never asked for.

## 3. Workflow vs agent: the action path

For side effects, Lucy does **not** give the model a `create_task` tool. Instead:

1. **plan**: the model returns a `TaskPlan`, which is data and does nothing yet.
2. **check**: code validates it: does the task exist, are the dates in the past, is the
   reminder after the due date, did the user name a different task? On problems, the
   problems go back to the planner (max 2 attempts).
3. **approve**: `interrupt({...})` **pauses the graph**. The CLI shows the plan in plain
   words and asks y / n / "type what to change".
4. **execute**: code applies the plan.
5. **respond**: **code** writes the reply from the real results.

Why not a tool with "please ask first" in the prompt? Because a prompt is a request, and the
model can skip it. A graph edge cannot be skipped. **Put the rules that must hold in code; use
the model only where you need language.**

## 4. Human-in-the-loop: how a pause works

```python
answer = interrupt({"type": "approval", "actions": [...]})   # in the approve node
```

- The first time, `interrupt` raises a special signal. LangGraph saves the state in the
  checkpointer and returns to the caller. `graph.get_state(config).interrupts` shows it.
- Later (one second or one week later, even after a restart),
  `graph.invoke(Command(resume={"decision": "approve"}), config)` **reruns the approve node
  from the top**. This time `interrupt` returns the resume value.

Consequence: **code before `interrupt()` in a node runs twice**. Keep it side-effect free.
That is why `approve` only reads.

Try it: `lucy assistant -t errands "Add a task to buy durian on Saturday"`, press Ctrl+C
at the approval prompt, then run `lucy assistant -t errands` again. The
pending approval is still there.

## 5. Idempotency: safe to retry

`execute` has a retry policy, and you can replay old checkpoints. Without protection, both
could create the same task twice. Each change has an **operation key** `plan_id:index`:

```
apply(action, key):
    if key in applied_ops: return the saved result      # already done: no change
    in ONE transaction: make the change + save the key   # crash = neither happened
```

A new plan (including a revised one) gets a new `plan_id`, so it is a new operation.

## 6. Time travel

Every step is a checkpoint:

```powershell
uv run lucy threads history errands          # checkpoints, newest first, and what runs next
uv run lucy threads replay errands <CHECKPOINT_ID>
```

Replaying from the checkpoint before `approve` asks for approval again. Approve it, and the
reply says "already done earlier; nothing changed": the operation key protected you. Use
this to debug: go back to before a bad step, change something, and run again.

## 7. What the live runs taught (qwen2.5:7b)

| Problem seen | Fix | Lesson |
|---|---|---|
| "Sunday" became 7 January; "a week before" was 4 days | Model copies date *words*; `dateparser` + code compute dates | Don't make a 7B model do arithmetic. |
| Planner sometimes returned `{ }` after a long chat | `thinking` field first; only last 4 plain turns as context | Structured output can degenerate. Give it room and less noise. |
| "Make it Saturday" changed a *different* task | Revise feedback includes the earlier plan | The model has no memory of its own proposal unless you give it. |
| "Delete the call mum task" picked "Renew road tax" | Code checks the named words against the task title | Approval caught it, but a check catches it earlier. |
| A plan + a needless question → the question won | Actions win over a question | Decide in code which output counts. |
| Reminders nobody asked for | Dropped unless the user said "remind" | "Helpful" extras are still unrequested side effects. |

Approval caught **every** one of these before anything changed. That is the point of
human-in-the-loop: the model will be wrong sometimes, so make being wrong cheap.

## 8. Try it

```powershell
uv run lucy assistant -v                    # -v shows the path: router → plan → check …
uv run lucy assistant "Remind me to call mum on Sunday"
uv run lucy tasks --all
uv run lucy graph
uv run lucy assistant --engine agent "Hi"   # Phase 4 single agent, for comparison
```

## 9. Check yourself

1. Why does the `approve` node only read, and never write?
2. What happens if Lucy crashes after `execute` saved the task, but before `respond`? What
   happens on replay?
3. Why does the router fall back to `general`, not `action`?
4. Which decisions in the graph are made by the model, and which by code?
5. Phase 6 adds "send email". Which nodes change, and which stay the same?
