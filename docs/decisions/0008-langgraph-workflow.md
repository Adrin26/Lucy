# 0008: Lucy as a LangGraph workflow with human approval (Phase 5)

**Date:** 2026-12-17 · **Status:** accepted

## Decision
- `lucy assistant` runs a `StateGraph`: `router → general | notes | plan → check → approve → execute → respond`.
  The Phase 4 single agent stays available as `--engine agent`.
- **Router:** one structured call (temperature 0) → `general | notes | action`. If the output is
  unusable it falls back to `general` (harmless), never to `action`.
- **Workers:** `create_agent` loops used as subgraph nodes. `general` has every read-only tool,
  memory and `list_tasks`; `notes` has only `search_knowledge` (plus auto retrieval).
- **Side effects = a fixed workflow, not tool calls.** The model only *proposes* a `TaskPlan`.
  Code turns date words into dates, validates, then `interrupt()`s for approval.
  Code executes and code writes the reply.
- **First side-effect feature:** a local task list with reminders (`tasks` table in
  `data/lucy.sqlite`). Real calendars and email come in Phase 6, through the same approval path.
- **Idempotency:** each change runs once per operation key `plan_id:index`, stored in
  `applied_ops` in the same transaction as the change. Retries and replays are safe.
- **Durable pauses:** the checkpointer (SQLite) holds paused runs; a new process can answer them.
- Memory writes (`remember`/`forget`) stay automatic, without approval: they are low-risk,
  reversible and visible (`lucy memory list`).

## Why
- Approval in code (a graph node) cannot be skipped by the model; a tool the model may call
  "with approval" can be called without it.
- A code-written reply reports exactly what happened (no "Done!" after a failure).
- Measured on qwen2.5:7b. Asked to calculate dates, it put "Sunday" on 7 January. Asked to
  copy the words, it did that right every time; `dateparser` does the arithmetic.
- A `thinking` field before `actions` stopped empty `{ }` plans after long histories.

## Trade-offs
- An extra router call per message (~1–3 s locally).
- The planner sees only the last 4 plain user/assistant turns.
- The wrong-task check only works when the user names the task; otherwise approval is the guard.
- Single-step approval for the whole plan (no per-action approve) to keep the UX simple.
