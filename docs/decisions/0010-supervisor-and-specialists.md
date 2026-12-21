# 0010: A plan-first supervisor with five specialists (Phase 7)

**Date:** 2026-12-21 · **Status:** accepted

## Decision
- The Phase 5–6 router is replaced by a **supervisor**: one structured call returns a
  `Plan` of up to 4 steps (`agent`, `task`, optional `condition`). Code runs the steps in
  order and joins the answers.
- Five specialists, each its own graph with its own prompt and tools: `chat`, `research`,
  `notes`, `tasks` (the Phase 5 workflow), `apps` (the Phase 6 agent).
- Context isolation: a single step gets the recent turns; a step in a multi-step plan gets
  only its task and the earlier answers. The thread saves only user messages and final
  replies.
- A conditional step runs only if a separate yes/no call says the earlier results meet the
  condition.
- `lucy assistant --only NAME` runs one specialist without the supervisor.
- Routing is measured on `evals/` (dev and held-out test sets).

## Why
- **Plan first, not a supervisor agent.** qwen2.5:7b does one structured call well. Code
  keeps control of the order, the limit and the approvals.
- **Specialists as graphs invoked in a node,** not as tools of an agent. Approval
  interrupts inside them resume correctly (tested), and each one can be tested alone.
- **Condition in code.** The apps specialist booked "if it's dry" after "99% rain" in 2 of
  3 runs. The separate check was 3 of 3.
- **Neighbouring steps for the same specialist are merged:** one specialist can do both
  jobs, and you answer one approval, not two.

## Trade-offs
- +0.3 s per message (0.5 s median for the supervisor against 0.2 s for the router), and
  one more call for each step or condition.
- Held-out routing: 88% at the first score (target 90%); a second score, after an
  unrelated change, was 90%. Single-step accuracy did not improve over the router (88%).
- The specialists' tool calls are not in the saved thread. To see them, use `-v` or the
  checkpoint history.
- "if" / "unless" in a later step's task is read as a condition: an English pattern.
