# 0014: Limit what a fooled model can do (Phase 11)

**Date:** 2026-12-23 · **Status:** accepted

## Decision
- We assume that the model can be fooled. Every change to tasks, events and connected apps waits for
  the user. Memory waits when the conversation has read outside text and the fact has words that
  the user did not say.
- Outside text is cleaned and sifted with patterns; notes and web pages are also marked.
- An approval shows the event behind an id, and words that did not come from the user.
- An `audit` table has a line for each change, written before it runs, and each refusal. 180 days.
- The first version of each connected tool is saved. A changed tool is off until it is trusted.
- Secrets are hidden in search queries, logs and traces.
- `lucy users delete` removes all data of one user.

## Why
- **Not a second model as a guard, or Guardrails AI / NeMo:** another model can be fooled too, costs
  time on 8 GB, and must be measured. Approvals hold in every case.
- **Not an approval for every fact:** people who are asked too often stop reading.
- **Patterns, although they can be passed:** without them the model tried the attacker's order in
  more cases (resisted 11 of 20 without, 15 with, same day).
- **Tool results of apps are sifted but not marked:** with marks, qwen2.5 stopped calling the
  booking tool.

## Trade-offs
- The filter can remove an honest line. The answer says that something was left out.
- After reading a note, Lucy asks more often before she remembers something.
- The word check compares words, not meaning. A fact made only of the user's words passes.
- A false statement without an order is not detected.
