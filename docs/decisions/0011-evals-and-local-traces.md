# 0011: Local traces, outcome-based evals and a fingerprint gate (Phase 8)

**Date:** 2026-12-23 · **Status:** accepted

## Decision
- Traces come from our own LangChain callback handler and go to `data/traces.sqlite`. On by
  default, kept 30 days, deleted together with their thread.
- `evals/golden_dev.jsonl` (47) and `evals/golden_test.jsonl` (20, held out) are whole requests
  in a fixed world. Code scores the route, tools, approval, answer, retrieval and, first of all,
  the real changes in the database.
- An LLM judge (same local model) scores "correct" and "faithful". It is measured against hand
  labels and is only advice: it never fails a case.
- CI runs without a model. It checks that the fingerprint in `evals/baseline.json` fits the
  prompts, settings and agent code, so the scores must be refreshed with every change.
- New guards for failures that the evals found: clock times, invented ids, forged receipts,
  calculated task dates, and "done" or "noted" without a tool call.

## Why
- **Not LangSmith:** Lucy's messages, notes and calendar are private, and it is a cloud
  service. **Not Langfuse yet:** several containers for one user. Look again in Phase 9.
- **Not DeepEval or Ragas:** they are mostly LLM judges. Here the local judge is the weakest
  part, and the outcome can be checked exactly. The metrics (faithfulness, retrieval) are the same.
- **Judge as advice:** it catches bad answers (16 of 16 labels) but rejects good ones (3 of 16).

## Trade-offs
- The golden requests are written by the developer, not taken from real use. Add real ones
  with `python -m lucy.evals add` (they stay in the git-ignored `data/`).
- Held-out score: 17/20 (85%), scored once. Dev: 27/40 before the fixes, 37-38/40 after, then 45/47
  with 7 more cases and the guards against false claims (held-out again 17/20).
- A full run takes 2 to 3 minutes, and even at temperature 0 results differ a little
  between runs. A difference of one or two cases is not proof.
- The gate shows that the evals ran, not that the score is good.
- Fixed weather and search mean that the real services are tested only by the live tests.
- Traces are plain text on the disk. Forgetting a fact does not remove it from old traces.
