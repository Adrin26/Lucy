# 0005: Memory with LangGraph checkpointer + store on SQLite (Phase 3)

**Date:** 2026-12-17 · **Status:** accepted

## Decision
- Short-term: `SqliteSaver` checkpointer, one `thread_id` per conversation.
- Long-term: `SqliteStore`, namespace `("users", user_id, "memories")`, written by
  `remember`/`forget` tools, read into the system prompt by a `@dynamic_prompt`
  middleware every model call.
- `SummarizationMiddleware`: trigger 4000 tokens, keep the last 10 messages.
- Both in `data/lucy.sqlite`, with **separate connections** (sharing one caused
  "cannot commit - no transaction is active").
- Code-level guards in `remember`: no secrets, no duplicates, max 300 characters.
- New main command `lucy assistant`; `lucy agent` (Phase 2) stays for comparison.

## Why
- LangGraph's own checkpointer/store plug straight into `create_agent` and are needed
  for Phase 5 (pause/resume). SQLite needs no server; Postgres replaces it in Phase 9.
- mem0 / Zep were considered; they add a service and their own LLM calls. Not needed yet.
- `user_id` comes from run context, never from the model.

## Trade-offs
- llama3.2 writes wrong or junk memories; qwen2.5:7b was reliable in the same test.
- All facts go into every prompt: fine for tens of facts, not hundreds (needs search,
  Phase 4).
- Summaries made by a small model lose details.
