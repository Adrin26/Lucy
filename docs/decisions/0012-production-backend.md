# 0012: One service, two storage options (Phase 9)

**Date:** 2026-12-23 · **Status:** accepted

## Decision
- FastAPI service (`lucy serve`) with JWT logins. The owner adds users; there is no sign-up.
- `lucy/db.py` is a small adapter: the same stores run on SQLite (command line, tests, evals)
  and Postgres (service). LangGraph's own Postgres checkpointer and store do the rest.
- Redis holds only rate limits and locks. Notes stay in Qdrant, now as a server, with one
  collection per user.
- Background jobs are a database table and a worker, not Celery.
- The model wrapper (`llm/resilient.py`) does retry, fallback and circuit breaker.
- The stream sends steps, then the whole answer. It does not send single words.
- `docker compose` runs everything except Ollama, which stays on the computer with the GPU.

## Why
- **Postgres:** several processes write at once, and the database is on a server. **Not
  pgvector:** Qdrant works already, and the relevance limits were measured with it.
- **Not Celery or RQ:** there is one kind of job. A table needs no new service, and a job is
  saved in the same place as the data.
- **Not LiteLLM:** it is useful for several providers. Lucy has one (Ollama), and the wrapper is
  about 100 lines that you can read. Look again when a hosted model is added.
- **No word stream:** the guards of Phase 8 check the complete answer. A false "it is booked"
  cannot be taken back after it was on the screen.
- **Idempotency-Key and approval ids:** networks repeat requests. A repeated "approve" must
  not book twice, and must not approve a list that the user never saw.

## Trade-offs
- Two databases mean that storage tests run twice. CI does this on every push.
- The graph is synchronous, so each run needs a thread. With one GPU, the model is the limit
  (`LUCY_MAX_RUNS`), not the threads.
- If Redis is down, Lucy refuses messages: without locks, two runs could mix one conversation.
- The compose file has no HTTPS. It listens only on this computer until Phase 12.
- Langfuse is still not used: the JSON logs and local traces are enough for now.
