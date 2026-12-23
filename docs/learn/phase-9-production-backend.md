# Phase 9: Production backend

Until now Lucy was a program that one person starts. Now she is a **service**: she runs all
the time, several people use her at once, and parts of the system fail while she works. Most of
this phase is about that last point.

## 1. The parts

```
you ──HTTP──> api ──┬─> Postgres   conversations, memories, tasks, calendar, users, jobs
                    ├─> Redis      rate limits and locks (nothing to lose)
                    ├─> Qdrant     your notes as vectors
                    └─> Ollama     on your computer, with the graphics card
             worker ┴─> takes jobs from Postgres (index new notes)
```

| File | What it does |
|---|---|
| `api/app.py` | HTTP only: paths, checks of the input, the event stream |
| `api/service.py` | the rules: limits, locks, runs, usage, one open Lucy per user |
| `api/users.py`, `limits.py`, `logs.py` | logins; rate limits and locks; JSON logs |
| `db.py` | one small interface for SQLite and Postgres |
| `llm/resilient.py` | a model that survives short failures |
| `jobs.py` | background jobs |

The agents did not change. The command line still works, with SQLite and no servers.

## 2. Start it

Make two secrets and put them in `.env` (git-ignored). Run this command twice, once for each:

```powershell
uv run python -c "import secrets; print(secrets.token_urlsafe(48))"
```

```
LUCY_JWT_SECRET=...
LUCY_DB_PASSWORD=...
```

```powershell
docker compose up -d --build
```

```powershell
docker compose exec api lucy users add yourname
```

Then open <http://localhost:8400/docs>. It is a page where you can log in and try every
request. The service starts with empty data: your command line data stays in `data/`.

Without Docker: `uv run lucy users add yourname`, then `uv run lucy serve`. It uses SQLite. The
user `me` (the `LUCY_USER_ID`) sees the tasks and memories of the command line.

## 3. What happens with one message

`POST /threads/main/messages` with `{"text": "...", "stream": true}`:

1. **Who?** The token is checked. A user only ever reaches `their-name:thread`.
2. **Allowed?** Messages per minute, tokens per day, and a short queue. If the queue is full, the
   answer is "busy" now, not a timeout after two minutes.
3. **Alone?** One run per conversation (a lock in Redis). Two runs would mix the history.
4. **Seen before?** With the same `Idempotency-Key`, you get the saved answer. Nothing runs.
5. **Run.** The steps arrive as events. If you disconnect, the run still finishes.
6. **Count.** Tokens and time go to the `usage` table and to one log line.

**Why not word by word?** Lucy sometimes writes "it is booked" when it is not. The guards of
Phase 8 correct that, but only after they see the whole answer.

**Approvals have an id.** It is made from the list that you saw. If the list changed, an old "yes"
is refused.

## 4. When the model is down

| Layer | For | What it does |
|---|---|---|
| Retry with backoff | a short problem | waits 0.5 s, then 2 s |
| Fallback | a broken or missing model | asks the next model (`LUCY_FALLBACK_MODELS`) |
| Circuit breaker | a long outage | after 3 failures, does not try for 30 s |

If nothing answers, you get a clear 503 after about 5 seconds. Your message is saved. Send the
same text again, and Lucy **goes on where she stopped**: LangGraph saved every finished step.
Tasks, conversations and memories work during the outage.

**Fallback has a price:** llama3.2 is weaker than qwen2.5 and was not scored with the evals.
The guards and approvals still apply. Set `LUCY_FALLBACK_MODELS=[]` to turn it off.

## 5. Safe to repeat

In a distributed system, "did it happen?" often has no answer: the reply was lost, or the
process died. So everything must be safe to do twice.

- **Tasks:** each change has an operation key, checked in the same transaction as the change.
- **Calendar:** a taken slot is refused, also when two processes book at the same moment.
- **Jobs:** a worker *leases* a job. If it dies, another worker takes the job after 10 minutes.
- **Locks:** also a lease (30 s), renewed while the run works. A killed process blocks nobody.

## 6. What the tests found

The unit tests were green on SQLite. These problems appeared only with the real parts:

| Problem | Found by |
|---|---|
| Postgres refused the table definitions | the same tests on Postgres |
| New users could not even see their tasks without the model | stopping the model |
| The connection broke after an unexpected error | stopping the model |

Two more were found by reading the code again: the calendar process in the container would have
used UTC instead of Malaysian time, and a killed process would have blocked its conversation
for 28 minutes.

The full test on the Docker stack: chat, notes, a booking, `docker kill` while an approval waits,
`docker kill` in the middle of an answer, a Postgres restart, a model outage, and a stop in the middle of an answer. Every
request got an answer or a clear error, and nothing was lost or done twice.

400 small reads, 20 at once: median 31 ms, 95% under 42 ms. The model is the slow part (1 to 3
seconds), and one graphics card answers about `LUCY_MAX_RUNS` people at once.

## 7. Security in this phase

- Passwords are saved with scrypt. Logins are limited to 8 tries in 5 minutes.
- A new password ends all old logins. Tokens end after 60 minutes.
- Only the owner uses `mcp.json`, because it holds the owner's accounts.
- Logs hold ids, sizes and times, never what you wrote.
- The container is not root, and only the api has a port, only on this computer.

Not done yet (Phases 11 and 12): HTTPS, backups, an audit log. **Do not put this on the internet
as it is.** Traces hold your messages as plain text in the `data` volume, for 30 days.

## 8. Try it

1. Stop Ollama, send a message, start Ollama, and send the same message again.
2. Send a message with the same `Idempotency-Key` twice. Look at `"repeated": true`.
3. `docker compose logs api` and find all lines with one `request_id`.
4. `docker compose stop worker`, upload a note, look at its job, and start the worker.

Next: Phase 10, a user interface and Lucy starting things herself. The `jobs` table is ready
for reminders: it already has "not before" times.
