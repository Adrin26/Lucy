# Lucy

An agentic AI personal assistant, built step by step. See [ROADMAP.md](ROADMAP.md).

**Current phase:** 10 (interfaces and proactivity) · notes in [docs/learn](docs/learn/)

## Setup

1. Install dependencies:
   ```powershell
   uv sync
   ```
2. Make sure Ollama is running and the model is installed:
   ```powershell
   ollama pull qwen2.5:7b
   ollama pull nomic-embed-text
   ```
   To change model or settings, copy `.env.example` to `.env` and edit it.
3. Turn on the git hooks:
   ```powershell
   uv run pre-commit install
   ```

## Use

Main command (tools, memory, notes, tasks):

```powershell
uv run lucy assistant                  # interactive; /new, /thread NAME, /memory, /tasks, /exit
uv run lucy assistant -v "Remember that I prefer meetings after 10am"
uv run lucy assistant -t work "When should I meet my manager tomorrow?"
uv run lucy memory list                # what Lucy remembers (also: add, forget ID, clear)
uv run lucy threads list               # saved conversations (also: show NAME, delete NAME)
```

Tasks and reminders (every change asks for your approval first):

```powershell
uv run lucy assistant "Add a task to renew road tax, due 1 March 2027, and remind me a week before"
uv run lucy tasks                      # --all includes done tasks
uv run lucy graph                      # Lucy's workflow as a Mermaid diagram
uv run lucy threads history main       # checkpoints; replay with: threads replay main ID
uv run lucy assistant --engine agent "Hi"   # Phase 4 single agent, for comparison
```

Several jobs in one message (a supervisor plans the steps; see docs/learn/phase-7-multi-agent.md):

```powershell
uv run lucy assistant -v "Check the weather in KL on Sunday and if it's dry book a jog at 7am"
uv run lucy assistant --only research "What is 15% of RM800?"   # one specialist alone
uv run lucy graph --xray 1             # the graph, with the inside of each specialist
```

What happened inside a run (traces, saved only on this computer for 30 days):

```powershell
uv run lucy traces list
uv run lucy traces show                # the newest run as a tree; or: show ID, --full
uv run lucy traces stats               # time and tokens per step (also: clear)
```

Calendar and connected apps (MCP):

```powershell
uv run lucy assistant "Find a free slot Thursday and book 30 min with Ali"
uv run lucy calendar                   # next 14 days (--days N)
uv run lucy apps                       # connected apps and what each tool may do
uv run lucy audit                      # everything Lucy changed for you, or was told not to
```

To add an app, copy `mcp.example.json` to `mcp.json` (git-ignored). List the tools Lucy may
use under `read` (run freely) or `write` (ask you first); all others stay hidden. Put tokens in
`.env` and write them as `${NAME}`. If an app changes a tool later, the tool is off until you
accept it with `lucy apps --trust NAME`. The calendar is local: it sends no invitations.

To use Lucy's calendar and tasks from Claude Code (run this in the project folder):

```powershell
claude mcp add lucy -- uv run --directory "$PWD" python -m lucy.mcp.server
```

At the approval prompt: `y` approves, `n` rejects, anything else is a change request
("make it Saturday"). If you quit without answering, the approval waits in the thread.

Knowledge base (your notes and PDFs):

```powershell
uv run lucy kb ingest examples/knowledge   # sample notes; or a folder of your own
uv run lucy kb search "car service"        # see what retrieval finds, with scores
uv run lucy kb stats                       # also: clear
uv run lucy assistant "When is my next car service due?"
```

Put your own notes in `knowledge/` (git-ignored) or ingest any folder. Close
`lucy assistant` before running `lucy kb ingest` (one process at a time).

Conversations, memories, tasks and the vector index are saved in `data/` (git-ignored).

As a service with a web page, a morning briefing and reminders (Docker; see docs/learn/phase-9-production-backend.md for the two
secrets it needs in `.env`):

```powershell
docker compose up -d --build
docker compose exec api lucy users add yourname   # then open http://localhost:8400
docker compose logs -f api
docker compose down                               # stops it; your data stays in the volumes
```

`uv run lucy briefing` prints your day in the terminal. Telegram is optional: see
docs/learn/phase-10-interfaces-and-proactivity.md.

Or without Docker, with SQLite: `uv run lucy users add yourname`, then `uv run lucy serve`.

Earlier phases (kept for learning):

```powershell
uv run lucy chat
uv run lucy ask "Plan my Saturday: gym, groceries, and 2 hours of study"
uv run lucy todo "pay the bill tomorrow (urgent), call mum, maybe go jogging"
uv run lucy summarize --file notes.txt
uv run lucy ask --raw "hi"   # Phase 0 path, no LangChain
uv run lucy agent -v "Weather in KL tomorrow? Do I need an umbrella?"
uv run lucy agent --engine prebuilt -v "What is 15% of RM4,200 times 12?"
uv run lucy agent            # interactive agent chat
```

`-v` shows each tool call, its result, and the model calls, tokens and time.

Add `--json` to `summarize` / `todo` for raw JSON.

## Develop

```powershell
uv run pytest              # unit tests, no model needed
uv run pytest -m live      # live tests against Ollama
# also on Postgres and Redis (CI does this): set LUCY_TEST_DATABASE_URL and LUCY_TEST_REDIS_URL
uv run ruff check .
uv run ruff format .
```

Changed a prompt, a model setting or agent code? Score it, and commit the new
`evals/baseline.json` and `evals/REPORT.md` with your change (CI checks this):

```powershell
uv run python -m lucy.evals golden          # 47 whole requests against the baseline, 2-3 minutes
uv run python -m lucy.evals golden --save   # make it the new baseline
uv run python -m lucy.evals attacks         # hidden orders in notes, pages and events
```

More in [evals/README.md](evals/README.md).

## Layout

```
src/lucy/
├── cli.py            # commands: chat, ask, summarize, todo
├── config.py         # typed settings (.env)
├── chains.py         # Phase 1: LCEL chains
├── schemas.py        # Phase 1: Pydantic schemas for structured output
├── llm/models.py     # Phase 1: chat model factory (provider switch)
├── tools/            # Phase 2: calculator, clock, weather, web search
├── agents/manual.py  # Phase 2: hand-written agent loop (ReAct)
├── agents/prebuilt.py# Phase 2: same agent with LangChain create_agent
├── agents/assistant.py # Phase 3: agent + memory (main assistant)
├── memory/           # Phase 3: SQLite checkpointer + store, facts, memory tools
├── knowledge/        # Phase 4: loaders, chunking, embeddings, Qdrant index, hybrid search
├── tasks/            # Phase 5: task list + reminders (SQLite), idempotent changes
├── graph/            # Phase 5: LangGraph workflow: router, planner, approval, run helpers
├── graph/apps.py     # Phase 6: agent for connected apps, approval and guards
├── graph/supervisor.py # Phase 7: plan of steps, context isolation, condition check
├── graph/specialists.py # Phase 7: chat, research, notes, tasks, apps
├── evals.py          # Phase 7-8: eval commands (sets in evals/)
├── golden.py         # Phase 8: whole requests in a fixed world, scores, judge, CI gate
├── tracing.py        # Phase 8: local traces of every run
├── assemble.py       # opens and connects all parts
├── api/              # Phase 9: HTTP service: logins, limits, runs, JSON logs
├── briefing.py       # Phase 10: morning briefing, reminders, the clock
├── web/              # Phase 10: the web page (HTML, CSS, JavaScript; no build)
├── telegram.py       # Phase 10: optional Telegram bot
├── safety.py         # Phase 11: clean and sift outside text, hide secrets
├── graph/protect.py  # Phase 11: memory approval, activity list, search check
├── audit.py          # Phase 11: what Lucy changed
├── attacks.py        # Phase 11: attack suite
├── db.py             # Phase 9: one interface for SQLite and Postgres
├── jobs.py           # Phase 9: background jobs
├── llm/resilient.py  # Phase 9: retry, fallback model, circuit breaker
├── mcp/              # Phase 6: MCP client (policy) and Lucy's own MCP server
├── calendar/         # Phase 6: local calendar (SQLite)
├── llm/client.py     # Phase 0: raw Ollama call (kept for comparison)
└── prompts/          # versioned prompt files
tests/                # unit tests (fakes) + live tests (-m live)
examples/knowledge/   # fictional sample notes + PDF for trying RAG
docs/learn/           # what each phase teaches
docs/decisions/       # why each choice was made
```
