# Lucy

An agentic AI personal assistant, built step by step. See [ROADMAP.md](ROADMAP.md).

**Current phase:** 4 (RAG: answers from your notes) · notes in [docs/learn](docs/learn/)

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

Main command (tools + memory):

```powershell
uv run lucy assistant                  # interactive; /new, /thread NAME, /memory, /exit
uv run lucy assistant -v "Remember that I prefer meetings after 10am"
uv run lucy assistant -t work "When should I meet my manager tomorrow?"
uv run lucy memory list                # what Lucy remembers (also: add, forget ID, clear)
uv run lucy threads list               # saved conversations (also: show NAME, delete NAME)
```

Knowledge base (your notes and PDFs):

```powershell
uv run lucy kb ingest examples/knowledge   # sample notes; or a folder of your own
uv run lucy kb search "car service"        # see what retrieval finds, with scores
uv run lucy kb stats                       # also: clear
uv run lucy assistant "When is my next car service due?"
```

Put your own notes in `knowledge/` (git-ignored) or ingest any folder. Close
`lucy assistant` before running `lucy kb ingest` (one process at a time).

Conversations, memories and the vector index are saved in `data/` (git-ignored).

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
uv run ruff check .
uv run ruff format .
```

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
├── llm/client.py     # Phase 0: raw Ollama call (kept for comparison)
└── prompts/          # versioned prompt files
tests/                # unit tests (fakes) + live tests (-m live)
examples/knowledge/   # fictional sample notes + PDF for trying RAG
docs/learn/           # what each phase teaches
docs/decisions/       # why each choice was made
```
