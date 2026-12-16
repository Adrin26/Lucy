# Lucy

An agentic AI personal assistant, built step by step. See [ROADMAP.md](ROADMAP.md).

**Current phase:** 1 (LangChain basics) · notes in [docs/learn](docs/learn/)

## Setup

1. Install dependencies:
   ```powershell
   uv sync
   ```
2. Make sure Ollama is running and the model is installed:
   ```powershell
   ollama pull llama3.2
   ```
   To change model or settings, copy `.env.example` to `.env` and edit it.
3. Turn on the git hooks:
   ```powershell
   uv run pre-commit install
   ```

## Use

```powershell
uv run lucy chat
uv run lucy ask "Plan my Saturday: gym, groceries, and 2 hours of study"
uv run lucy todo "pay the bill tomorrow (urgent), call mum, maybe go jogging"
uv run lucy summarize --file notes.txt
uv run lucy ask --raw "hi"   # Phase 0 path, no LangChain
```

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
├── llm/client.py     # Phase 0: raw Ollama call (kept for comparison)
└── prompts/          # versioned prompt files
tests/                # unit tests (fakes) + live tests (-m live)
docs/learn/           # what each phase teaches
docs/decisions/       # why each choice was made
```
