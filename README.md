# Lucy

An agentic AI personal assistant, built step by step. See [ROADMAP.md](ROADMAP.md).

**Current phase:** 0 (Foundations)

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
uv run lucy "Plan my Saturday: gym, groceries, and 2 hours of study"
```

Add `-v` to see the model, token counts and time.

## Develop

```powershell
uv run pytest
uv run ruff check .
uv run ruff format .
```

## Layout

```
src/lucy/
├── cli.py            # command-line entry point
├── config.py         # typed settings (.env)
├── llm/client.py     # Phase 0: raw local LLM call (Ollama)
└── prompts/system.md # Lucy's persona (versioned prompt)
tests/                # unit tests (no network)
docs/decisions/       # why each choice was made
```
