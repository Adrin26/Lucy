# Lucy

An agentic AI personal assistant, built step by step. See [ROADMAP.md](ROADMAP.md).

**Current phase:** 0 (Foundations)

## Setup

1. Install dependencies:
   ```powershell
   uv sync
   ```
2. Sign in to the Claude API (one of these):
   - Recommended: run `ant auth login` (browser sign-in to the Claude Console; no key to manage).
   - Or: copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY`.
3. Turn on the git hooks:
   ```powershell
   uv run pre-commit install
   ```

## Use

```powershell
uv run lucy "Plan my Saturday: gym, groceries, and 2 hours of study"
```

Add `-v` to see the model and token usage.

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
├── llm/client.py     # Phase 0: raw Claude API call
└── prompts/system.md # Lucy's persona (versioned prompt)
tests/                # unit tests (no network)
docs/decisions/       # why each choice was made
```
