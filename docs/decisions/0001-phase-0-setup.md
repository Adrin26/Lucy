# 0001: Phase 0 project setup

**Date:** 2026-12-16 · **Status:** accepted

## Decision
- Python 3.12, `uv` for packages and virtual env, `src/` layout.
- Settings with `pydantic-settings`; secrets only in `.env` (git-ignored).
- First LLM call with the official Anthropic SDK directly (no LangChain yet),
  model `claude-opus-5-5`, effort `medium`, server-side refusal fallback on.
- Quality gates: `ruff` (lint + format), `pytest`, `pre-commit`.

## Why
- See the raw request/response shape before a framework hides it.
- `src/` layout and typed settings scale to later phases without a rewrite.
- Effort is the main cost/quality control on this model; `medium` is a cheap default for chat.
