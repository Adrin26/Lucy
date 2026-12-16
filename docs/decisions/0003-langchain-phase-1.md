# 0003: LangChain for chains and structured output (Phase 1)

**Date:** 2026-12-16 · **Status:** accepted

## Decision
- Use `langchain-core` + `langchain-ollama` (not the full `langchain` package yet;
  it arrives in Phase 2 for `create_agent`).
- One model factory (`lucy/llm/models.py`) chosen by `LUCY_PROVIDER`; the rest of the
  code depends only on `BaseChatModel`.
- Structured output with `with_structured_output(PydanticModel)` (JSON schema mode).
- Each task has its own system prompt file; the persona is used only for chat.
- Live tests are opt-in (`pytest -m live`); default test run needs no model.
- Keep the Phase 0 raw client as `lucy ask --raw` for comparison.

## Why
- Provider-independent code from the start makes later model swaps cheap.
- Separate task prompts stop the persona from hurting structured tasks.
- Fast, offline unit tests keep the feedback loop short; live checks stay available.
