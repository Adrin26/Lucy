# 0004: Tools and the agent loop (Phase 2)

**Date:** 2026-12-16 · **Status:** accepted

## Decision
- Four tools: calculator (safe `ast` parser), date/time (`zoneinfo`, default
  Asia/Kuala_Lumpur), weather (Open-Meteo, no key), web search (DuckDuckGo via `ddgs`,
  no key).
- Two agent engines behind one CLI flag: a hand-written ReAct loop (default, for
  learning) and LangChain's `create_agent` (LangGraph, for later phases).
- Tools return errors as text; the loop has a step limit (6); every run reports model
  calls, tool calls, tokens and time.
- Agent uses its own neutral prompt (`prompts/agent.md`), not the chat persona.

## Why
- Free, keyless APIs keep the project runnable offline-first and private.
- Writing the loop first makes the prebuilt agent understandable and debuggable.
- Errors-as-text lets the model recover; step limits and timeouts stop runaway runs.
- `tzdata` is a dependency because Windows has no system timezone database.

## Trade-offs
- llama3.2 calls tools too eagerly (even for greetings). qwen2.5:7b is better at
  this; re-check before Phase 5, where wrong tool calls can have side effects.
- DuckDuckGo results can be rate-limited or noisy; Tavily is a paid alternative.
