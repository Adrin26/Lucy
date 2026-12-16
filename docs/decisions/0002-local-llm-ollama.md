# 0002: Use a local LLM (llama3.2 via Ollama) instead of the Claude API

**Date:** 2026-12-16 · **Status:** accepted · **Replaces:** the model part of 0001

## Decision
- Lucy calls `llama3.2:latest` served by Ollama on `http://localhost:11434`.
- Raw call with the official `ollama` Python package (no LangChain yet).
- Settings: `LUCY_MODEL`, `LUCY_OLLAMA_HOST`, `LUCY_TEMPERATURE`, `LUCY_MAX_TOKENS`,
  `LUCY_CONTEXT_WINDOW`, `LUCY_TIMEOUT`.

## Why
- Free to run, private (data stays on this machine), works offline.

## Trade-offs to remember
- llama3.2 (3B) is small: weaker reasoning and less reliable tool calling than large
  hosted models. Expect this to matter in Phase 2 (tools) and Phase 7 (multi-agent).
- `qwen2.5:7b` is already installed and is usually better at tool calling. Switch with
  `LUCY_MODEL=qwen2.5:7b`.
- In Phase 1, LangChain's chat-model interface makes the provider a one-line choice,
  so a hosted model can be added back later if needed.
