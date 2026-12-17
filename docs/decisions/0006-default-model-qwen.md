# 0006: Default model is qwen2.5:7b

**Date:** 2026-12-17 · **Status:** accepted · **Replaces:** the model choice in 0002

## Decision
`LUCY_MODEL` defaults to `qwen2.5:7b` (still local, via Ollama). llama3.2 stays
available with `LUCY_MODEL=llama3.2:latest`.

## Why
Same Phase 3 memory script on both models (see docs/learn/phase-3-memory.md):
qwen2.5 saved separate facts, answered recall questions without junk writes,
refused to store a PIN, handled corrections with forget + remember, and made no
tool call for "Hi". llama3.2 failed most of these. From Phase 5 on, tool calls have
real side effects, so tool reliability matters more than speed.

## Trade-offs
- ~4.7 GB vs 2.0 GB, more RAM, slower replies (first call in the memory test: ~16 s
  including model load vs ~3 s).
- Keep checking models with the live tests (`uv run pytest -m live`) and, from
  Phase 8, with evals.
