# Lucy: Agentic AI Personal Assistant Roadmap

Goal: by the end, understand the fundamentals of agentic AI, have a production-level
personal assistant, and use good engineering practices throughout.

Each phase adds **one concept** and **one real feature** to the same project, so Lucy
works at every step.

---

## Target architecture

```
            ┌──────────── Interfaces ────────────┐
            │  CLI → Web chat → Telegram / Voice │
            └────────────────┬───────────────────┘
                             │  FastAPI (auth, streaming, rate limits)
                    ┌────────▼─────────┐
                    │  LangGraph agent  │  ← state, checkpoints, human approval
                    │ (supervisor + sub-agents) │
                    └─┬──────┬──────┬───┘
          ┌───────────┘      │      └────────────┐
   ┌──────▼─────┐   ┌────────▼───────┐   ┌───────▼────────┐
   │   Tools    │   │    Memory      │   │   Knowledge    │
   │ native+MCP │   │ short + long   │   │  RAG (docs)    │
   └────────────┘   └────────────────┘   └────────────────┘
          Observability (LangSmith / Langfuse) · Evals · CI/CD
```

---

## Progress tracker

- [x] Phase 0: Foundations
- [x] Phase 1: LangChain basics (notes: docs/learn/phase-1-langchain.md)
- [x] Phase 2: Tools and the first agent (notes: docs/learn/phase-2-tools-and-agents.md)
- [x] Phase 3: Memory (notes: docs/learn/phase-3-memory.md)
- [x] Phase 4: RAG (notes: docs/learn/phase-4-rag.md)
- [x] Phase 5: LangGraph workflows (notes: docs/learn/phase-5-langgraph.md)
- [x] Phase 6: APIs and MCP integrations (notes: docs/learn/phase-6-apis-and-mcp.md; real Google account still to connect)
- [x] Phase 7: Multi-agent (held-out routing 88% at first score, 90% at second: see docs/learn/phase-7-multi-agent.md)
- [x] Phase 8: Evaluation and observability (held-out 85%; local traces instead of Langfuse, own requests still to add: see docs/learn/phase-8-evaluation-and-observability.md)
- [x] Phase 9: Production backend (own retry and fallback instead of LiteLLM; Qdrant instead of pgvector: see docs/learn/phase-9-production-backend.md)
- [x] Phase 10: Interfaces and proactivity (own web page instead of Next.js, Telegram optional; no emails or voice: see docs/learn/phase-10-interfaces-and-proactivity.md)
- [x] Phase 11: Security and hardening (28 attack cases; own rules instead of Guardrails AI: see docs/learn/phase-11-security.md)
- [ ] Phase 12: Deploy and operate

---

## Phase 0: Foundations (1–3 days)
**Goal:** a clean project you will not need to rebuild later.
- **Learn:** how an LLM call works (messages, roles, tokens, temperature, context window), local vs hosted models.
- **Build:** Python 3.12+, `uv`, Git, `.env` + `pydantic-settings`, `ruff`, `pytest`, `pre-commit`.
- **Lucy feature:** one raw call to the local model (`llama3.2` via the `ollama` package, no LangChain), so you see what LangChain hides later.
- **Done when:** `uv run lucy "hello"` prints a reply, tests pass, and no secrets are in Git.

## Phase 1: LangChain basics: a chatbot (3–5 days)
**Goal:** understand the building blocks.
- **Learn:** chat models, prompt templates, LCEL (`prompt | model | parser`), streaming, structured output with Pydantic.
- **Build:** CLI chat loop with a persona system prompt.
- **Lucy feature:** "Summarise this text" and "Turn this into a to-do list", returned as structured JSON.
- **Done when:** you can explain what a Runnable is and swap model providers by changing one line.

## Phase 2: Tools and the first agent (1 week)
**Goal:** the core agent idea: the model picks actions.
- **Learn:** tool calling, the ReAct loop (think → act → observe), why agents fail (loops, wrong tool, bad args).
- **Build:** write the agent loop **by hand** first (~50 lines), then use LangChain's `create_agent`.
- **Lucy tools:** calculator, date/time, web search (Tavily / DuckDuckGo), weather API.
- **Done when:** "What's the weather in KL tomorrow, and should I bring an umbrella?" chains two tools.

## Phase 3: Memory (1 week)
**Goal:** Lucy remembers.
- **Learn:** short-term memory (conversation state), long-term memory (facts about you), summarisation to save tokens.
- **Build:** threads with a checkpointer (SQLite first); long-term `user_profile` store written via a `remember()` tool.
- **Open-source option:** mem0, or LangGraph's built-in store.
- **Done when:** "I prefer meetings after 10am" survives an app restart.

## Phase 4: RAG over your own knowledge (1–2 weeks)
**Goal:** Lucy answers from your documents.
- **Learn:** chunking, embeddings, vector search, hybrid search (BM25 + vectors), reranking, citations.
- **Build:** ingestion pipeline (PDF, notes, Markdown, Obsidian vault) and a retriever tool.
- **Open-source:** Qdrant or Chroma; Ollama embeddings (`nomic-embed-text`, `bge-m3`); Docling / Unstructured for parsing.
- **Done when:** answers cite the source file, and Lucy says "I don't know" when the documents don't contain the answer.

## Phase 5: LangGraph: real agent workflows (2 weeks) ⭐ core phase
**Goal:** move from "an agent" to "an agentic system".
- **Learn:** graphs (nodes, edges, conditional routing), typed state, checkpoints, **human-in-the-loop** (interrupt/approve), retries, time travel.
- **Build:** Lucy as a graph: `router → (chat | research | task | knowledge) → respond`.
  *Built:* `router → general | notes | plan → check → approve → execute → respond`, with a local task list as the first side-effect feature.
- **Lucy feature:** every side-effect action (send email, create event) **stops for your approval**.
- **Done when:** you can draw the graph, resume a paused run, and approve or reject an action.

## Phase 6: Real integrations: APIs and MCP (2 weeks)
**Goal:** Lucy acts in your real tools.
- **Learn:** OAuth2, scopes, least privilege, **MCP** (servers, tools, resources, prompts), native tool vs MCP.
- **Build:**
  - *Consume MCP:* filesystem, GitHub, Google Calendar/Gmail, Notion via `langchain-mcp-adapters`.
  - *Build MCP:* your own MCP server with the Python `mcp` SDK (FastMCP), e.g. "Lucy Tasks", also usable from Claude Desktop / Claude Code.
- **Lucy features:** email read/draft, calendar scheduling, tasks, notes.
  *Built:* MCP client and server, local calendar, approval on every app write; tested with the official filesystem server.
  *Still open:* Google Calendar and Gmail (OAuth2), GitHub, Notion.
- **Done when:** "Find a free slot Thursday and book 30 min with Ali" works end to end, with approval.

## Phase 7: Multi-agent architecture (1–2 weeks)
**Goal:** scale responsibilities without one giant prompt.
- **Learn:** supervisor pattern, handoffs, sub-agents as tools, context isolation, when multi-agent is **not** worth it.
- **Build:** supervisor + specialists: Scheduler, Researcher, Inbox, Knowledge, each with its own tools and prompt.
- **Done when:** each specialist is testable alone and routing is ≥90% correct on your test set.

## Phase 8: Evaluation and observability (1–2 weeks) ⭐ hobby vs production
**Goal:** know when Lucy gets better or worse.
- **Learn:** tracing, golden datasets, LLM-as-judge, trajectory evals (right tools?), RAG metrics (faithfulness, context recall).
- **Build:** traces in LangSmith or Langfuse (open-source, self-hostable); 50–100 real requests as an eval set; run in CI with pytest + DeepEval / Ragas.
- **Done when:** every prompt/model change shows an eval score diff before merge.

## Phase 9: Production backend (2 weeks)
**Goal:** a real service, not a script.
- **Build:** FastAPI with streaming (SSE / WebSocket), JWT auth, Postgres (checkpoints, store, optional pgvector), Redis (cache, rate limits), background jobs, Docker + docker-compose.
- **Practices:** structured logs, retries with backoff, timeouts on every tool, idempotent actions, cost tracking per request, model fallback via LiteLLM.
- **Done when:** `docker compose up` runs the stack and survives a model API outage.

## Phase 10: Interfaces and proactivity (1–2 weeks)
**Goal:** pleasant to use, and Lucy starts actions on its own.
- **Build:** web UI (Next.js + shadcn/ui, or Chainlit / Open WebUI), Telegram or WhatsApp bot, optional voice (Whisper STT, Piper / ElevenLabs TTS).
- **Proactive:** scheduled morning briefing (calendar, weather, top emails, tasks), reminders, follow-ups.
- **Done when:** Lucy sends a useful briefing every morning without a prompt.

## Phase 11: Security, safety and hardening (ongoing; formal pass ~1 week)
- **Prompt injection:** tool and web output is data; retrieved content never triggers side-effect tools without approval.
- **Permissions:** per-tool allowlists, read/write separation, approval gates, audit log of every action.
- **Secrets:** vault or env only, never in prompts; PII redaction in logs; PDPA compliance if you handle others' data.
- **Guardrails:** input/output validation (Guardrails AI / NeMo Guardrails optional), max iterations, budget caps.
- **Red-team:** add attack cases to the eval set.

## Phase 12: Deploy and operate
- Deploy: VPS, Fly.io, Railway, AWS ECS / GCP Cloud Run, or LangGraph Platform.
- CI/CD (GitHub Actions): lint → tests → evals → build → deploy.
- Monitoring: errors (Sentry), latency, daily cost, eval drift. Version your prompts.

---

## Add-on menu

| Add-on | Phase | Options |
|---|---|---|
| Local / private LLM | 1+ | Ollama, vLLM, Llama / Qwen / Mistral models |
| Model routing / fallback | 9 | LiteLLM, OpenRouter |
| Vector DB | 4 | Qdrant, Chroma, pgvector, Weaviate |
| Long-term memory | 3 | mem0, Zep, LangGraph Store |
| MCP servers | 6 | Filesystem, GitHub, Google Workspace, Notion, Slack, your own |
| Browser automation | 7 | Playwright, browser-use |
| Code execution | 7 | E2B, Docker sandbox |
| Observability | 8 | LangSmith, Langfuse, Arize Phoenix |
| Evals | 8 | DeepEval, Ragas, promptfoo |
| Voice | 10 | Whisper / faster-whisper, Piper, LiveKit |
| UI | 10 | Open WebUI, Chainlit, Next.js + Vercel AI SDK |

## Good practices (every phase)
1. Simplest thing first: chain before agent, one agent before many.
2. Every phase ships something usable; use Lucy daily from Phase 2. Daily use gives your best eval cases.
3. Tests from day one: unit tests for tools (no LLM) + eval cases for agent behaviour.
4. Prompts live in versioned files, not inline strings.
5. Type everything (Pydantic for tool inputs, state, outputs).
6. Approval before any side effect.
7. Track cost and latency from Phase 2.
8. Keep a decision log (`docs/decisions/`) of *why* you chose each tool.

## Target repo layout
```
lucy/
├── src/lucy/
│   ├── config.py          # settings
│   ├── llm/               # model factory, fallbacks
│   ├── tools/             # native tools (one file each)
│   ├── mcp/               # MCP client config + own MCP server
│   ├── memory/            # checkpointer, long-term store
│   ├── rag/               # ingest, retriever
│   ├── agents/            # graphs, supervisor, specialists
│   ├── prompts/           # versioned prompt files
│   └── api/               # FastAPI app
├── evals/                 # datasets + eval runners
├── tests/
├── docker-compose.yml
└── docs/decisions/        # ADRs
```

**Timeline:** ~3–4 months part-time. Phases 0–5 (~6 weeks) teach the fundamentals;
6–8 make Lucy useful and measurable; 9–12 make it production-grade.
