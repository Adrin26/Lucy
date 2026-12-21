# 0009: Connected apps over MCP, with approval on every write (Phase 6)

**Date:** 2026-12-18 · **Status:** accepted

## Decision
- Lucy is an MCP **client** (`mcp/client.py`) and an MCP **server** (`mcp/server.py`: calendar, tasks).
- New route `apps`: an agent loop over the tools of all connected servers.
- `mcp.json` (git-ignored) lists the servers and the policy: each tool is `read` (runs freely)
  or `write` (waits for approval). Everything else is hidden.
- Approval is LangChain's `HumanInTheLoopMiddleware`, built from the same list as the tools.
- The calendar is local (SQLite). Google Calendar is not connected yet: it needs an OAuth
  client that only the account owner can create.
- The route label `action` is now `tasks`. The router also sees Lucy's previous reply.

## Why
- **Policy in our config, not the server's hints.** The MCP specification says clients must
  treat tool annotations as untrusted unless the server is trusted.
- **An agent loop, not the Phase 5 workflow.** The steps are not known in advance (find, then
  book), and the tools belong to other people. Approval is still enforced by code.
- **Own calendar over MCP, not a direct import.** It is the smallest real test of both sides,
  and replacing it with another calendar server is a config change.
- **Three more middlewares**, each for a failure measured on qwen2.5:7b: `DateGuard`,
  `ActInsteadOfAsking`, `Receipts`. See docs/learn/phase-6-apis-and-mcp.md.

## Trade-offs
- Each `lucy assistant` start also starts the servers (about 1 second for the calendar).
- One answer (y / n / change) covers all writes the model proposes together.
- App writes have no operation key, unlike tasks, so the `apps` node is never retried. A
  failed write is reported as "unknown". The calendar refuses double booking.
- `ActInsteadOfAsking` and `Receipts` find offers and claims with English patterns.
- Reads are not approved. A read tool on a remote server can still send data out in its
  arguments, so list only read tools you would let run unseen.
