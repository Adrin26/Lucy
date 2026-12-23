"""Phase 8: traces. What happened inside a run, saved on this computer only.

One run of the graph = one TRACE. A trace is a tree of SPANS: every graph node, model call
and tool call, with its input, output, time and tokens. LangChain calls the methods below
(a "callback handler") at the start and end of each one, so Lucy's own code does not change.

Traces hold your messages, notes and facts as plain text. They stay in data/traces.sqlite
(git-ignored) and are deleted after `trace_days`.
"""

import json
import sqlite3
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from langgraph.errors import GraphInterrupt

from lucy.config import Settings, get_settings
from lucy.safety import redact

SCHEMA = """
CREATE TABLE IF NOT EXISTS spans (
    id TEXT PRIMARY KEY,
    trace_id TEXT NOT NULL,
    parent_id TEXT,
    thread_id TEXT,
    kind TEXT NOT NULL,          -- run, node, llm or tool
    name TEXT NOT NULL,
    started REAL NOT NULL,       -- seconds since 1970
    seconds REAL,                -- NULL = never finished (crash, Ctrl+C)
    status TEXT NOT NULL,        -- running, ok, paused (waits for approval) or error
    input TEXT NOT NULL,
    output TEXT NOT NULL DEFAULT '',
    tokens_in INTEGER,
    tokens_out INTEGER
);
CREATE INDEX IF NOT EXISTS spans_trace ON spans (trace_id);
CREATE INDEX IF NOT EXISTS spans_started ON spans (started);
"""
# One field of one span. Long enough for a full prompt, short enough to stop a runaway.
MAX_CHARS = 40_000


def _plain(value):
    """Anything LangChain passes around -> something json can write."""
    if isinstance(value, BaseMessage):
        out = {"role": value.type, "content": value.content}
        if calls := getattr(value, "tool_calls", None):
            out["tool_calls"] = [{"name": c["name"], "args": c["args"]} for c in calls]
        return out
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    if value is None or isinstance(value, str | int | float | bool):
        return value
    return str(value)


def _text(value) -> str:
    text = value if isinstance(value, str) else json.dumps(_plain(value), ensure_ascii=False)
    text = redact(text, people=False)  # a trace helps to find bugs; it needs no passwords
    return text if len(text) <= MAX_CHARS else text[:MAX_CHARS] + " ...[cut]"


@dataclass
class Span:
    id: str
    trace_id: str
    parent_id: str | None
    thread_id: str | None
    kind: str
    name: str
    started: float
    seconds: float | None
    status: str
    input: str
    output: str
    tokens_in: int | None
    tokens_out: int | None
    children: list["Span"] = field(default_factory=list)


class Tracer(BaseCallbackHandler):
    """Writes spans. A tracing problem must never break a run: LangChain logs an error
    from a handler and goes on (`raise_error` stays False)."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self.lock = threading.Lock()  # LangGraph may run nodes in several threads
        # run id -> (trace id, nearest SAVED span). Internal steps are not saved, so their
        # children must be attached to the saved step above them.
        self.open: dict[str, tuple[str, str | None]] = {}
        self.clock: dict[str, float] = {}
        self.names: dict[str, tuple[str, str]] = {}  # saved span id -> (kind, name)

        self.waiting: set[str] = set()  # traces that stopped for an approval

    # ---------- writing ----------

    def _start(self, run_id, parent_id, kind, name, value, metadata) -> None:
        run_id, parent_id = str(run_id), str(parent_id) if parent_id else None
        with self.lock:
            trace_id, parent = self.open.get(parent_id, (run_id, None))
            # Not saved: internal steps, and a step that only wraps itself (a specialist
            # graph inside the node of the same name, an MCP tool inside its sync wrapper).
            if kind is None or self.names.get(parent) == (kind, name):
                self.open[run_id] = (trace_id, parent)
                return
            self.open[run_id] = (trace_id, run_id)
            self.names[run_id] = (kind, name)
            self.clock[run_id] = time.perf_counter()
            self.conn.execute(
                "INSERT OR REPLACE INTO spans (id, trace_id, parent_id, thread_id, kind, name,"
                " started, status, input) VALUES (?, ?, ?, ?, ?, ?, ?, 'running', ?)",
                (
                    run_id,
                    trace_id,
                    parent,
                    (metadata or {}).get("thread_id"),
                    kind,
                    name,
                    time.time(),
                    _text(value),
                ),
            )
            self.conn.commit()

    def _end(self, run_id, status, value, tokens=(None, None)) -> None:
        run_id = str(run_id)
        with self.lock:
            self.open.pop(run_id, None)
            self.names.pop(run_id, None)
            started = self.clock.pop(run_id, None)
            if started is None:
                return
            self.conn.execute(
                "UPDATE spans SET seconds = ?, status = ?, output = ?, tokens_in = ?,"
                " tokens_out = ? WHERE id = ?",
                (time.perf_counter() - started, status, _text(value), *tokens, run_id),
            )
            self.conn.commit()

    def _fail(self, error, run_id) -> None:
        # Waiting for approval is an exception inside LangGraph, but not a failure.
        if isinstance(error, GraphInterrupt):
            if entry := self.open.get(str(run_id)):
                self.waiting.add(entry[0])
            self._end(run_id, "paused", "waiting for approval")
        else:
            self._end(run_id, "error", f"{type(error).__name__}: {error}")

    # ---------- what LangChain calls ----------

    def on_chain_start(
        self, serialized, inputs, *, run_id, parent_run_id=None, metadata=None, name=None, **_
    ) -> None:
        node = (metadata or {}).get("langgraph_node")
        # "DateGuard.after_model" and the like run in no time: only noise in a trace.
        is_node = node and node == name and "." not in name
        kind = "run" if parent_run_id is None else "node" if is_node else None
        self._start(run_id, parent_run_id, kind, name or "run", inputs, metadata)

    def on_chain_end(self, outputs, *, run_id, **_) -> None:
        # The run itself ends normally when a step inside it waits for an approval.
        paused = str(run_id) in self.waiting
        self.waiting.discard(str(run_id))
        self._end(run_id, "paused" if paused else "ok", outputs)

    def on_chain_error(self, error, *, run_id, **_) -> None:
        self._fail(error, run_id)

    def on_chat_model_start(
        self, serialized, messages, *, run_id, parent_run_id=None, metadata=None, **_
    ) -> None:
        name = (metadata or {}).get("ls_model_name", "model")
        self._start(run_id, parent_run_id, "llm", name, messages[0], metadata)

    def on_llm_end(self, response, *, run_id, **_) -> None:
        message = response.generations[0][0].message
        usage = getattr(message, "usage_metadata", None) or {}
        tokens = (usage.get("input_tokens"), usage.get("output_tokens"))
        self._end(run_id, "ok", message, tokens)

    def on_llm_error(self, error, *, run_id, **_) -> None:
        self._fail(error, run_id)

    def on_tool_start(
        self, serialized, input_str, *, run_id, parent_run_id=None, metadata=None, **kwargs
    ) -> None:
        name = (serialized or {}).get("name", "tool")
        value = kwargs.get("inputs") or input_str
        self._start(run_id, parent_run_id, "tool", name, value, metadata)

    def on_tool_end(self, output, *, run_id, **_) -> None:
        self._end(run_id, "ok", getattr(output, "content", output))

    def on_tool_error(self, error, *, run_id, **_) -> None:
        self._fail(error, run_id)


class TraceStore:
    """Reading and deleting traces."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self.tracer = Tracer(conn)

    def runs(self, limit: int = 20) -> list[Span]:
        """Newest first."""
        rows = self.conn.execute(
            "SELECT * FROM spans WHERE kind = 'run' ORDER BY started DESC LIMIT ?", (limit,)
        )
        return [Span(*row) for row in rows]

    def spans(self, trace_id: str) -> list[Span]:
        """All spans of one trace, in order. The end of the id is enough
        (the start is the time, so it is the same for runs close together)."""
        ids = self.conn.execute(
            "SELECT DISTINCT trace_id FROM spans WHERE substr(trace_id, ?) = ?",
            (-len(trace_id), trace_id),
        ).fetchall()
        if not trace_id or len(ids) != 1:
            return []
        rows = self.conn.execute(
            "SELECT * FROM spans WHERE trace_id = ? ORDER BY started, rowid", ids[0]
        )
        return [Span(*row) for row in rows]

    def thread_runs(self, thread_id: str) -> list[Span]:
        rows = self.conn.execute(
            "SELECT * FROM spans WHERE kind = 'run' AND thread_id = ? ORDER BY started",
            (thread_id,),
        )
        return [Span(*row) for row in rows]

    def delete_older_than(self, days: int) -> None:
        limit = (datetime.now(UTC) - timedelta(days=days)).timestamp()
        self.conn.execute("DELETE FROM spans WHERE started < ?", (limit,))
        self.conn.commit()

    def delete_thread(self, thread_id: str) -> None:
        self.conn.execute(
            "DELETE FROM spans WHERE trace_id IN"
            " (SELECT trace_id FROM spans WHERE kind = 'run' AND thread_id = ?)",
            (thread_id,),
        )
        self.conn.commit()

    def clear(self) -> int:
        count = self.conn.execute("SELECT count(DISTINCT trace_id) FROM spans").fetchone()[0]
        self.conn.execute("DELETE FROM spans")
        self.conn.commit()
        self.conn.execute("VACUUM")  # really remove the text from the file
        return count

    def stats(self) -> list[dict]:
        """Per step: how often, how slow, how many tokens, how many errors."""
        rows = self.conn.execute(
            "SELECT kind, name, seconds, status, tokens_in, tokens_out FROM spans"
            " WHERE seconds IS NOT NULL AND status != 'paused'"
        ).fetchall()
        groups: dict[tuple[str, str], list] = {}
        for kind, name, *rest in rows:
            groups.setdefault((kind, name), []).append(rest)
        out = []
        for (kind, name), items in groups.items():
            times = sorted(i[0] for i in items)
            out.append(
                {
                    "kind": kind,
                    "name": name,
                    "count": len(items),
                    "p50": times[len(times) // 2],
                    "p95": times[min(len(times) - 1, int(len(times) * 0.95))],
                    "total": sum(times),
                    "errors": sum(i[1] == "error" for i in items),
                    "tokens_in": sum(i[2] or 0 for i in items),
                    "tokens_out": sum(i[3] or 0 for i in items),
                }
            )
        return sorted(out, key=lambda r: r["total"], reverse=True)


def tree(spans: list[Span]) -> Span | None:
    """Link children to parents; returns the root."""
    by_id = {s.id: s for s in spans}
    root = None
    for s in spans:
        s.children = []
    for s in spans:
        if s.parent_id in by_id:
            by_id[s.parent_id].children.append(s)
        elif root is None:
            root = s
    return root


def _short(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def question(run: Span) -> str:
    """The user's message in a root span ('' for a resume after an approval)."""
    try:
        messages = json.loads(run.input)["messages"]
        return str(messages[-1]["content"])
    except (ValueError, KeyError, TypeError, IndexError):
        return ""


def format_tree(root: Span, full: bool = False) -> str:
    """The trace as an indented tree. `full` prints whole inputs and outputs."""
    lines: list[str] = []

    def add(span: Span, depth: int) -> None:
        pad = "  " * depth
        seconds = "  ?  " if span.seconds is None else f"{span.seconds:.2f}s"
        tokens = f"  {span.tokens_in}→{span.tokens_out} tokens" if span.tokens_in else ""
        flag = "" if span.status == "ok" else f"  [{span.status.upper()}]"
        lines.append(f"{pad}{span.kind} {span.name}  {seconds}{tokens}{flag}")
        show = span.kind in ("tool", "llm") or span.status == "error"
        if full and show:
            lines.append(f"{pad}  in : {span.input}")
            lines.append(f"{pad}  out: {span.output}")
        elif show:
            if span.kind == "tool":
                lines.append(f"{pad}  in : {_short(span.input, 110)}")
            lines.append(f"{pad}  out: {_short(span.output, 110)}")
        for child in span.children:
            add(child, depth + 1)

    add(root, 0)
    return "\n".join(lines)


@contextmanager
def open_traces(settings: Settings | None = None) -> Iterator[TraceStore]:
    settings = settings or get_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.data_dir / "traces.sqlite", check_same_thread=False)
    try:
        conn.executescript(SCHEMA)
        store = TraceStore(conn)
        store.delete_older_than(settings.trace_days)
        yield store
    finally:
        conn.close()
