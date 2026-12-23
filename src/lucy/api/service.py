"""What the service does, without HTTP: users' open Lucys, runs, limits and usage.

A run (one message or one approval) goes through:  begin() -> work() on a run thread
- begin() checks everything that has its own HTTP status: limits, the lock, a pending approval.
- work() runs the graph and always returns a result; it never raises.
"""

import hashlib
import json
import logging
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from datetime import time as clock_time
from types import SimpleNamespace

import httpx
from langchain_core.callbacks import BaseCallbackHandler

from lucy.api.limits import Busy, open_limits
from lucy.api.users import Users
from lucy.assemble import open_lucy
from lucy.audit import clean_audit
from lucy.briefing import Inbox, day_events, tick, user_data, write_briefing
from lucy.config import Settings
from lucy.dates import local_now
from lucy.db import connect
from lucy.graph.run import carry_on, pending_approval, resume, send, unfinished
from lucy.jobs import Jobs, work
from lucy.knowledge.index import open_knowledge
from lucy.llm.models import get_chat_model
from lucy.tasks.store import TaskAction
from lucy.telegram import Links, start_bot

log = logging.getLogger("lucy.service")

SCHEMA = """
CREATE TABLE IF NOT EXISTS threads (
    user_id TEXT NOT NULL, name TEXT NOT NULL, used TEXT NOT NULL,
    PRIMARY KEY (user_id, name)
);
CREATE TABLE IF NOT EXISTS usage (
    user_id TEXT NOT NULL, day TEXT NOT NULL,
    runs INTEGER NOT NULL, tokens_in INTEGER NOT NULL, tokens_out INTEGER NOT NULL,
    PRIMARY KEY (user_id, day)
);
CREATE TABLE IF NOT EXISTS replies (
    user_id TEXT NOT NULL, key TEXT NOT NULL,
    request TEXT NOT NULL, reply TEXT NOT NULL, created REAL NOT NULL,
    PRIMARY KEY (user_id, key)
);
CREATE TABLE IF NOT EXISTS titles (
    user_id TEXT NOT NULL, name TEXT NOT NULL, title TEXT NOT NULL,
    PRIMARY KEY (user_id, name)
);
"""
KEEP_REPLIES = 86400.0
REOPEN_AFTER = 60.0  # do not try a broken app more often than this


class Problem(Exception):
    """Refused, with an HTTP status and a text that is safe to show."""

    def __init__(self, status: int, code: str, message: str, wait: int | None = None):
        super().__init__(message)
        self.status, self.code, self.message, self.wait = status, code, message, wait

    def body(self) -> dict:
        return {"error": self.code, "message": self.message}


class RunTimeout(Exception):
    pass


# ---------- one open Lucy per user ----------


def settings_for(settings: Settings, user: str) -> Settings:
    """Everything of a user is in a folder of their own. The owner (LUCY_USER_ID) keeps the
    data and the connected apps of the command line; mcp.json holds the owner's accounts, so
    nobody else may use them."""
    if user == settings.user_id:
        return settings
    folder = settings.data_dir / "users" / user
    return settings.model_copy(
        update={"user_id": user, "data_dir": folder, "mcp_config": folder / "mcp.json"}
    )


@dataclass
class _Open:
    lock: threading.Lock = field(default_factory=threading.Lock)
    lucy: SimpleNamespace | None = None
    context: object = None
    users: int = 0  # runs that use it now
    used: int = 0  # a higher number = used later
    opened: float = 0.0

    def close(self) -> None:
        context, self.context, self.lucy = self.context, None, None
        if context:
            context.__exit__(None, None, None)

    def broken(self) -> bool:
        return any(a.error for a in self.lucy.apps) and time.monotonic() - self.opened > (
            REOPEN_AFTER
        )


class Lucys:
    """Opening a Lucy takes seconds (a calendar process), so they stay open. When there are
    too many, the one that was not used for the longest time is closed."""

    def __init__(self, settings: Settings, shared, opener: Callable = open_lucy):
        self.settings, self.shared, self.opener = settings, shared, opener
        self.mutex = threading.Lock()
        self.open: dict[str, _Open] = {}
        self.count = 0  # not a clock: two uses can be in the same tick

    @contextmanager
    def use(self, user: str) -> Iterator[SimpleNamespace]:
        with self.mutex:
            entry = self.open.setdefault(user, _Open())
            entry.users += 1
        try:
            with entry.lock:  # one thread opens it; the others wait
                if entry.lucy and entry.users == 1 and entry.broken():
                    entry.close()
                if entry.lucy is None:
                    self._make_room(user)
                    context = self.opener(settings_for(self.settings, user), shared=self.shared)
                    entry.lucy, entry.context = context.__enter__(), context
                    entry.opened = time.monotonic()
            yield entry.lucy
        finally:
            with self.mutex:
                entry.users -= 1
                self.count += 1
                entry.used = self.count

    def _make_room(self, user: str) -> None:
        with self.mutex:
            idle = sorted(
                (e.used, name) for name, e in self.open.items() if e.users == 0 and name != user
            )
            too_many = len(self.open) - self.settings.max_open_users
            # Closed inside the mutex: the same user must not open a second one meanwhile.
            for _, name in idle[: max(0, too_many)]:
                self.open.pop(name).close()

    def close(self) -> None:
        for entry in self.open.values():
            entry.close()
        self.open.clear()


# ---------- background jobs ----------


def notes_folder(settings: Settings, user: str):
    return settings_for(settings, user).data_dir / "notes"


def _event(e) -> dict:
    return {
        "id": e.id,
        "title": e.title,
        "start": e.start.isoformat(timespec="minutes"),
        "end": e.end.isoformat(timespec="minutes"),
        "attendees": e.attendees,
    }


def _ingest(kb, folder) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    r = kb.ingest(folder)
    return f"{len(r.added)} added, {len(r.updated)} updated, {len(r.removed)} removed"


def ingest_alone(settings: Settings, user: str) -> str:
    """For the worker process: it opens the index of this user itself."""
    with open_knowledge(settings_for(settings, user)) as kb:
        return _ingest(kb, notes_folder(settings, user))


def brief(settings: Settings, db, job) -> str:
    """Write one briefing. Safe to repeat: the key exists once."""
    mine = settings_for(settings, job.user_id)
    inbox = Inbox(db)
    if inbox.has(job.user_id, job.data["key"]):
        return "sent before"
    text = write_briefing(mine, inbox.preferences(job.user_id), get_chat_model(mine), db)
    inbox.add(job.user_id, job.data["key"], "briefing", text)
    return "sent"


def job_handlers(settings: Settings, db, ingest: Callable) -> dict:
    return {"ingest": ingest, "briefing": lambda job: brief(settings, db, job)}


def ticker(settings: Settings, db, users: Users, jobs: Jobs) -> Callable[[], None]:
    inbox = Inbox(db)

    def now() -> None:
        inbox.clean()
        clean_audit(db)
        tick(users.names(), inbox, jobs, lambda u: settings_for(settings, u), db)

    return now


# ---------- deleting a user ----------


def delete_user(settings: Settings, db, user: str) -> None:
    """Everything about one person: a right they have (PDPA, GDPR). Backups are yours to clean.
    Stop the service first: it may have this user's files open."""
    import shutil

    from lucy.memory import long_term
    from lucy.memory.storage import open_memory
    from lucy.tracing import open_traces

    if user == settings.user_id:
        raise ValueError("this is the owner: their data is also the data of the command line")
    Service.tables(db)
    mine = settings_for(settings, user)
    names = [r["name"] for r in db.execute("SELECT name FROM threads WHERE user_id = ?", (user,))]
    tables = ["threads", "titles", "usage", "replies", "preferences", "notices", "jobs"]
    tables += ["telegram_links", "telegram_codes"]
    if settings.database_url:  # with SQLite, all this is in the user's own folder
        with open_memory(settings) as memory, open_traces(settings) as traces:
            for name in names:
                memory.checkpointer.delete_thread(f"{user}:{name}")
                traces.delete_thread(f"{user}:{name}")
            long_term.clear_facts(memory.store, user)
        with user_data(mine, db):
            tables += ["tasks", "events", "audit"]
        if settings.qdrant_url:
            with open_knowledge(mine) as kb:
                kb.client.delete_collection(kb.collection)
    if mine.data_dir.exists():
        shutil.rmtree(mine.data_dir)
    # The login last: if something above fails, the owner can run it again.
    with db.transaction():
        for table in tables:
            db.execute(f"DELETE FROM {table} WHERE user_id = ?", (user,))
        db.execute("DELETE FROM users WHERE id = ?", (user,))


# ---------- runs ----------


class TokenCounter(BaseCallbackHandler):
    def __init__(self):
        self.tokens_in = self.tokens_out = 0
        self.lock = threading.Lock()

    def on_llm_end(self, response, **_) -> None:
        for batch in response.generations:
            for g in batch:
                if used := getattr(getattr(g, "message", None), "usage_metadata", None):
                    with self.lock:
                        self.tokens_in += used["input_tokens"]
                        self.tokens_out += used["output_tokens"]


@dataclass
class Run:
    user: str
    thread: str
    body: dict  # {"text": ...} or {"decision": ..., "feedback": ..., "id": ...}
    key: str | None = None
    saved: dict | None = None  # the reply, if this key was answered before
    held: object = None  # the lock of the conversation

    @property
    def thread_id(self) -> str:
        return f"{self.user}:{self.thread}"  # a user name never contains ":"

    @property
    def digest(self) -> str:
        text = json.dumps([self.thread, self.body], sort_keys=True)
        return hashlib.sha256(text.encode()).hexdigest()


def approval_id(approval: dict) -> str:
    """The user approves exactly this list. After a change there is a new list and a new id,
    so an old "yes" that arrives twice cannot approve something they never saw."""
    return hashlib.sha256(json.dumps(approval["actions"]).encode()).hexdigest()[:12]


def _today() -> str:
    return datetime.now(UTC).date().isoformat()


class Service:
    def __init__(self, settings: Settings, opener: Callable = open_lucy):
        self.settings = settings
        self.stop = threading.Event()
        self.db = connect(settings)
        self.users, self.jobs, self.inbox, self.links = self.tables(self.db)
        self.limits = open_limits(settings)
        self._shared = self._open_shared() if settings.database_url else None
        self.lucys = Lucys(settings, self._shared, opener)
        self.pool = ThreadPoolExecutor(settings.max_runs, thread_name_prefix="run")
        self.waiting, self.mutex = 0, threading.Lock()
        self.worker = self.bot = None
        if settings.telegram_token and not settings.database_url:
            self.bot = start_bot(self)  # with Postgres, `lucy telegram` is its own process
        if not (settings.database_url and settings.qdrant_url):
            # The embedded index allows one process, so this one does the jobs too.
            handlers = job_handlers(settings, self.db, self._ingest)
            clock = ticker(settings, self.db, self.users, self.jobs)
            self.worker = threading.Thread(
                target=work,
                args=(self.jobs, handlers, self.stop),
                kwargs={"tick": clock},
                daemon=True,
            )
            self.worker.start()

    @staticmethod
    def tables(db) -> tuple:
        db.create(SCHEMA)
        return Users(db), Jobs(db), Inbox(db), Links(db)

    def _open_shared(self) -> SimpleNamespace:
        from lucy.memory.storage import open_memory
        from lucy.tracing import open_traces

        self._contexts = [open_memory(self.settings), open_traces(self.settings)]
        memory, traces = (c.__enter__() for c in self._contexts)
        return SimpleNamespace(memory=memory, traces=traces, db=self.db)

    def close(self) -> None:
        self.stop.set()
        if self.bot:
            self.bot.join(timeout=40)
        self.pool.shutdown(wait=True)  # finish the answers that are running
        if self.worker:
            self.worker.join(timeout=30)
        self.lucys.close()
        if self._shared:
            for context in self._contexts:
                context.__exit__(None, None, None)
        self.db.close()

    def _ingest(self, job) -> str:
        with self.lucys.use(job.user_id) as lucy:
            return _ingest(lucy.kb, notes_folder(self.settings, job.user_id))

    # ---------- before the run ----------

    def begin(self, run: Run) -> None:
        """Check the limits and take the conversation. Raises Problem."""
        if wait := self.limits.hit(f"run:{run.user}", self.settings.requests_per_minute, 60):
            raise Problem(429, "too_many_requests", "Too many messages. Wait a little.", wait)
        if sum(self.usage(run.user)[k] for k in ("tokens_in", "tokens_out")) >= (
            self.settings.tokens_per_day
        ):
            raise Problem(429, "daily_limit", "You used all tokens for today.", 3600)
        with self.mutex:  # a short queue; a long one only gives everybody a timeout
            if self.waiting >= 4 * self.settings.max_runs:
                raise Problem(503, "busy", "Lucy is busy. Try again soon.", 10)
            self.waiting += 1
        try:
            lock = self.limits.lock(run.thread_id)
            try:
                lock.__enter__()
            except Busy:
                raise Problem(
                    409, "thread_busy", "This conversation is still working on a message.", 5
                ) from None
            run.held = lock
            run.saved = self._saved(run)
            if run.saved is None:
                self._check_approval(run)
        except BaseException:
            self._end(run)
            raise

    def _end(self, run: Run) -> None:
        with self.mutex:
            self.waiting -= 1
        if run.held:
            run.held.__exit__(None, None, None)

    def _saved(self, run: Run) -> dict | None:
        """Idempotency: the same key again gets the first reply, and nothing runs."""
        if not run.key:
            return None
        row = self.db.execute(
            "SELECT request, reply FROM replies WHERE user_id = ? AND key = ?", (run.user, run.key)
        ).fetchone()
        if row and row["request"] != run.digest:
            raise Problem(422, "key_reused", "This Idempotency-Key belongs to another request.")
        return json.loads(row["reply"]) if row else None

    def _check_approval(self, run: Run) -> None:
        with self.lucys.use(run.user) as lucy:
            pending = pending_approval(lucy.graph, run.thread_id)
        if "text" in run.body and pending:
            raise Problem(409, "approval_needed", "Answer the open approval first.")
        if "decision" in run.body and not pending:
            raise Problem(409, "no_approval", "There is nothing to approve here.")
        if "decision" in run.body and run.body["id"] != approval_id(pending):
            raise Problem(409, "approval_changed", "The list has changed. Read it again.")

    # ---------- the run ----------

    def work(self, run: Run, on_step: Callable[[str], None] = lambda name: None) -> dict:
        """Returns {"answer"|"approval"...} or {"error", "message", "status"}."""
        start, counter = time.monotonic(), TokenCounter()
        error = ""
        try:
            if run.saved is not None:
                return run.saved | {"repeated": True}

            def step(name: str) -> None:
                on_step(name)
                if time.monotonic() - start > self.settings.run_timeout:
                    raise RunTimeout

            with self.lucys.use(run.user) as lucy:
                turn = self._turn(lucy.graph.with_config(callbacks=[counter]), run, step)
            reply = {"answer": turn.answer, "approval": None, "tools": turn.tools}
            if turn.approval:
                reply["approval"] = {
                    "id": approval_id(turn.approval),
                    "actions": turn.approval["actions"],
                }
            self._save(run, reply)
            return reply
        except Exception as e:  # noqa: BLE001 - the user gets a clear text, the log the details
            error = type(e).__name__
            return self._failure(e)
        finally:
            self._end(run)
            if run.saved is None:
                self._count(run, counter)
                log.info(
                    "run finished",
                    extra={
                        "user": run.user,
                        "ok": not error,
                        "failed_with": error,
                        "tokens_in": counter.tokens_in,
                        "tokens_out": counter.tokens_out,
                        "ms": round(1000 * (time.monotonic() - start)),
                    },
                )

    @staticmethod
    def _turn(graph, run: Run, step):
        who = {"thread_id": run.thread_id, "user_id": run.user, "on_node": step}
        if "decision" in run.body:
            return resume(graph, {k: v for k, v in run.body.items() if k != "id"}, **who)
        if unfinished(graph, run.thread_id) == run.body["text"]:
            return carry_on(graph, **who)  # the same message again: go on where it stopped
        return send(graph, run.body["text"], **who)

    @staticmethod
    def _failure(e: Exception) -> dict:
        if isinstance(e, RunTimeout):
            return {
                "status": 504,
                "error": "timeout",
                "message": "That took too long. Send the message again to continue.",
            }
        if isinstance(e, ConnectionError | httpx.TransportError):
            log.warning("model offline", extra={"failed_with": type(e).__name__})
            return {
                "status": 503,
                "error": "model_offline",
                "message": "My language model is not available now. Your message is saved: "
                "send it again in a minute.",
            }
        log.error("run failed", exc_info=e)
        return {"status": 500, "error": "internal", "message": "Something went wrong."}

    # ---------- records ----------

    def _save(self, run: Run, reply: dict) -> None:
        now = datetime.now(UTC).isoformat(timespec="seconds")
        self.db.execute(
            "INSERT INTO threads (user_id, name, used) VALUES (?, ?, ?)"
            " ON CONFLICT (user_id, name) DO UPDATE SET used = excluded.used",
            (run.user, run.thread, now),
        )
        if "text" in run.body:  # the first message names the conversation
            title = " ".join(run.body["text"].split())[:80]
            self.db.execute(
                "INSERT INTO titles (user_id, name, title) VALUES (?, ?, ?)"
                " ON CONFLICT (user_id, name) DO NOTHING",
                (run.user, run.thread, title),
            )
        if run.key:
            self.db.execute("DELETE FROM replies WHERE created < ?", (time.time() - KEEP_REPLIES,))
            self.db.execute(
                "INSERT INTO replies (user_id, key, request, reply, created)"
                " VALUES (?, ?, ?, ?, ?)",
                (run.user, run.key, run.digest, json.dumps(reply), time.time()),
            )

    def _count(self, run: Run, counter: TokenCounter) -> None:
        try:
            self.db.execute(
                "INSERT INTO usage (user_id, day, runs, tokens_in, tokens_out)"
                " VALUES (?, ?, 1, ?, ?) ON CONFLICT (user_id, day) DO UPDATE SET"
                " runs = usage.runs + 1, tokens_in = usage.tokens_in + excluded.tokens_in,"
                " tokens_out = usage.tokens_out + excluded.tokens_out",
                (run.user, _today(), counter.tokens_in, counter.tokens_out),
            )
        except Exception as e:  # noqa: BLE001 - the answer is more important than the count
            log.error("usage not saved", extra={"failed_with": type(e).__name__})

    def usage(self, user: str) -> dict:
        row = self.db.execute(
            "SELECT * FROM usage WHERE user_id = ? AND day = ?", (user, _today())
        ).fetchone()
        names = ("runs", "tokens_in", "tokens_out")
        used = {n: row[n] if row else 0 for n in names}
        return used | {"tokens_per_day": self.settings.tokens_per_day}

    # ---------- conversations ----------

    def threads(self, user: str) -> list[dict]:
        rows = self.db.execute(
            "SELECT t.name, t.used, COALESCE(n.title, t.name) AS title FROM threads t"
            " LEFT JOIN titles n ON n.user_id = t.user_id AND n.name = t.name"
            " WHERE t.user_id = ? ORDER BY t.used DESC LIMIT 200",
            (user,),
        )
        return [{"name": r["name"], "used": r["used"], "title": r["title"]} for r in rows]

    def today(self, user: str) -> dict:
        now = local_now()
        with user_data(settings_for(self.settings, user), self.db) as (calendar, tasks):
            events, open_ones = day_events(calendar, now.date()), tasks.list_tasks()
        return {
            "now": now.isoformat(timespec="minutes"),
            "events": [_event(e) for e in events],
            "tasks": [{"id": t.id, "title": t.title, "due": t.due} for t in open_ones],
        }

    def calendar(self, user: str, start: date, days: int) -> dict:
        begin = datetime.combine(start, clock_time())
        with user_data(settings_for(self.settings, user), self.db) as (calendar, _):
            events = calendar.between(begin, begin + timedelta(days=days))
        now = local_now().isoformat(timespec="minutes")
        return {"now": now, "events": [_event(e) for e in events]}

    def finish_task(self, user: str, task: int) -> bool:
        """The user ticked it on the page. That IS the approval, so nobody asks again."""
        with user_data(settings_for(self.settings, user), self.db) as (_, tasks):
            action = TaskAction(kind="complete", task_id=task)
            return tasks.apply(action, f"page {uuid.uuid4().hex}")["ok"]

    def activity(self, user: str) -> list[dict]:
        with user_data(settings_for(self.settings, user), self.db) as (_, tasks):
            return tasks.audit.recent()

    def read_thread(self, user: str, thread: str) -> dict:
        thread_id = f"{user}:{thread}"
        with self.lucys.use(user) as lucy:
            state = lucy.graph.get_state({"configurable": {"thread_id": thread_id}})
            pending = pending_approval(lucy.graph, thread_id)
        roles = {"human": "user", "ai": "lucy"}
        messages = [
            {"from": roles[m.type], "text": str(m.content)}
            for m in state.values.get("messages", [])
            if m.type in roles and m.content
        ]
        approval = pending and {"id": approval_id(pending), "actions": pending["actions"]}
        return {"messages": messages, "approval": approval}

    def delete_thread(self, user: str, thread: str) -> None:
        thread_id = f"{user}:{thread}"
        try:
            with self.limits.lock(thread_id), self.lucys.use(user) as lucy:
                lucy.memory.checkpointer.delete_thread(thread_id)
                lucy.traces.delete_thread(thread_id)  # they hold the same text
                for table in ("threads", "titles"):
                    self.db.execute(
                        f"DELETE FROM {table} WHERE user_id = ? AND name = ?", (user, thread)
                    )
                # Saved replies hold the text too, and do not name their conversation.
                self.db.execute("DELETE FROM replies WHERE user_id = ?", (user,))
        except Busy:
            raise Problem(409, "thread_busy", "This conversation is still working.", 5) from None

    # ---------- health ----------

    def health(self) -> dict[str, bool]:
        def works(check: Callable) -> bool:
            try:
                check()
                return True
            except Exception:  # noqa: BLE001
                return False

        def model() -> None:
            httpx.get(f"{self.settings.ollama_host}/api/version", timeout=2).raise_for_status()

        return {
            "database": works(lambda: self.db.execute("SELECT 1")),
            "limits": works(self.limits.ping),
            "model": works(model),
        }
