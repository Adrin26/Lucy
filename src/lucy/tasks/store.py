"""Tasks and reminders in SQLite (data/lucy.sqlite, table `tasks`).

Every change goes through `apply()` with an operation key. If the same key is
applied twice (a retry after a crash, a replayed graph step), the second call
returns the saved result and changes nothing. That is idempotency: safe to retry.
"""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from lucy.audit import Audit
from lucy.config import Settings, get_settings
from lucy.db import open_db

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    title TEXT NOT NULL,
    due TEXT,
    remind_on TEXT,
    status TEXT NOT NULL DEFAULT 'open',
    created TEXT NOT NULL,
    completed TEXT
);
CREATE TABLE IF NOT EXISTS applied_ops (
    op_key TEXT PRIMARY KEY,
    result TEXT NOT NULL,
    applied TEXT NOT NULL
);
"""


class TaskAction(BaseModel):
    """One change to the task list, proposed by the model and approved by the user."""

    kind: Literal["create", "complete", "delete", "update"] = Field(
        description="create a new task, complete or delete an existing one, or update one"
    )
    task_id: int | None = Field(
        default=None,
        description="id of an EXISTING task (complete, delete, update). null for create.",
    )
    title: str | None = Field(
        default=None, description="task title, starting with a verb (create, update)"
    )
    due: date | None = Field(default=None, description="due date YYYY-MM-DD, null if none given")
    remind_on: date | None = Field(
        default=None, description="date to remind the user YYYY-MM-DD, null if not asked for"
    )

    @model_validator(mode="after")
    def _check_fields(self):
        if self.kind == "create" and not (self.title or "").strip():
            raise ValueError("create needs a title")
        if self.kind != "create" and self.task_id is None:
            raise ValueError(f"{self.kind} needs the task_id of an existing task")
        return self


@dataclass
class Task:
    id: int
    title: str
    due: str | None
    remind_on: str | None
    status: str
    created: str
    completed: str | None


def describe(action: TaskAction, tasks: dict[int, "Task"] | None = None) -> str:
    """One readable line, shown to the user before they approve."""
    tasks = tasks or {}
    name = action.title or (tasks[action.task_id].title if action.task_id in tasks else "?")
    when = "".join(
        [
            f", due {action.due:%a %d %b %Y}" if action.due else "",
            f", remind me {action.remind_on:%a %d %b %Y}" if action.remind_on else "",
        ]
    )
    return {
        "create": f'Create task "{name}"{when}',
        "complete": f'Mark task #{action.task_id} "{name}" as done',
        "delete": f'Delete task #{action.task_id} "{name}"',
        "update": f'Update task #{action.task_id} "{name}"{when}',
    }[action.kind]


def _task(row) -> Task:
    data = dict(row)
    data.pop("user_id", None)
    return Task(**data)


class TaskStore:
    def __init__(self, db, user_id: str):
        self.db, self.user_id = db, user_id
        db.create(_SCHEMA)
        self.audit = Audit(db, user_id)

    # ---------- read (safe, no approval needed) ----------

    def list_tasks(self, include_done: bool = False) -> list[Task]:
        sql = "SELECT * FROM tasks WHERE user_id = ?"
        if not include_done:
            sql += " AND status = 'open'"
        sql += " ORDER BY COALESCE(due, '9999-12-31'), id"
        return [_task(r) for r in self.db.execute(sql, (self.user_id,))]

    def get(self, task_id: int) -> Task | None:
        row = self.db.execute(
            "SELECT * FROM tasks WHERE id = ? AND user_id = ?", (task_id, self.user_id)
        ).fetchone()
        return _task(row) if row else None

    def reminders_due(self, today: date) -> list[Task]:
        return [t for t in self.list_tasks() if t.remind_on and t.remind_on <= today.isoformat()]

    # ---------- write (only after approval) ----------

    def apply(self, action: TaskAction, op_key: str) -> dict:
        """Apply one action exactly once per op_key. Returns what happened."""
        now = datetime.now(UTC).isoformat(timespec="seconds")
        # One transaction: the check, the change and its record. The same key in another
        # process waits here, then finds the record.
        with self.db.transaction(op_key):
            done = self.db.execute(
                "SELECT result FROM applied_ops WHERE op_key = ?", (op_key,)
            ).fetchone()
            if done:
                return json.loads(done["result"]) | {"replayed": True}
            before = {t.id: t for t in self.list_tasks(include_done=True)}
            result = self._apply(action, now)
            # In the same transaction: no change without its line, and no line without a change.
            by = " (you, on the page)" if op_key.startswith("page ") else ""
            self.audit.add(describe(action, before) + by, result.get("error") or "done")
            self.db.execute(
                "INSERT INTO applied_ops (op_key, result, applied) VALUES (?, ?, ?)",
                (op_key, json.dumps(result), now),
            )
        return result

    def _apply(self, a: TaskAction, now: str) -> dict:
        due = a.due.isoformat() if a.due else None
        remind = a.remind_on.isoformat() if a.remind_on else None
        if a.kind == "create":
            cur = self.db.execute(
                "INSERT INTO tasks (user_id, title, due, remind_on, created) "
                "VALUES (?, ?, ?, ?, ?) RETURNING id",
                (self.user_id, a.title.strip(), due, remind, now),
            )
            return {"ok": True, "kind": "create", "task_id": cur.fetchone()["id"], "title": a.title}

        task = self.get(a.task_id)
        if task is None:
            return {"ok": False, "kind": a.kind, "error": f"task #{a.task_id} not found"}
        if a.kind == "complete":
            self.db.execute(
                "UPDATE tasks SET status = 'done', completed = ? WHERE id = ?", (now, task.id)
            )
        elif a.kind == "delete":
            self.db.execute("DELETE FROM tasks WHERE id = ?", (task.id,))
        elif a.kind == "update":
            self.db.execute(
                "UPDATE tasks SET title = ?, due = COALESCE(?, due), "
                "remind_on = COALESCE(?, remind_on) WHERE id = ?",
                ((a.title or task.title).strip(), due, remind, task.id),
            )
        return {"ok": True, "kind": a.kind, "task_id": task.id, "title": a.title or task.title}


def format_tasks(tasks: list[Task]) -> str:
    if not tasks:
        return "(no tasks)"
    lines = []
    for t in tasks:
        mark = "x" if t.status == "done" else " "
        extra = "".join(
            [f", due {t.due}" if t.due else "", f", remind {t.remind_on}" if t.remind_on else ""]
        )
        lines.append(f"[{mark}] #{t.id} {t.title}{extra}")
    return "\n".join(lines)


@contextmanager
def open_tasks(settings: Settings | None = None, db=None) -> Iterator[TaskStore]:
    """`db`: use an open database (the service shares one between all users)."""
    settings = settings or get_settings()
    if db is not None:
        yield TaskStore(db, settings.user_id)
        return
    with open_db(settings, size=2) as own:
        yield TaskStore(own, settings.user_id)
