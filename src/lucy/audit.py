"""Phase 11: a list of everything Lucy changed, or wanted to change and was told not to.

A trace (Phase 8) is for finding bugs: it is long, optional and deleted with its conversation.
This list answers one question: "what did Lucy do in my name?" Nothing in Lucy edits a line of
it, except to add the result.
"""

from contextlib import contextmanager
from datetime import UTC, datetime, timedelta

SCHEMA = """
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    at TEXT NOT NULL,
    action TEXT NOT NULL,
    result TEXT NOT NULL            -- "started" that stays = nobody knows how it ended
);
"""
KEEP_DAYS = 180
MAX_CHARS = 500


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Audit:
    def __init__(self, db, user_id: str):
        self.db, self.user_id = db, user_id
        db.create(SCHEMA)

    def add(self, action: str, result: str) -> int:
        row = self.db.execute(
            "INSERT INTO audit (user_id, at, action, result) VALUES (?, ?, ?, ?) RETURNING id",
            (self.user_id, _now(), action[:MAX_CHARS], result[:MAX_CHARS]),
        ).fetchone()
        return row["id"]

    @contextmanager
    def around(self, action: str):
        """Written BEFORE the action, so a crash in the middle leaves a line too."""
        line = self.add(action, "started")
        result = {"text": "failed"}
        try:
            yield result
        finally:
            self.db.execute(
                "UPDATE audit SET result = ? WHERE id = ?", (result["text"][:MAX_CHARS], line)
            )

    def recent(self, limit: int = 100) -> list[dict]:
        rows = self.db.execute(
            "SELECT at, action, result FROM audit WHERE user_id = ? ORDER BY id DESC LIMIT ?",
            (self.user_id, limit),
        )
        return [dict(r) for r in rows]


def clean_audit(db) -> None:
    db.create(SCHEMA)
    limit = (datetime.now(UTC) - timedelta(days=KEEP_DAYS)).isoformat(timespec="seconds")
    db.execute("DELETE FROM audit WHERE at < ?", (limit,))
