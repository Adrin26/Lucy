"""Calendar events in SQLite (data/lucy.sqlite, table `events`). Times are local.

Double booking is refused inside the same transaction that saves the event, so booking
the same slot twice (a retry, a replay) fails instead of making a duplicate.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

from lucy.config import Settings, get_settings

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    title TEXT NOT NULL,
    start TEXT NOT NULL,
    end TEXT NOT NULL,
    attendees TEXT NOT NULL DEFAULT ''
);
"""


class CalendarError(ValueError):
    """A problem the caller can fix; the message is safe to show to the model."""


@dataclass
class Event:
    id: int
    title: str
    start: datetime
    end: datetime
    attendees: str

    def __str__(self) -> str:
        people = f" ({self.attendees})" if self.attendees else ""
        return f"#{self.id} {self.start:%a %Y-%m-%d %H:%M}-{self.end:%H:%M} {self.title}{people}"


def _iso(moment: datetime) -> str:
    return moment.isoformat(timespec="minutes")


class CalendarStore:
    def __init__(self, conn: sqlite3.Connection, user_id: str):
        self.conn, self.user_id = conn, user_id
        conn.row_factory = sqlite3.Row
        conn.executescript(_SCHEMA)

    def between(self, start: datetime, end: datetime) -> list[Event]:
        """Events that overlap [start, end)."""
        rows = self.conn.execute(
            "SELECT * FROM events WHERE user_id = ? AND start < ? AND end > ? ORDER BY start",
            (self.user_id, _iso(end), _iso(start)),
        )
        return [
            Event(
                r["id"],
                r["title"],
                datetime.fromisoformat(r["start"]),
                datetime.fromisoformat(r["end"]),
                r["attendees"],
            )
            for r in rows
        ]

    def free_slots(
        self, day: date, minutes: int, earliest: time, latest: time, now: datetime
    ) -> list[tuple[datetime, datetime]]:
        """Free periods of at least `minutes` on `day`, never in the past."""
        # Round "now" up to the next 5 minutes, so an offered slot is still bookable.
        soon = now.replace(second=0, microsecond=0) + timedelta(minutes=5 - now.minute % 5)
        cursor = max(datetime.combine(day, earliest), soon)
        finish = datetime.combine(day, latest)
        need = timedelta(minutes=minutes)
        slots = []
        for event in self.between(cursor, finish) if cursor < finish else []:
            if event.start - cursor >= need:
                slots.append((cursor, event.start))
            cursor = max(cursor, event.end)
        if finish - cursor >= need:
            slots.append((cursor, finish))
        return slots

    def book(
        self, title: str, start: datetime, minutes: int, attendees: str, now: datetime
    ) -> Event:
        title = title.strip()
        if not title:
            raise CalendarError("the event needs a title")
        if not 5 <= minutes <= 24 * 60:
            raise CalendarError("minutes must be between 5 and 1440")
        if start < now:
            raise CalendarError(f"{start:%Y-%m-%d %H:%M} is in the past")
        end = start + timedelta(minutes=minutes)
        # BEGIN IMMEDIATE takes the write lock first, so no other process can book
        # the slot between the check and the insert.
        self.conn.execute("BEGIN IMMEDIATE")
        with self.conn:
            if clash := self.between(start, end):
                raise CalendarError(f"that time is taken by {clash[0]}")
            cur = self.conn.execute(
                "INSERT INTO events (user_id, title, start, end, attendees) VALUES (?, ?, ?, ?, ?)",
                (self.user_id, title, _iso(start), _iso(end), attendees.strip()),
            )
        return Event(cur.lastrowid, title, start, end, attendees.strip())

    def cancel(self, event_id: int) -> None:
        with self.conn:
            cur = self.conn.execute(
                "DELETE FROM events WHERE id = ? AND user_id = ?", (event_id, self.user_id)
            )
        if cur.rowcount == 0:
            raise CalendarError(f"there is no event #{event_id}")


@contextmanager
def open_calendar(settings: Settings | None = None) -> Iterator[CalendarStore]:
    settings = settings or get_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(settings.db_path, check_same_thread=False)
    try:
        yield CalendarStore(conn, settings.user_id)
    finally:
        conn.close()
