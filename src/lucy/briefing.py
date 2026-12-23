"""Phase 10: Lucy starts by herself: a morning briefing, and a nudge before each event.

Code decides WHEN and collects the FACTS. The model writes only the opening sentence, and the
briefing is sent without it if the model is down or breaks the rules. (Phase 8 showed that the
model reads the wrong day from a forecast; a briefing nobody checks must not do that.)

Everything has a key, for example "briefing 2026-12-23". A key exists once per user, so a
restart or a second worker cannot send the same thing twice.
"""

import logging
import re
import time
import uuid
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from datetime import time as clock_time

import httpx
from langchain_core.messages import HumanMessage, SystemMessage

from lucy.calendar.store import CalendarStore, Event, open_calendar
from lucy.config import Settings
from lucy.dates import local_now
from lucy.prompts import load_prompt
from lucy.tasks.store import Task, open_tasks
from lucy.tools.weather import fetch_forecast

log = logging.getLogger("lucy.briefing")

SCHEMA = """
CREATE TABLE IF NOT EXISTS preferences (
    user_id TEXT PRIMARY KEY,
    briefing_time TEXT NOT NULL,       -- "07:30", or empty = no briefing
    city TEXT NOT NULL,                -- empty = no weather
    nudge_minutes INTEGER NOT NULL     -- 0 = no nudges
);
CREATE TABLE IF NOT EXISTS notices (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    key TEXT NOT NULL,
    kind TEXT NOT NULL,                -- briefing, event or task
    text TEXT NOT NULL,
    created REAL NOT NULL,
    seen INTEGER NOT NULL DEFAULT 0,
    sent INTEGER NOT NULL DEFAULT 0,   -- to Telegram
    UNIQUE (user_id, key)
);
"""
# If the computer was off at 07:30, send it later, but not in the evening.
LATE_BY = timedelta(hours=4)
TASK_REMINDERS_AT = clock_time(8)  # only without a briefing: the briefing contains them
SOON = 3  # days ahead for "coming up"
KEEP = 30 * 86400


@dataclass
class Preferences:
    briefing_time: str = "07:30"
    city: str = "Kuala Lumpur"
    nudge_minutes: int = 30


class Inbox:
    """What Lucy sent by herself, and when each user wants it."""

    def __init__(self, db):
        self.db = db
        db.create(SCHEMA)

    def preferences(self, user: str) -> Preferences:
        row = self.db.execute("SELECT * FROM preferences WHERE user_id = ?", (user,)).fetchone()
        if row is None:
            return Preferences()
        return Preferences(row["briefing_time"], row["city"], row["nudge_minutes"])

    def set_preferences(self, user: str, p: Preferences) -> None:
        self.db.execute(
            "INSERT INTO preferences (user_id, briefing_time, city, nudge_minutes)"
            " VALUES (?, ?, ?, ?) ON CONFLICT (user_id) DO UPDATE SET"
            " briefing_time = excluded.briefing_time, city = excluded.city,"
            " nudge_minutes = excluded.nudge_minutes",
            (user, p.briefing_time, p.city, p.nudge_minutes),
        )

    def has(self, user: str, key: str) -> bool:
        found = self.db.execute(
            "SELECT 1 AS x FROM notices WHERE user_id = ? AND key = ?", (user, key)
        )
        return found.fetchone() is not None

    def add(self, user: str, key: str, kind: str, text: str) -> bool:
        """False = it was there already, and nothing changed."""
        done = self.db.execute(
            "INSERT INTO notices (id, user_id, key, kind, text, created)"
            " VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (user_id, key) DO NOTHING",
            (uuid.uuid4().hex, user, key, kind, text, time.time()),
        )
        return done.rowcount == 1

    def recent(self, user: str, limit: int = 30) -> list[dict]:
        rows = self.db.execute(
            "SELECT id, kind, text, created, seen FROM notices WHERE user_id = ?"
            " ORDER BY created DESC LIMIT ?",
            (user, limit),
        )
        return [dict(r) | {"seen": bool(r["seen"])} for r in rows]

    def mark_seen(self, user: str) -> None:
        self.db.execute("UPDATE notices SET seen = 1 WHERE user_id = ? AND seen = 0", (user,))

    def clean(self) -> None:
        self.db.execute("DELETE FROM notices WHERE created < ?", (time.time() - KEEP,))


@contextmanager
def user_data(settings: Settings, db=None):
    """The calendar and tasks of one user. `settings` are the settings of that user."""
    shared = db if settings.database_url else None  # with SQLite, each user has a file
    with open_calendar(settings, shared) as calendar, open_tasks(settings, shared) as tasks:
        yield calendar, tasks


# ---------- the text ----------


def day_events(calendar: CalendarStore, day: date) -> list[Event]:
    start = datetime.combine(day, clock_time())
    return calendar.between(start, start + timedelta(days=1))


def _event_line(e: Event) -> str:
    people = f" with {e.attendees}" if e.attendees else ""
    return f"- {e.start:%H:%M}-{e.end:%H:%M} {e.title}{people}"


def _task_sections(tasks: list[Task], today: date) -> list[tuple[str, list[str]]]:
    now, soon = today.isoformat(), (today + timedelta(days=SOON)).isoformat()

    def name(t: Task) -> str:
        return f"- {t.title}"

    def dated(t: Task) -> str:
        return f"- {t.title} ({date.fromisoformat(t.due):%a %d %b})"

    late = [t for t in tasks if t.due and t.due < now]
    due = [t for t in tasks if t.due == now]
    # A reminder of a task that is listed anyway would only repeat it.
    remind = [t for t in tasks if t.remind_on and t.remind_on <= now and t not in late + due]
    coming = [t for t in tasks if t.due and now < t.due <= soon and t not in remind]
    return [
        ("Late", [dated(t) for t in late]),
        ("Due today", [name(t) for t in due]),
        ("Reminders", [dated(t) if t.due else name(t) for t in remind]),
        ("Coming up", [dated(t) for t in coming]),
    ]


def weather_line(city: str, today: date) -> str | None:
    """Today's line, chosen by its date and not by its place in the list."""
    try:
        lines = fetch_forecast(city, 2).splitlines()
    except httpx.HTTPError:
        return None
    line = next((x for x in lines if f" {today.isoformat()}: " in x), None)
    return line and line.split(": ", 1)[1]


def facts(events: list[Event], tasks: list[Task], city: str, weather: str | None, today: date):
    parts = [("Calendar", [_event_line(e) for e in events] or ["- Nothing planned"])]
    parts += [(title, lines) for title, lines in _task_sections(tasks, today) if lines]
    if city:
        parts.append((f"Weather in {city}", [f"- {weather or 'Not available now'}"]))
    return "\n\n".join(f"{title}\n" + "\n".join(lines) for title, lines in parts)


def shape(events: list[Event], tasks: list[Task], today: date) -> str:
    """The day in counts, for the model. With the details, it greeted the user with the name
    of a meeting guest. What it does not get, it cannot mix up."""
    late = sum(bool(t.due and t.due < today.isoformat()) for t in tasks)
    due = sum(t.due == today.isoformat() for t in tasks)
    return f"Events today: {len(events)}\nLate tasks: {late}\nTasks due today: {due}"


def opening(model, text: str) -> str:
    """One sentence from the model, or nothing. A problem never stops the briefing."""
    try:
        reply = model.invoke([SystemMessage(load_prompt("briefing")), HumanMessage(text)])
    except Exception as e:  # noqa: BLE001
        log.warning("briefing without opening", extra={"failed_with": type(e).__name__})
        return ""
    line = str(reply.content).strip().strip('"').strip()
    # A digit means that it repeats or invents a fact; the facts below are the right ones.
    ok = line and "\n" not in line and len(line) <= 200 and not re.search(r"\d", line)
    return line if ok else ""


def write_briefing(settings: Settings, preferences: Preferences, model, db=None) -> str:
    today = local_now().date()
    with user_data(settings, db) as (calendar, tasks):
        events, open_ones = day_events(calendar, today), tasks.list_tasks()
    weather = weather_line(preferences.city, today) if preferences.city else None
    text = facts(events, open_ones, preferences.city, weather, today)
    first = opening(model, shape(events, open_ones, today))
    return "\n\n".join(x for x in (f"{today:%A, %d %B}", first, text) if x)


# ---------- when ----------


def briefing_key(day: date) -> str:
    return f"briefing {day}"


def tick(users: list[str], inbox: Inbox, jobs, settings_of: Callable[[str], Settings], db) -> None:
    """Called again and again by the worker: is it time for something?"""
    now = local_now()
    for user in users:
        try:
            _tick_user(user, inbox, jobs, settings_of(user), db, now)
        except Exception as e:  # noqa: BLE001 - one user's problem must not stop the others
            log.error("tick failed", extra={"user": user, "failed_with": type(e).__name__})


def _tick_user(user: str, inbox: Inbox, jobs, settings: Settings, db, now: datetime) -> None:
    p = inbox.preferences(user)
    if p.briefing_time:
        at = datetime.combine(now.date(), clock_time.fromisoformat(p.briefing_time))
        key = briefing_key(now.date())
        if at <= now < at + LATE_BY and not inbox.has(user, key):
            jobs.add(user, "briefing", once=f"{user} {key}", key=key)
    if not p.nudge_minutes and p.briefing_time:
        return
    with user_data(settings, db) as (calendar, tasks):
        if p.nudge_minutes:
            for e in calendar.between(now, now + timedelta(minutes=p.nudge_minutes)):
                if e.start > now:
                    text = f"{e.start:%H:%M} {e.title}" + (
                        f" with {e.attendees}" if e.attendees else ""
                    )
                    # The start is in the key: a moved event gets a new nudge.
                    inbox.add(user, f"event {e.id} {e.start.isoformat()}", "event", text)
        if not p.briefing_time and now.time() >= TASK_REMINDERS_AT:
            for t in tasks.reminders_due(now.date()):
                inbox.add(user, f"task {t.id} {t.remind_on}", "task", f"Reminder: {t.title}")
